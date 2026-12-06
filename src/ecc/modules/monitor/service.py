"""Monitor service: CPU, RAM, disk, network and process snapshots.

Thin wrapper over ``psutil`` with graceful degradation when it is missing,
plus persistence of samples through ``MetricRepository`` so the dashboard can
draw history.  Sampling itself is driven by the view's QTimer; this service
only takes and stores snapshots.  No Qt widgets here.
"""

from __future__ import annotations

import os
import time
from collections import deque
from typing import Any

from ecc.core.errors import ECCError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.data.repositories.activity import MetricRepository

_log = get_logger(__name__)

try:
    import psutil as _psutil
except ImportError:  # pragma: no cover - psutil is a hard dependency in practice
    _psutil = None


class MonitorService:
    """System metrics backend."""

    name = "monitor"

    def __init__(self, container: Any = None, events: EventBus | None = None, *, history: int = 120) -> None:
        self.container = container
        self.events = events or EventBus()
        self._history: deque[dict[str, Any]] = deque(maxlen=history)
        self._last_net: Any = None
        self._last_disk: Any = None
        self._last_at = 0.0
        self._process: Any = None

    def start(self) -> None:
        if _psutil is not None:
            try:
                self._process = _psutil.Process(os.getpid())
            except Exception as exc:  # noqa: BLE001
                _log.debug("monitor.process_failed error=%s", exc)

    def stop(self) -> None:
        pass

    @property
    def available(self) -> bool:
        return _psutil is not None

    # ---------------------------------------------------------------- sample
    def sample(self, *, persist: bool = False) -> dict[str, Any]:
        """Take one snapshot, remember it, publish it, optionally persist it."""
        if _psutil is None:
            raise ECCError("psutil is not installed - system monitoring is unavailable")
        now = time.time()
        cpu = _psutil.cpu_percent(interval=None)
        try:
            per_core = _psutil.cpu_percent(interval=None, percpu=True)
        except Exception:  # noqa: BLE001 - per-core CPU is optional; sampled every tick
            per_core = []
        memory = _psutil.virtual_memory()
        swap = _psutil.swap_memory()
        disk = self._disk()
        net, net_rate = self._network(now)
        temperature = self._temperature()
        try:
            process_count = len(_psutil.pids())
        except Exception:  # noqa: BLE001 - process count is optional; sampled every tick
            process_count = 0
        rss_mb = 0.0
        if self._process is not None:
            try:
                rss_mb = self._process.memory_info().rss / (1024 * 1024)
            except Exception as exc:  # noqa: BLE001 - process may have gone away
                _log.debug("monitor.rss_failed error=%s", exc)
        snapshot = {
            "sampled_at": now,
            "cpu_percent": float(cpu),
            "cpu_per_core": [float(c) for c in per_core],
            "cpu_count": _psutil.cpu_count(logical=True) or 1,
            "ram_percent": float(memory.percent),
            "ram_used_mb": float(memory.used / (1024 * 1024)),
            "ram_total_mb": float(memory.total / (1024 * 1024)),
            "swap_percent": float(swap.percent),
            "disk_percent": disk["percent"],
            "disk_used_gb": disk["used_gb"],
            "disk_total_gb": disk["total_gb"],
            "disk_read_bps": disk["read_bps"],
            "disk_write_bps": disk["write_bps"],
            "net_sent_bps": net_rate["sent_bps"],
            "net_recv_bps": net_rate["recv_bps"],
            "net_sent_mb": net["sent_mb"],
            "net_recv_mb": net["recv_mb"],
            "temperature_c": temperature,
            "process_count": process_count,
            "ecc_process_rss_mb": rss_mb,
            "boot_time": _psutil.boot_time(),
        }
        self._history.append(snapshot)
        self.events.publish(Topic.METRICS_SAMPLED, **{k: v for k, v in snapshot.items() if k != "cpu_per_core"})
        if persist:
            self.persist(snapshot)
        return snapshot

    def current(self) -> dict[str, Any]:
        """The latest snapshot, sampling first when there is none yet."""
        if self._history:
            return dict(self._history[-1])
        try:
            return self.sample()
        except ECCError:
            return {}

    def history(self) -> list[dict[str, Any]]:
        return list(self._history)

    def persist(self, snapshot: dict[str, Any] | None = None) -> None:
        """Write one snapshot to the metrics table (called periodically)."""
        from ecc.data.models import MetricSample

        db = self._db()
        if db is None:
            return
        snapshot = snapshot or self.current()
        if not snapshot:
            return
        try:
            with db.session() as session:
                session.add(
                    MetricSample(
                        sampled_at=snapshot["sampled_at"],
                        cpu_percent=snapshot["cpu_percent"],
                        cpu_per_core=snapshot["cpu_per_core"],
                        ram_percent=snapshot["ram_percent"],
                        ram_used_mb=snapshot["ram_used_mb"],
                        swap_percent=snapshot["swap_percent"],
                        disk_percent=snapshot["disk_percent"],
                        disk_read_bps=snapshot["disk_read_bps"],
                        disk_write_bps=snapshot["disk_write_bps"],
                        net_sent_bps=snapshot["net_sent_bps"],
                        net_recv_bps=snapshot["net_recv_bps"],
                        temperature_c=snapshot["temperature_c"],
                        process_count=snapshot["process_count"],
                        ecc_process_rss_mb=snapshot["ecc_process_rss_mb"],
                    )
                )
                MetricRepository(session).prune()
        except ECCError as exc:
            _log.debug("monitor.persist_failed error=%s", exc)

    # --------------------------------------------------------------- processes
    def processes(self, *, limit: int = 50, sort_by: str = "cpu") -> list[dict[str, Any]]:
        """Top processes by CPU or memory.  Never raises for access errors."""
        if _psutil is None:
            return []
        key = "cpu_percent" if sort_by == "cpu" else "memory_percent"
        rows: list[dict[str, Any]] = []
        for proc in _psutil.process_iter(["pid", "name", "cpu_percent", "memory_percent"]):
            try:
                info = proc.info
                rows.append(
                    {
                        "pid": info["pid"],
                        "name": info.get("name") or "?",
                        "cpu_percent": float(info.get("cpu_percent") or 0.0),
                        "memory_percent": float(info.get("memory_percent") or 0.0),
                    }
                )
            except (_psutil.NoSuchProcess, _psutil.AccessDenied, _psutil.ZombieProcess):
                continue
        rows.sort(key=lambda r: r[key], reverse=True)
        return rows[:limit]

    def kill(self, pid: int) -> bool:
        """Terminate a process.  Refuses to kill our own PID or PID 1."""
        if pid in (os.getpid(), 1):
            raise ECCError(f"Refusing to kill PID {pid}")
        if _psutil is None:
            return False
        try:
            _psutil.Process(pid).terminate()
            return True
        except (_psutil.NoSuchProcess, _psutil.AccessDenied) as exc:
            raise ECCError(f"Cannot terminate PID {pid}: {exc}") from exc

    def network_interfaces(self) -> list[dict[str, Any]]:
        if _psutil is None:
            return []
        out = []
        for name, addresses in _psutil.net_if_addrs().items():
            ipv4 = next((a.address for a in addresses if str(getattr(a.family, "name", a.family)) == "AF_INET"), "")
            out.append({"name": name, "ipv4": ipv4, "up": name in self._up_interfaces()})
        return out

    def _up_interfaces(self) -> set[str]:
        try:
            stats = _psutil.net_if_stats()
            return {name for name, st in stats.items() if st.isup}
        except Exception:  # noqa: BLE001 - interface state is optional; sampled every tick
            return set()

    # -------------------------------------------------------------- internals
    def _disk(self) -> dict[str, float]:
        assert _psutil is not None
        from ecc.core.config import config_store

        configured = config_store.load().monitor.disk_paths
        paths = [p for p in configured if p] or [os.path.expanduser("~")]
        total = used = 0
        for path in paths:
            try:
                usage = _psutil.disk_usage(path)
                total += usage.total
                used += usage.used
            except OSError:
                continue
        read_bps = write_bps = 0.0
        try:
            counters = _psutil.disk_io_counters()
            now = time.time()
            if counters is not None and self._last_disk is not None and now > self._last_at:
                elapsed = now - self._last_at
                read_bps = (counters.read_bytes - self._last_disk.read_bytes) / elapsed
                write_bps = (counters.write_bytes - self._last_disk.write_bytes) / elapsed
            self._last_disk = counters
        except Exception:  # noqa: BLE001 - disk rate is optional; sampled every tick
            pass
        return {
            "percent": (used / total * 100) if total else 0.0,
            "used_gb": used / (1024**3),
            "total_gb": total / (1024**3),
            "read_bps": max(read_bps, 0.0),
            "write_bps": max(write_bps, 0.0),
        }

    def _network(self, now: float) -> tuple[dict[str, float], dict[str, float]]:
        assert _psutil is not None
        totals = {"sent_mb": 0.0, "recv_mb": 0.0}
        rate = {"sent_bps": 0.0, "recv_bps": 0.0}
        try:
            counters = _psutil.net_io_counters()
            if counters is not None:
                totals = {
                    "sent_mb": counters.bytes_sent / (1024**2),
                    "recv_mb": counters.bytes_recv / (1024**2),
                }
                if self._last_net is not None and now > self._last_at:
                    elapsed = now - self._last_at
                    rate = {
                        "sent_bps": max((counters.bytes_sent - self._last_net.bytes_sent) / elapsed, 0.0),
                        "recv_bps": max((counters.bytes_recv - self._last_net.bytes_recv) / elapsed, 0.0),
                    }
                self._last_net = counters
        except Exception:  # noqa: BLE001 - network rate is optional; sampled every tick
            pass
        self._last_at = now
        return totals, rate

    def _temperature(self) -> float | None:
        assert _psutil is not None
        try:
            sensors = _psutil.sensors_temperatures()
        except (AttributeError, OSError):
            return None
        for _name, entries in sensors.items():
            for entry in entries:
                if entry.current:
                    return float(entry.current)
        return None

    def _db(self) -> Any:
        if self.container is not None and hasattr(self.container, "get"):
            db = self.container.get("database")
            if db is not None:
                return db
        try:
            from ecc.data.db import db as default_db

            return default_db
        except Exception as exc:  # noqa: BLE001 - run without persistence, but say so
            _log.warning("%s.database_unavailable error=%s", self.name, exc)
            return None


__all__ = ["MonitorService"]
