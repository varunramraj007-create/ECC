"""Device, serial log and channel persistence."""

from __future__ import annotations

import time
from typing import Any

from sqlalchemy import func, select

from ecc.data.models import Device, DeviceChannel, DeviceCommand, SerialLog
from ecc.data.repositories.base import BaseRepository


class DeviceRepository(BaseRepository[Device]):
    model = Device
    default_order = ("name",)
    search_fields = ("name", "port", "board")

    def by_port(self, port: str) -> Device | None:
        return self.find_one(port=port)

    def connected(self) -> list[Device]:
        return self.find_all(is_connected=True)

    def upsert_discovered(
        self,
        port: str,
        *,
        description: str = "",
        vid: str = "",
        pid: str = "",
        serial: str = "",
        project_id: int | None = None,
    ) -> Device:
        device = self.by_port(port)
        if device is None:
            device = Device(
                port=port,
                name=description or f"Device {port}",
                vendor_id=vid,
                product_id=pid,
                serial_number=serial,
                project_id=project_id,
            )
            return self.add(device)
        values: dict[str, Any] = {}
        if description and description != device.name:
            values["name"] = description
        if vid:
            values["vendor_id"] = vid
        if pid:
            values["product_id"] = pid
        if serial:
            values["serial_number"] = serial
        if project_id is not None and device.project_id is None:
            values["project_id"] = project_id
        if values:
            self.update(device, **values)
        return device

    def set_connected(self, device: Device, connected: bool) -> Device:
        device.is_connected = connected
        device.last_seen_at = time.time()
        if connected:
            device.last_opened_at = time.time()
        self.session.flush()
        return device

    def channels(self, device_id: int, *, visible_only: bool = False) -> list[DeviceChannel]:
        stmt = select(DeviceChannel).where(DeviceChannel.device_id == device_id)
        if visible_only:
            stmt = stmt.where(DeviceChannel.visible.is_(True))
        return list(self.session.execute(stmt.order_by(DeviceChannel.name)).scalars())

    def ensure_channel(
        self, device_id: int, name: str, *, unit: str = "", color: str = "#4c8dff"
    ) -> DeviceChannel:
        channel = self.session.execute(
            select(DeviceChannel).where(
                DeviceChannel.device_id == device_id, DeviceChannel.name == name
            )
        ).scalar_one_or_none()
        if channel is None:
            channel = DeviceChannel(device_id=device_id, name=name, unit=unit, color=color)
            self.session.add(channel)
            self.session.flush()
        return channel

    def board_summary(self) -> list[dict[str, Any]]:
        rows = self.session.execute(
            select(Device.board, func.count(), func.sum(Device.is_connected))
            .where(Device.board != "")
            .group_by(Device.board)
        ).all()
        return [{"board": b, "count": int(c), "connected": int(s or 0)} for b, c, s in rows]


class SerialLogRepository(BaseRepository[SerialLog]):
    model = SerialLog
    default_order = ("timestamp",)
    search_fields = ("text",)

    def append(
        self,
        device_id: int | None,
        text: str,
        *,
        direction: str = "rx",
        level: str = "info",
        raw: bytes | None = None,
        session_id: int | None = None,
        flush: bool = False,
    ) -> SerialLog | None:
        """Store a log line.  Returns ``None`` when *text* is empty."""
        if not text:
            return None
        log = SerialLog(
            device_id=device_id,
            text=text[:8000],
            direction=direction,
            level=level,
            raw=raw[:4096] if raw else None,
            session_id=session_id,
            timestamp=time.time(),
        )
        self.session.add(log)
        self.session.flush()
        return log

    def recent(self, device_id: int | None = None, limit: int = 500) -> list[SerialLog]:
        # ``id`` breaks ties: several lines can share one timestamp when a
        # burst arrives within the same clock tick.
        stmt = (
            select(SerialLog)
            .order_by(SerialLog.timestamp.desc(), SerialLog.id.desc())
            .limit(limit)
        )
        if device_id is not None:
            stmt = stmt.where(SerialLog.device_id == device_id)
        return list(self.session.execute(stmt).scalars())[::-1]

    def search(self, query: str, device_id: int | None = None, limit: int = 200) -> list[SerialLog]:
        escaped = query.replace("%", "")
        stmt = select(SerialLog).where(SerialLog.text.ilike(f"%{escaped}%")).limit(limit)
        if device_id is not None:
            stmt = stmt.where(SerialLog.device_id == device_id)
        return list(self.session.execute(stmt.order_by(SerialLog.timestamp.desc())).scalars())

    def prune(self, device_id: int | None = None, keep: int = 20_000) -> int:
        """Drop the oldest rows beyond *keep* to bound database growth."""
        stmt = select(SerialLog.id)
        if device_id is not None:
            stmt = stmt.where(SerialLog.device_id == device_id)
        ids = list(self.session.execute(stmt.order_by(SerialLog.timestamp.desc())).scalars())
        excess = ids[keep:]
        if not excess:
            return 0
        from sqlalchemy import delete

        self.session.execute(delete(SerialLog).where(SerialLog.id.in_(excess)))
        self.session.flush()
        return len(excess)

    def error_count(self, device_id: int | None = None, since: float = 0.0) -> int:
        stmt = select(func.count()).select_from(SerialLog).where(SerialLog.level.in_(("error", "warn")))
        if device_id is not None:
            stmt = stmt.where(SerialLog.device_id == device_id)
        if since:
            stmt = stmt.where(SerialLog.timestamp > since)
        return int(self.session.execute(stmt).scalar_one())


class DeviceCommandRepository(BaseRepository[DeviceCommand]):
    model = DeviceCommand
    default_order = ("timestamp",)

    def send(self, device_id: int | None, text: str) -> DeviceCommand:
        command = DeviceCommand(device_id=device_id, text=text, direction="tx", timestamp=time.time())
        self.session.add(command)
        self.session.flush()
        return command

    def recent(self, device_id: int | None = None, limit: int = 100) -> list[DeviceCommand]:
        stmt = select(DeviceCommand).order_by(DeviceCommand.timestamp.desc()).limit(limit)
        if device_id is not None:
            stmt = stmt.where(DeviceCommand.device_id == device_id)
        return list(self.session.execute(stmt).scalars())

    def acknowledge(self, command: DeviceCommand) -> None:
        command.acknowledged = True
        self.session.flush()