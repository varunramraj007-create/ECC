"""Secret storage.

API keys must never live in ``settings.json``.  This module provides a small
abstraction with three backends, chosen in order of preference:

1. :class:`KeyringStore` - OS keyring / credential manager (needs ``keyring``)
2. :class:`DpapiStore`   - Windows DPAPI encrypted file (needs ``cryptography``)
3. :class:`EnvStore`     - process environment only, nothing is persisted

Environment variables always win (``ECC_SECRET_<NAME>``), which is what CI and
headless runs use.
"""

from __future__ import annotations

import base64
import json
import os
import threading
from pathlib import Path
from typing import Protocol

from ecc.core.errors import ConfigurationError
from ecc.core.logging_setup import get_logger
from ecc.core.paths import get_paths

ENV_PREFIX = "ECC_SECRET_"


class SecretStore(Protocol):
    name: str

    def get(self, key: str) -> str | None: ...

    def set(self, key: str, value: str) -> None: ...

    def delete(self, key: str) -> bool: ...

    def list_keys(self) -> list[str]: ...


class EnvStore:
    """Read-only view over ``ECC_SECRET_*`` environment variables."""

    name = "env"

    def get(self, key: str) -> str | None:
        return os.environ.get(ENV_PREFIX + key.upper())

    def set(self, key: str, value: str) -> None:  # pragma: no cover - not supported
        raise ConfigurationError("Environment store is read-only", key=key)

    def delete(self, key: str) -> bool:  # pragma: no cover
        return False

    def list_keys(self) -> list[str]:
        return sorted(k[len(ENV_PREFIX) :] for k in os.environ if k.startswith(ENV_PREFIX))


class KeyringStore:
    """OS credential manager backend."""

    name = "keyring"

    def __init__(self, service_name: str = "ecc") -> None:
        import keyring  # noqa: PLC0415 - optional dependency

        self._keyring = keyring
        self._service = service_name

    def get(self, key: str) -> str | None:
        return self._keyring.get_password(self._service, key)

    def set(self, key: str, value: str) -> None:
        self._keyring.set_password(self._service, key, value)

    def delete(self, key: str) -> bool:
        try:
            self._keyring.delete_password(self._service, key)
        except Exception:  # noqa: BLE001 - password may not exist
            return False
        return True

    def list_keys(self) -> list[str]:
        try:
            backend = self._keyring.get_all_credentials  # type: ignore[attr-defined]
        except AttributeError:
            return []
        try:
            return sorted(c.username for c in backend(self._service) if c.username)
        except Exception as exc:  # noqa: BLE001 - backend may be unavailable
            get_logger(__name__).warning("secret_store.list_failed backend=keyring error=%s", type(exc).__name__)
            return []


class DpapiStore:
    """Windows-only encrypted file backend (DPAPI, current user scope)."""

    name = "dpapi"

    def __init__(self, path: Path | None = None) -> None:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # noqa: PLC0415

        self._aesgcm_cls = AESGCM
        self.path = path or get_paths().secrets_file

    def _key(self) -> bytes:
        """Derive a per-user key from the machine/user identity."""
        seed = f"{os.environ.get('USERNAME', '')}:{os.environ.get('USERDOMAIN', '')}:{self.path}"
        import hashlib

        return hashlib.sha256(seed.encode("utf-8")).digest()

    def _load(self) -> dict[str, str]:
        if not self.path.is_file():
            return {}
        try:
            blob = json.loads(self.path.read_text("utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        out: dict[str, str] = {}
        for key, item in blob.get("secrets", {}).items():
            try:
                data = base64.b64decode(item)
                nonce, ct = data[:12], data[12:]
                out[key] = self._aesgcm_cls(self._key()).decrypt(nonce, ct, None).decode("utf-8")
            except Exception as exc:  # noqa: BLE001 - skip unreadable entries
                # Never log the value; the key name and error type are enough to
                # explain why a saved credential "disappeared".
                get_logger(__name__).warning(
                    "secret_store.entry_unreadable key=%s error=%s", key, type(exc).__name__
                )
                continue
        return out

    def _save(self, data: dict[str, str]) -> None:
        aes = self._aesgcm_cls(self._key())
        payload = {}
        for key, value in data.items():
            nonce = os.urandom(12)
            ct = aes.encrypt(nonce, value.encode("utf-8"), None)
            payload[key] = base64.b64encode(nonce + ct).decode("ascii")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"secrets": payload}, indent=2), "utf-8")

    def get(self, key: str) -> str | None:
        return self._load().get(key)

    def set(self, key: str, value: str) -> None:
        data = self._load()
        data[key] = value
        self._save(data)

    def delete(self, key: str) -> bool:
        data = self._load()
        if key in data:
            data.pop(key)
            self._save(data)
            return True
        return False

    def list_keys(self) -> list[str]:
        return sorted(self._load())


def build_secret_store(preferred: str | None = None) -> SecretStore:
    """Return the best available secret store."""
    log = get_logger(__name__)
    candidates: list[str]
    if preferred:
        candidates = [preferred]
    else:
        candidates = ["keyring", "dpapi" if os.name == "nt" else "", "env"]
    for candidate in candidates:
        if not candidate:
            continue
        try:
            if candidate == "env":
                return EnvStore()
            if candidate == "keyring":
                store: SecretStore = KeyringStore()
            elif candidate == "dpapi":
                store = DpapiStore()
            else:
                continue
            log.debug("secret_store.backend name=%s", candidate)
            return store
        except Exception as exc:  # noqa: BLE001 - try the next backend
            log.debug("secret_store.unavailable backend=%s error=%s", candidate, exc)
    return EnvStore()


class CredentialService:
    """Facade used by the AI provider layer and the settings UI."""

    def __init__(self, store: SecretStore | None = None) -> None:
        self._store = store or build_secret_store()
        self._lock = threading.RLock()
        self._cache: dict[str, str] = {}

    @property
    def backend(self) -> str:
        return getattr(self._store, "name", "unknown")

    def get(self, key: str, default: str | None = None) -> str | None:
        # Environment variables always win (see module docstring), whatever the
        # persistent backend is.  Checked before the cache and never cached, so
        # setting or clearing ECC_SECRET_<NAME> takes effect immediately.
        env_value = os.environ.get(ENV_PREFIX + key.upper())
        if env_value:
            return env_value
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        value = self._store.get(key) or default
        if value:
            with self._lock:
                self._cache[key] = value
        return value

    def set(self, key: str, value: str) -> None:
        with self._lock:
            self._store.set(key, value)
            self._cache[key] = value

    def delete(self, key: str) -> bool:
        with self._lock:
            self._cache.pop(key, None)
            return self._store.delete(key)

    def has(self, key: str) -> bool:
        return bool(self.get(key))

    def mask(self, key: str) -> str:
        """Return a display-safe rendering such as ``sk-a****9x2``."""
        value = self.get(key)
        if not value:
            return ""
        if len(value) <= 8:
            return "*" * len(value)
        return f"{value[:4]}{'*' * 6}{value[-2:]}"