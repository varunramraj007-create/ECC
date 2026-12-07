"""Connecting ECC to an OpenAI-compatible AI router (9Router and similar).

Headless: no Qt.  Two jobs live here:

* :func:`normalise_router_url` turns whatever a person types into the base URL
  the provider needs, and :func:`url_warning` says when it is unsafe;
* :func:`check_connection` asks the router for its model list, which proves the
  address is reachable *and* the key is accepted, and says which of the two
  went wrong when it is not.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

from ecc.core.errors import ConfigurationError, ProviderError
from ecc.core.logging_setup import get_logger

from .providers import RouterProvider

_log = get_logger(__name__)

#: The credential-store name of the router's key.
ROUTER_KEY_NAME = "router_api_key"

#: Hosts where sending the key over plain http stays on this machine.
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "[::1]"})

#: Statuses of a :class:`RouterCheck`.
OK, NO_URL, NO_KEY, UNREACHABLE, REJECTED, ERROR = (
    "ok", "no_url", "no_key", "unreachable", "rejected", "error",
)


def normalise_router_url(raw: str) -> str:
    """The base URL for what a person typed, or ``""`` when they typed nothing.

    ``localhost:20128`` becomes ``http://localhost:20128/v1``: a missing scheme
    is ``http`` for this machine and ``https`` for anywhere else, and a bare
    host gets the conventional ``/v1``.  Query strings and fragments are dropped.
    """
    text = (raw or "").strip()
    if not text:
        return ""
    if "://" not in text:
        host = text.split("/", 1)[0].rsplit("@", 1)[-1]
        name = host.rsplit(":", 1)[0] if host.count(":") == 1 else host
        text = ("http://" if name.strip("[]") in _LOCAL_HOSTS else "https://") + text
    parts = urlsplit(text)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ConfigurationError(
            "The router address must look like http://localhost:20128/v1", value=raw
        )
    path = parts.path.rstrip("/") or "/v1"
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def url_warning(url: str) -> str:
    """A warning for an address that would send the key unprotected, else ``""``."""
    parts = urlsplit(url or "")
    if parts.scheme == "http" and (parts.hostname or "") not in _LOCAL_HOSTS:
        return (
            f"{parts.hostname} is reached over plain http, so the key travels "
            "unencrypted. Use https unless this network is yours."
        )
    return ""


@dataclass(frozen=True)
class RouterCheck:
    """The outcome of :func:`check_connection`."""

    ok: bool
    status: str
    message: str
    models: tuple[str, ...] = ()
    latency_ms: float = 0.0


def check_connection(
    url: str, key: str, *, model: str = "", timeout: float = 10.0, http: object = None
) -> RouterCheck:
    """Ask the router for its models with *key*; never raises, never logs the key."""
    try:
        base = normalise_router_url(url)
    except ConfigurationError as exc:
        return RouterCheck(False, ERROR, exc.message)
    if not base:
        return RouterCheck(False, NO_URL, "Enter the router's address.")
    if not (key or "").strip():
        return RouterCheck(False, NO_KEY, "Enter the router's API key.")

    provider = RouterProvider(
        _FixedKey(key.strip()), base_url=base, model=model, **({"http": http} if http else {})
    )
    started = time.monotonic()
    try:
        models = provider.list_remote_models()
    except ProviderError as exc:
        elapsed = (time.monotonic() - started) * 1000
        status_code = int(exc.context.get("status_code") or 0)
        if status_code in (401, 403):
            return RouterCheck(False, REJECTED, "The router rejected the key.", latency_ms=elapsed)
        if status_code:
            return RouterCheck(False, ERROR, f"The router answered {status_code}: {exc.message}",
                               latency_ms=elapsed)
        _log.info("router.unreachable url=%s error=%s", base, exc.message)
        return RouterCheck(False, UNREACHABLE, f"Cannot reach {base}. {exc.message}",
                           latency_ms=elapsed)
    finally:
        provider.close()
    elapsed = (time.monotonic() - started) * 1000
    note = f"Connected - {len(models)} model(s) available." if models else (
        "Connected, but the router lists no models yet."
    )
    return RouterCheck(True, OK, note, tuple(models), elapsed)


class _FixedKey:
    """A credential source holding one key in memory, for checking before saving."""

    backend = "memory"

    def __init__(self, key: str) -> None:
        self._key = key

    def get(self, _name: str, default: str | None = None) -> str | None:
        return self._key or default
