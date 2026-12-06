"""Exception hierarchy shared by every ECC subsystem.

Every module raises these instead of bare ``Exception`` so the shell can
render a consistent, non-crashing error surface.  Errors carry a ``context``
payload that is serialised into the log and shown as a tooltip in the UI.
"""

from __future__ import annotations

import traceback
from typing import Any


class ECCError(Exception):
    """Base class for every error raised by ECC."""

    #: Short machine readable identifier, e.g. ``"git.failed"``.
    code: str = "ecc.error"
    #: Suggested severity for the UI: ``info`` | ``warning`` | ``error`` | ``critical``.
    severity: str = "error"

    def __init__(self, message: str, **context: Any) -> None:
        super().__init__(message)
        self.message = message
        self.context: dict[str, Any] = context

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.message

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "context": self.context,
        }


class ConfigurationError(ECCError):
    code = "config.invalid"
    severity = "error"


class StorageError(ECCError):
    """Database / filesystem persistence failure."""

    code = "storage.error"


class MigrationError(StorageError):
    code = "storage.migration"


class EventBusError(ECCError):
    code = "events.error"


class ServiceNotFoundError(ECCError):
    code = "services.not_found"


class ExecutionError(ECCError):
    """Running user code failed."""

    code = "execution.failed"


class ExecutionTimeout(ExecutionError):
    code = "execution.timeout"
    severity = "warning"


class SecurityError(ECCError):
    """A safety guard rejected an operation."""

    code = "security.rejected"
    severity = "critical"


class ToolNotFoundError(ECCError):
    code = "tools.not_found"
    severity = "warning"


class ProviderError(ECCError):
    """An external service (AI provider, network) failed."""

    code = "provider.failed"

    def __init__(
        self,
        message: str,
        *,
        provider: str = "",
        retryable: bool = False,
        status_code: int | None = None,
        **context: Any,
    ) -> None:
        super().__init__(message, provider=provider, retryable=retryable, status_code=status_code, **context)
        self.provider = provider
        self.retryable = retryable
        self.status_code = status_code


class ProviderAuthError(ProviderError):
    code = "provider.auth"
    severity = "critical"


class ProviderRateLimit(ProviderError):
    code = "provider.rate_limited"
    severity = "warning"

    def __init__(self, message: str, *, retry_after: float | None = None, **kwargs: Any) -> None:
        super().__init__(message, **kwargs)
        self.retry_after = retry_after


class DeviceError(ECCError):
    """Serial / embedded device failure."""

    code = "device.error"


class VisionError(ECCError):
    code = "vision.error"


class OCRError(VisionError):
    code = "vision.ocr"


class GitError(ECCError):
    code = "git.failed"

    def __init__(self, message: str, *, exit_code: int | None = None, stderr: str = "", **ctx: Any) -> None:
        super().__init__(message, exit_code=exit_code, stderr=stderr, **ctx)
        self.exit_code = exit_code
        self.stderr = stderr


class AuthenticationRequired(GitError):
    code = "git.auth_required"
    severity = "warning"


def format_exception(exc: BaseException, *, limit: int = 8) -> str:
    """Return a compact, log friendly traceback string."""
    if not isinstance(exc, ECCError):
        return "".join(traceback.format_exception(exc, limit=limit))
    return f"{exc.code}: {exc.message}" + (f" | context={exc.context}" if exc.context else "")