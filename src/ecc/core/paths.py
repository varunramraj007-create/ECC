"""Filesystem layout for ECC.

All runtime state lives under a single, overridable root directory:

* Linux/macOS: ``~/.local/share/ecc``
* Windows:     ``%LOCALAPPDATA%\\ecc``
* macOS:       ``~/Library/Application Support/ecc``

Tests set ``ECC_HOME`` to a temporary directory, which is the single hook the
whole test suite relies on.
"""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from ecc.core.errors import ConfigurationError

ENV_HOME = "ECC_HOME"
ENV_PROFILE = "ECC_PROFILE"
ENV_DATABASE = "ECC_DATABASE"


def default_home() -> Path:
    """Resolve the ECC home directory, honouring ``ECC_HOME``."""
    override = os.environ.get(ENV_HOME)
    if override:
        return Path(override).expanduser()
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
        return Path(base) / "ecc"
    if sys.platform == "darwin":  # pragma: no cover - platform specific
        return Path.home() / "Library" / "Application Support" / "ecc"
    base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / "ecc"


@dataclass(frozen=True)
class AppPaths:
    """Resolved directory layout.  Instances are immutable."""

    root: Path
    profile: str = "default"

    # ------------------------------------------------------------------ dirs
    @property
    def config_dir(self) -> Path:
        return self.root / "config"

    @property
    def data_dir(self) -> Path:
        return self.root / self.profile / "data"

    @property
    def logs_dir(self) -> Path:
        return self.root / self.profile / "logs"

    @property
    def cache_dir(self) -> Path:
        return self.root / self.profile / "cache"

    @property
    def state_dir(self) -> Path:
        return self.root / self.profile / "state"

    @property
    def workspaces_dir(self) -> Path:
        return self.root / self.profile / "workspaces"

    @property
    def backup_dir(self) -> Path:
        return self.root / self.profile / "backups"

    @property
    def temp_dir(self) -> Path:
        return self.cache_dir / "tmp"

    # ----------------------------------------------------------------- files
    @property
    def database_file(self) -> Path:
        override = os.environ.get(ENV_DATABASE)
        if override:
            return Path(override).expanduser()
        return self.data_dir / "ecc.db"

    @property
    def settings_file(self) -> Path:
        return self.config_dir / "settings.json"

    @property
    def secrets_file(self) -> Path:
        return self.config_dir / "credentials.json"

    @property
    def log_file(self) -> Path:
        return self.logs_dir / "ecc.log"

    @property
    def editor_state_file(self) -> Path:
        return self.state_dir / "editor.json"

    @property
    def layout_file(self) -> Path:
        return self.state_dir / "layout.json"

    # ----------------------------------------------------------------- utils
    def ensure(self) -> AppPaths:
        """Create every managed directory.  Returns ``self`` for chaining."""
        for directory in (
            self.config_dir,
            self.data_dir,
            self.logs_dir,
            self.cache_dir,
            self.state_dir,
            self.workspaces_dir,
            self.backup_dir,
            self.temp_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        return self

    def inside_workspaces(self, path: Path | str) -> bool:
        """True if *path* resolves inside ECC's managed workspace directory."""
        try:
            Path(path).expanduser().resolve().relative_to(self.workspaces_dir.resolve())
        except (ValueError, OSError):
            return False
        return True

    def require_free_space(self, minimum_mb: int = 50) -> int:
        """Return free MB on the ECC volume, raising if below *minimum_mb*."""
        usage = shutil.disk_usage(self.root if self.root.exists() else Path.home())
        free_mb = usage.free // (1024 * 1024)
        if free_mb < minimum_mb:
            raise ConfigurationError(
                f"Only {free_mb} MB free on the ECC volume (need {minimum_mb} MB)",
                required_mb=minimum_mb,
                free_mb=free_mb,
            )
        return free_mb

    def as_dict(self) -> dict[str, str]:
        return {
            "root": str(self.root),
            "profile": self.profile,
            "config": str(self.config_dir),
            "data": str(self.data_dir),
            "logs": str(self.logs_dir),
            "cache": str(self.cache_dir),
            "state": str(self.state_dir),
            "workspaces": str(self.workspaces_dir),
            "backups": str(self.backup_dir),
            "database": str(self.database_file),
        }


_PATHS: AppPaths | None = None


def get_paths() -> AppPaths:
    """Return the process wide :class:`AppPaths` (created lazily)."""
    global _PATHS
    if _PATHS is None:
        _PATHS = AppPaths(root=default_home(), profile=os.environ.get(ENV_PROFILE, "default"))
    return _PATHS


def set_paths(new_paths: AppPaths | None) -> AppPaths | None:
    """Install (or clear with ``None``) the process wide paths."""
    global _PATHS
    _PATHS = new_paths
    return _PATHS


def reset_paths() -> None:
    """Testing hook: drop the cached paths so ``ECC_HOME`` is re-read."""
    set_paths(None)