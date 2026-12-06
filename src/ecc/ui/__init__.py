"""Application shell: main window, bottom panel, palette and bootstrap."""

from __future__ import annotations

from ecc.ui.app import build_app, build_services, main, parse_args
from ecc.ui.bottom import BottomPanel, LogViewer, ProblemsPanel
from ecc.ui.palette import CommandPalette
from ecc.ui.shell import ShellWidget, Sidebar
from ecc.ui.theme import ACCENT, dark_stylesheet, light_stylesheet, stylesheet
from ecc.ui.window import LAYOUT_KEY, MainWindow

__all__ = [
    "ACCENT",
    "LAYOUT_KEY",
    "BottomPanel",
    "CommandPalette",
    "LogViewer",
    "MainWindow",
    "ProblemsPanel",
    "ShellWidget",
    "Sidebar",
    "build_app",
    "build_services",
    "dark_stylesheet",
    "light_stylesheet",
    "main",
    "parse_args",
    "stylesheet",
]
