"""Dark and light stylesheets for the application shell.

One function per theme returning a Qt stylesheet string.  Module views use
the palette roles and the ``runStatus`` / ``languageBadge`` object names where
they need accent colours, so switching themes restyles the whole app without
touching any module.
"""

from __future__ import annotations

ACCENT = "#4c8dff"


def dark_stylesheet(*, accent: str = ACCENT) -> str:
    return f"""
QMainWindow, QWidget {{ background-color: #1e222b; color: #c8d0dc; }}
QListWidget, QTreeWidget, QTableWidget {{
    background-color: #232936; alternate-background-color: #262d3d;
    border: 1px solid #333b4d; border-radius: 4px;
}}
QListWidget::item:selected, QTreeWidget::item:selected {{
    background-color: #2f3a55; color: #ffffff;
}}
QTabWidget::pane {{ border: 1px solid #333b4d; }}
QTabBar::tab {{ background: #232936; padding: 6px 12px; border-top-left-radius: 4px; border-top-right-radius: 4px; }}
QTabBar::tab:selected {{ background: #2f3a55; color: #ffffff; }}
QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: #14171f; border: 1px solid #333b4d; border-radius: 4px;
    selection-background-color: {accent};
}}
QPushButton {{
    background-color: #2b3345; border: 1px solid #3d4763; border-radius: 4px; padding: 5px 12px;
}}
QPushButton:hover {{ background-color: #35405a; }}
QPushButton:pressed {{ background-color: {accent}; color: #ffffff; }}
QPushButton:disabled {{ color: #5c6370; }}
QSplitter::handle {{ background-color: #333b4d; }}
QStatusBar {{ background-color: #171b24; }}
QMenuBar {{ background-color: #171b24; }}
QMenuBar::item:selected {{ background-color: #2f3a55; }}
QMenu {{ background-color: #232936; border: 1px solid #333b4d; }}
QMenu::item:selected {{ background-color: {accent}; color: #ffffff; }}
QToolTip {{ background-color: #2f3a55; color: #ffffff; border: none; }}
QGroupBox {{ border: 1px solid #333b4d; border-radius: 4px; margin-top: 12px; font-weight: bold; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; }}
QScrollBar:vertical {{ background: #1e222b; width: 12px; }}
QScrollBar::handle:vertical {{ background: #3d4763; min-height: 24px; border-radius: 4px; }}
QScrollBar:horizontal {{ background: #1e222b; height: 12px; }}
QScrollBar::handle:horizontal {{ background: #3d4763; min-width: 24px; border-radius: 4px; }}
#runStatus {{ font-weight: bold; }}
#languageBadge {{
    background-color: #2b3345; border: 1px solid #3d4763;
    border-radius: 4px; padding: 2px 8px;
}}
"""


def light_stylesheet(*, accent: str = ACCENT) -> str:
    return f"""
QMainWindow, QWidget {{ background-color: #f4f5f7; color: #22262e; }}
QListWidget, QTreeWidget, QTableWidget {{
    background-color: #ffffff; alternate-background-color: #f0f2f5;
    border: 1px solid #d4d9e2; border-radius: 4px;
}}
QListWidget::item:selected, QTreeWidget::item:selected {{
    background-color: #d7e3ff; color: #111111;
}}
QTabWidget::pane {{ border: 1px solid #d4d9e2; }}
QTabBar::tab {{ background: #e8ebf0; padding: 6px 12px; border-top-left-radius: 4px; border-top-right-radius: 4px; }}
QTabBar::tab:selected {{ background: #ffffff; }}
QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: #ffffff; border: 1px solid #d4d9e2; border-radius: 4px;
    selection-background-color: {accent};
}}
QPushButton {{
    background-color: #e8ebf0; border: 1px solid #c6cdd8; border-radius: 4px; padding: 5px 12px;
}}
QPushButton:hover {{ background-color: #dde3ec; }}
QPushButton:pressed {{ background-color: {accent}; color: #ffffff; }}
QPushButton:disabled {{ color: #9aa1ad; }}
QSplitter::handle {{ background-color: #d4d9e2; }}
QStatusBar {{ background-color: #e8ebf0; }}
QMenuBar {{ background-color: #e8ebf0; }}
QMenuBar::item:selected {{ background-color: #d7e3ff; }}
QMenu {{ background-color: #ffffff; border: 1px solid #d4d9e2; }}
QMenu::item:selected {{ background-color: {accent}; color: #ffffff; }}
QToolTip {{ background-color: #22262e; color: #ffffff; border: none; }}
QGroupBox {{ border: 1px solid #d4d9e2; border-radius: 4px; margin-top: 12px; font-weight: bold; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; }}
#runStatus {{ font-weight: bold; }}
#languageBadge {{
    background-color: #e8ebf0; border: 1px solid #c6cdd8;
    border-radius: 4px; padding: 2px 8px;
}}
"""


def stylesheet(theme: str = "dark", *, accent: str = ACCENT) -> str:
    """Return the stylesheet for *theme* (``"dark"`` or ``"light"``)."""
    if theme.strip().lower() == "light":
        return light_stylesheet(accent=accent)
    return dark_stylesheet(accent=accent)


__all__ = ["ACCENT", "dark_stylesheet", "light_stylesheet", "stylesheet"]
