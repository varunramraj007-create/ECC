"""Pygments-backed :class:`QSyntaxHighlighter` for the code editor.

Why Pygments: it already knows 500+ languages and degrades gracefully, and
writing tokenisers for Python, C, Rust, JS *and* YAML by hand is a bad use of a
weekend.  The cost is that it is pure Python, so highlighting is only applied to
the blocks Qt asks for (the visible ones), which is why this stays out of the
typing hot path.

The Qt/Pygments bridge is deliberately thin:

* :func:`lexer_for` maps a path to a Pygments lexer, or ``None`` for plain text.
* :class:`CodeHighlighter` converts Pygments token types to
  :class:`QTextCharFormat` objects, caching them because ``highlightBlock`` runs
  for every visible line on every keystroke.

Pygments is optional.  If the import fails the module still loads, ``lexer_for``
returns ``None`` and the editor shows uncoloured text - far better than the IDE
failing to open.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtGui import QColor, QFont, QSyntaxHighlighter, QTextCharFormat, QTextDocument

from ecc.core.logging_setup import get_logger
from ecc.data.repositories.projects import detect_language

try:  # pragma: no cover - the import itself is the test
    from pygments.lexers import get_lexer_by_name
    from pygments.token import Comment, Keyword, Token, Whitespace

    PYGMENTS_AVAILABLE = True
except ImportError:  # pragma: no cover - pygments is an optional dependency
    PYGMENTS_AVAILABLE = False
    get_lexer_by_name = None  # type: ignore[assignment]
    Token = Comment = Keyword = Whitespace = None  # type: ignore[misc,assignment]

_log = get_logger(__name__)

#: ECC language id -> Pygments lexer alias.  ``""`` means "plain text".
LANGUAGE_LEXERS: dict[str, str] = {
    "python": "python",
    "c": "c",
    "cpp": "cpp",
    "arduino": "cpp",  # Arduino sketches are C++ with a prelude
    "javascript": "javascript",
    "typescript": "typescript",
    "html": "html",
    "css": "css",
    "scss": "scss",
    "less": "less",
    "bash": "bash",
    "json": "json",
    "yaml": "yaml",
    "sql": "sql",
    "markdown": "markdown",
    "java": "java",
    "rust": "rust",
    "go": "go",
    "kotlin": "kotlin",
    "ruby": "ruby",
    "php": "php",
    "csharp": "csharp",
    "xml": "xml",
    "toml": "toml",
    "ini": "ini",
    "powershell": "powershell",
    "dockerfile": "docker",
    "make": "makefile",
    "makefile": "makefile",
    "lua": "lua",
    "vim": "vim",
    "diff": "diff",
    "jsonc": "json",
    "rst": "rst",
    "tex": "tex",
    "matlab": "matlab",
    "r": "r",
    "perl": "perl",
    "scala": "scala",
    "haskell": "haskell",
    "elixir": "elixir",
    "clojure": "clojure",
    "scheme": "scheme",
    "fortran": "fortran",
    "verilog": "verilog",
    "systemverilog": "systemverilog",
    "vhdl": "vhdl",
    "zig": "zig",
    "jupyter": "python",
    "text": "",
    "git": "",
}

#: Extension -> language shortcuts, used before falling back to the shared
#: :func:`ecc.data.repositories.projects.detect_language`.
EXTENSION_LANGUAGES: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".pyw": "python",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".ino": "arduino",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".html": "html",
    ".htm": "html",
    ".xml": "xml",
    ".css": "css",
    ".scss": "scss",
    ".less": "less",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
    ".ps1": "powershell",
    ".json": "json",
    ".jsonc": "json",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".toml": "toml",
    ".sql": "sql",
    ".md": "markdown",
    ".markdown": "markdown",
    ".rst": "rst",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".rs": "rust",
    ".go": "go",
    ".rb": "ruby",
    ".php": "php",
    ".cs": "csharp",
    ".lua": "lua",
    ".tex": "tex",
    ".diff": "diff",
    ".patch": "diff",
    ".zig": "zig",
    ".v": "verilog",
    ".sv": "systemverilog",
    ".vhd": "vhdl",
}

#: Dark-theme colours (One-Dark-ish, matching the rest of the shell).
#: Keys are Pygments token names lowercased with the ``Token.`` prefix removed;
#: lookup walks up the token hierarchy, so parents act as fallbacks.
THEME: dict[str, str] = {
    "text": "#abb2bf",
    "comment": "#5c6370",
    "keyword": "#c678dd",
    "keyword.type": "#e5c07b",
    "operator": "#56b6c2",
    "punctuation": "#abb2bf",
    "string": "#98c379",
    "literal.string": "#98c379",
    "literal.string.escape": "#56b6c2",
    "literal": "#98c379",
    "number": "#d19a66",
    "literal.number": "#d19a66",
    "name": "#abb2bf",
    "name.function": "#61afef",
    "name.class": "#e5c07b",
    "name.builtin": "#d19a66",
    "name.builtin.pseudo": "#d19a66",
    "name.decorator": "#e5c07b",
    "name.tag": "#e06c75",
    "name.attribute": "#d19a66",
    "constant": "#d19a66",
    "variable": "#e06c75",
    "generic": "#abb2bf",
    "generic.heading": "#e5c07b",
    "generic.strong": "#e5c07b",
    "error": "#f2777a",
}


def language_for(path: str | Path) -> str:
    """ECC language id for *path*, preferring the local extension table."""
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix in EXTENSION_LANGUAGES:
        return EXTENSION_LANGUAGES[suffix]
    return detect_language(target)


def lexer_name_for(path: str | Path) -> str:
    """Pygments alias for *path*; ``""`` means plain text."""
    return LANGUAGE_LEXERS.get(language_for(path), "")


def lexer_for(path: str | Path) -> Any:
    """Return a Pygments lexer instance for *path*.

    ``None`` means "plain text" - unknown extension, or Pygments not installed.
    Callers must treat ``None`` as a valid answer, not as a failure.
    """
    alias = lexer_name_for(path)
    if not alias or not PYGMENTS_AVAILABLE or get_lexer_by_name is None:
        return None
    try:
        return get_lexer_by_name(alias, stripnl=False, ensurenl=False)
    except Exception as exc:  # noqa: BLE001 - a missing lexer is not fatal
        _log.debug("highlighter.lexer_unavailable alias=%s error=%s", alias, exc)
        return None


class CodeHighlighter(QSyntaxHighlighter):
    """Applies a Pygments lexer to a :class:`QTextDocument`."""

    def __init__(self, parent: QTextDocument | None = None, path: str | Path = "") -> None:
        super().__init__(parent)
        self._path = str(path)
        self._lexer: Any = None
        self._formats: dict[Any, QTextCharFormat] = {}
        self.set_path(path)

    # ------------------------------------------------------------------ setup
    def set_path(self, path: str | Path) -> None:
        """Swap the lexer and re-colour the document for *path*."""
        self._path = str(path)
        self._lexer = lexer_for(path)
        self._formats.clear()
        self.rehighlight()

    @property
    def path(self) -> str:
        return self._path

    @property
    def language(self) -> str:
        return language_for(self._path)

    @property
    def lexer_name(self) -> str:
        return lexer_name_for(self._path)

    def has_lexer(self) -> bool:
        """False when the file is displayed as plain text."""
        return self._lexer is not None

    def set_theme(self, theme: dict[str, str]) -> None:
        """Override the colour table (called when the app theme changes)."""
        THEME.clear()
        THEME.update(theme)
        self._formats.clear()
        self.rehighlight()

    # ----------------------------------------------------------------- render
    def highlightBlock(self, text: str) -> None:  # noqa: N802 - Qt API name
        """Tokenise one line and apply the matching character formats.

        Pygments lexers carry state across lines (block comments, here-docs),
        so each line is fed with a trailing newline: that keeps the lexer in
        ``Lexer`` (multi-line) mode and preserves its internal position.
        """
        if self._lexer is None:
            return
        try:
            tokens = self._lexer.get_tokens(text + "\n")
        except Exception as exc:  # noqa: BLE001 - never break painting
            _log.debug("highlighter.tokenise_failed path=%s error=%s", self._path, exc)
            return
        index = 0
        for ttype, value in tokens:
            if not value:
                continue
            length = len(value)
            index += length
            if ttype is Whitespace:
                continue
            self.setFormat(index - length, length, self._format_for(ttype))

    # --------------------------------------------------------------- internals
    def _format_for(self, ttype: Any) -> QTextCharFormat:
        cached = self._formats.get(ttype)
        if cached is not None:
            return cached
        colour, bold, italic = self._style_for(ttype)
        fmt = QTextCharFormat()
        if colour:
            fmt.setForeground(QColor(colour))
        fmt.setFontWeight(QFont.Weight.Bold if bold else QFont.Weight.Normal)
        fmt.setFontItalic(italic)
        self._formats[ttype] = fmt
        return fmt

    @staticmethod
    def _style_for(ttype: Any) -> tuple[str, bool, bool]:
        """Walk the token hierarchy until a theme entry is found.

        Pygments nests tokens (``Token.Literal.String.Doc``); an exact-match
        table would leave most of them uncoloured.
        """
        if not PYGMENTS_AVAILABLE:
            return THEME["text"], False, False
        token = ttype
        bold = italic = False
        while token is not None:
            if token in Keyword:
                bold = True
            elif token in Comment:
                italic = True
            key = str(token).lower().replace("token.", "")
            colour = THEME.get(key)
            if colour:
                return colour, bold, italic
            token = token.parent
        return THEME["text"], bold, italic

    def format_for_token(self, ttype: Any) -> QTextCharFormat:
        """Public accessor so other painters can reuse the cached formats."""
        return self._format_for(ttype)


def make_highlighter(document: QTextDocument, path: str | Path) -> CodeHighlighter:
    """Constructor used by :class:`~ecc.modules.ide.view.CodeEditor`."""
    return CodeHighlighter(document, path)


__all__ = [
    "EXTENSION_LANGUAGES",
    "LANGUAGE_LEXERS",
    "PYGMENTS_AVAILABLE",
    "THEME",
    "CodeHighlighter",
    "lexer_for",
    "lexer_name_for",
    "language_for",
    "make_highlighter",
]