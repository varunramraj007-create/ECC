"""Symbol extraction for "go to symbol", outlines and completion.

Kept deliberately Qt-free so it can be unit tested and reused from workers.

Two strategies are used, picked by language:

``python``
    A real :mod:`ast` walk.  It gives exact line numbers, qualified names
    (``Class.method``), signatures reconstructed from the argument list and
    docstrings - things a regex cannot produce reliably.

``everything else``
    A pragmatic line scanner.  It splits every line into *head* (before the
    first brace) and *tail*, tracks an indentation context stack, and skips
    preprocessor noise, block comments and blank lines.  That is enough to tell
    a class member from a free function, and to ignore one-line bodies so their
    inner statements are not mistaken for symbols.  It is a heuristic: it will
    miss macros behind a preprocessor conditional and anything inside a raw
    string, but it never crashes on a half-typed buffer.

Every extractor returns plain dicts shaped exactly like the columns of
:class:`ecc.data.models.CodeSymbol` minus ``id``/``file_id``, so the caller can
hand them straight to ``SymbolRepository``.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ecc.core.logging_setup import get_logger
from ecc.data.repositories.projects import detect_language

_log = get_logger(__name__)

#: Column widths on the model are generous but finite - clip to fit.
MAX_SIGNATURE = 300
MAX_DOCSTRING = 400
MAX_NAME = 255

#: Languages handled by the generic line scanner.
SCANNER_LANGUAGES = frozenset(
    {"c", "cpp", "arduino", "javascript", "typescript", "java", "rust", "go"}
)

#: Line-comment prefixes, used by the editor's toggle-comment action.
LINE_COMMENTS: dict[str, tuple[str, ...]] = {
    "python": ("#",),
    "c": ("//",),
    "cpp": ("//",),
    "arduino": ("//",),
    "javascript": ("//",),
    "typescript": ("//",),
    "java": ("//",),
    "rust": ("//",),
    "go": ("//",),
    "sql": ("--",),
    "lua": ("--",),
    "bash": ("#",),
    "powershell": ("#",),
    "make": ("#",),
    "yaml": ("#",),
    "toml": ("#",),
    "ini": (";", "#"),
    "css": ("/*",),
    "html": ("<!--",),
}

#: Block-comment pairs for languages that have them.
BLOCK_COMMENTS: dict[str, tuple[tuple[str, str], ...]] = {
    "c": (("/*", "*/"),),
    "cpp": (("/*", "*/"),),
    "arduino": (("/*", "*/"),),
    "javascript": (("/*", "*/"),),
    "typescript": (("/*", "*/"),),
    "java": (("/*", "*/"),),
    "rust": (("/*", "*/"),),
    "go": (("/*", "*/"),),
    "css": (("/*", "*/"),),
    "html": (("<!--", "-->"),),
    "sql": (("/*", "*/"),),
}

#: Trailing qualifiers that may sit between a signature and its opening brace.
_QUALIFIER_RE = re.compile(
    r"\s*(?:const\s*(?:volatile\s*)?|noexcept|override|final|throw\s*\([^)]*\)|=\s*0|=\s*default)\s*$"
)
#: Access labels sit at the class indentation but do not close the class scope.
_ACCESS_LABEL_RE = re.compile(
    r"^(?:public|private|protected|signals|slots|package|export|default)\s*:(?!:)"
)


def line_comments(language: str) -> tuple[str, ...]:
    """Line-comment prefixes for *language* (at least one, never empty)."""
    return LINE_COMMENTS.get((language or "").lower(), ("#",))


def block_comments(language: str) -> tuple[tuple[str, str], ...]:
    """Block-comment delimiter pairs for *language*."""
    return BLOCK_COMMENTS.get((language or "").lower(), ())


def indent_unit(language: str) -> int:
    """Number of columns one indent level is worth for *language*."""
    return 4


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _row(
    *,
    name: str,
    qualified_name: str,
    kind: str,
    language: str,
    line: int,
    end_line: int | None = None,
    column: int = 0,
    signature: str = "",
    docstring: str = "",
) -> dict[str, Any]:
    """Build one ``CodeSymbol``-shaped row (minus ``id`` / ``file_id``)."""
    return {
        "name": name[:MAX_NAME],
        "qualified_name": qualified_name[:MAX_NAME],
        "kind": kind,
        "language": language,
        "line": max(int(line), 1),
        "end_line": max(int(end_line or line), 1),
        "column": max(int(column), 0),
        "signature": _clip(signature, MAX_SIGNATURE),
        "docstring": _clip(docstring, MAX_DOCSTRING),
    }


# ====================================================================== python


class _PythonVisitor(ast.NodeVisitor):
    """Collect module-level and nested symbols from a parsed module."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.rows: list[dict[str, Any]] = []
        self._stack: list[tuple[str, str]] = []

    @property
    def _qualified(self) -> str:
        return ".".join(name for name, _kind in self._stack)

    def _emit(self, node: ast.AST, name: str, kind: str, signature: str) -> None:
        qualified = f"{self._qualified}.{name}" if self._qualified else name
        self.rows.append(
            _row(
                name=name,
                qualified_name=qualified,
                kind=kind,
                language="python",
                line=getattr(node, "lineno", 1),
                end_line=getattr(node, "end_lineno", None),
                column=getattr(node, "col_offset", 0),
                signature=signature,
                docstring=ast.get_docstring(node) or "",
            )
        )

    def visit_ClassDef(self, node: ast.ClassDef) -> None:  # noqa: N802
        bases = ", ".join(ast.unparse(base) for base in node.bases)
        signature = f"class {node.name}({bases})" if bases else f"class {node.name}"
        self._emit(node, node.name, "class", signature)
        self._stack.append((node.name, "class"))
        self.generic_visit(node)
        self._stack.pop()

    def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        kind = "method" if self._stack and self._stack[-1][1] == "class" else "function"
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        try:
            args = ast.unparse(node.args)
        except (ValueError, AttributeError):  # pragma: no cover - defensive
            args = "..."
        signature = f"{prefix} {node.name}({args})"
        if node.returns is not None:
            try:
                signature += f" -> {ast.unparse(node.returns)}"
            except (ValueError, AttributeError):  # pragma: no cover
                pass
        self._emit(node, node.name, kind, signature)
        self._stack.append((node.name, kind))
        self.generic_visit(node)
        self._stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        self._function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802
        self._function(node)

    def visit_Assign(self, node: ast.Assign) -> None:  # noqa: N802
        # Only module-level names: constants and configuration values.  Anything
        # nested is local bookkeeping and would drown the outline.
        if self._stack:
            return
        value = ""
        if isinstance(node.value, ast.Constant):
            value = repr(node.value.value)
        for target in node.targets:
            if not isinstance(target, ast.Name):
                continue
            kind = "constant" if target.id.isupper() else "variable"
            self.rows.append(
                _row(
                    name=target.id,
                    qualified_name=target.id,
                    kind=kind,
                    language="python",
                    line=node.lineno,
                    end_line=node.end_lineno,
                    column=node.col_offset,
                    signature=f"{target.id} = {value}" if value else target.id,
                )
            )

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:  # noqa: N802
        if self._stack or not isinstance(node.target, ast.Name):
            return
        annotation = ""
        try:
            annotation = ast.unparse(node.annotation)
        except (ValueError, AttributeError):  # pragma: no cover
            annotation = ""
        kind = "constant" if node.target.id.isupper() else "variable"
        self.rows.append(
            _row(
                name=node.target.id,
                qualified_name=node.target.id,
                kind=kind,
                language="python",
                line=node.lineno,
                end_line=node.end_lineno,
                column=node.col_offset,
                signature=f"{node.target.id}: {annotation}",
            )
        )


def python_symbols(text: str) -> list[dict[str, Any]]:
    """Extract Python symbols with a real AST walk.

    Falls back to a line regex when the buffer does not parse - a syntax error
    is the normal state of a file while it is being typed, and losing the
    outline entirely because of one stray keystroke is unacceptable.
    """
    if not text.strip():
        return []
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError) as exc:
        _log.debug("symbols.python_parse_failed error=%s", exc)
        return _regex_python(text)
    visitor = _PythonVisitor(text)
    try:
        visitor.visit(tree)
    except RecursionError:  # pragma: no cover - pathological nesting
        _log.warning("symbols.python_visit_recursion_limit")
        return _regex_python(text)
    visitor.rows.sort(key=lambda row: (row["line"], row["column"]))
    return visitor.rows


_PY_FALLBACK_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<kw>async\s+def|def|class)\s+(?P<name>\w+)")


def _regex_python(text: str) -> list[dict[str, Any]]:
    """``def``/``class`` scan used while the file does not parse."""
    rows: list[dict[str, Any]] = []
    stack: list[tuple[int, str, str]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        match = _PY_FALLBACK_RE.match(line)
        if match is None:
            continue
        indent = len(match.group("indent").expandtabs(4))
        while stack and stack[-1][0] >= indent:
            stack.pop()
        keyword = match.group("kw")
        name = match.group("name")
        kind = (
            "class"
            if keyword == "class"
            else ("method" if stack and stack[-1][2] == "class" else "function")
        )
        qualified = ".".join(item[1] for item in stack + [(indent, name, kind)])
        rows.append(
            _row(
                name=name,
                qualified_name=qualified,
                kind=kind,
                language="python",
                line=number,
                column=indent,
                signature=line.strip(),
            )
        )
        stack.append((indent, name, kind))
    return rows


# ============================================================ line scanner


@dataclass
class _Line:
    """One physical line, pre-split for the per-language matchers."""

    number: int
    indent: int
    raw: str
    stripped: str
    head: str  # text before the first ``{``
    tail: str  # text from the first ``{`` onwards ("" when there is none)

    @property
    def opens_block(self) -> bool:
        """True when the line leaves a scope open (``{`` that is not closed)."""
        if not self.tail:
            return False
        return self.tail.count("{") > self.tail.count("}")

    @property
    def inline_body(self) -> bool:
        """True for ``int f() { return 1; }`` - a body that closes on its line."""
        return bool(self.tail) and not self.opens_block


@dataclass
class _Context:
    """One open scope in the scanner stack."""

    indent: int
    kind: str
    name: str


@dataclass
class _Scanner:
    """Indentation-aware line scanner shared by the non-Python languages."""

    language: str
    lines: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    stack: list[_Context] = field(
        default_factory=lambda: [_Context(-1, "module", "")]
    )
    in_block_comment: bool = False
    #: The raw line currently being processed (``_skip`` needs it for #define).
    current_raw: str = ""

    @classmethod
    def build(cls, text: str, language: str) -> _Scanner:
        return cls(language=language, lines=text.splitlines())

    # -- public
    def scan(self) -> list[dict[str, Any]]:
        for number, raw in enumerate(self.lines, start=1):
            self._consume(number, raw)
        self.rows.sort(key=lambda row: (row["line"], row["column"]))
        return self.rows

    @property
    def in_type(self) -> bool:
        return any(
            ctx.kind in {"class", "struct", "interface", "impl", "trait", "enum"}
            for ctx in self.stack
        )

    # -- internals
    def matchers(self) -> list[Any]:  # pragma: no cover - overridden per language
        raise NotImplementedError

    def _skip(self, stripped: str) -> bool:
        """True when the line carries no code we care about."""
        if self.in_block_comment:
            if "*/" in stripped:
                self.in_block_comment = False
            return True
        if not stripped:
            return True
        if stripped.startswith(("//", "/*", "*")):
            if stripped.startswith("/*") and "*/" not in stripped:
                self.in_block_comment = True
            return True
        if stripped.startswith("#") and not _DEFINE_RE.match(self.current_raw):
            # Every preprocessor line is noise except #define, which is a symbol.
            return True
        return False

    def _consume(self, number: int, raw: str) -> None:
        self.current_raw = raw
        stripped = raw.strip()
        if self._skip(stripped):
            return
        indent = len(raw) - len(raw.lstrip(" \t"))
        if _ACCESS_LABEL_RE.match(stripped):
            # ``public:`` sits at the class indentation but must not close the
            # class scope - without this every member after it looks like a free
            # function.
            return
        while len(self.stack) > 1 and self.stack[-1].indent >= indent:
            self.stack.pop()
        brace = raw.find("{")
        line = _Line(
            number=number,
            indent=indent,
            raw=raw,
            stripped=stripped,
            head=(raw[:brace] if brace >= 0 else raw).strip(),
            tail=raw[brace:].strip() if brace >= 0 else "",
        )
        for matcher in self.matchers():
            if matcher(line):
                return

    # -- emit helpers used by the matchers
    def emit(
        self,
        line: _Line,
        kind: str,
        name: str,
        signature: str = "",
        docstring: str = "",
    ) -> None:
        if not name or name in {"|", "*", "}"}:
            return
        parent = self.stack[-1]
        qualified = f"{parent.name}.{name}" if parent.name else name
        self.rows.append(
            _row(
                name=name,
                qualified_name=qualified,
                kind=kind,
                language=self.language,
                line=line.number,
                column=line.indent,
                signature=signature,
                docstring=docstring or self.doc_above(line.number, line.indent),
            )
        )

    def doc_above(self, number: int, indent: int) -> str:
        """Join the comment block directly above *number*, if there is one."""
        collected: list[str] = []
        index = number - 2  # zero-based index of the previous line
        while index >= 0:
            text = self.lines[index].strip()
            if not text:
                break
            if text.startswith(("/**", "/*", "*/", "//", "#")):
                cleaned = (
                    text.lstrip("/*#")
                    .rstrip("*/")
                    .strip()
                    .lstrip("!")
                    .strip("*")
                    .strip()
                )
                if cleaned:
                    collected.append(cleaned)
                index -= 1
                continue
            break
        return " ".join(reversed(collected))

    def push(self, line: _Line, kind: str, name: str) -> None:
        """Open a scope, but only when the line actually leaves one open."""
        if line.opens_block:
            self.stack.append(_Context(line.indent, kind, name))

    def pop(self) -> None:
        if len(self.stack) > 1:
            self.stack.pop()

    def qualify(self, name: str) -> str:
        parent = self.stack[-1]
        return f"{parent.name}.{name}" if parent.name else name


def _strip_qualifiers(head: str) -> str:
    """Drop trailing ``const``/``noexcept``/``= 0`` so a signature ends in ``)``."""
    previous = None
    current = head.strip()
    while current != previous:
        previous = current
        current = _QUALIFIER_RE.sub("", current).strip()
    return current


# --------------------------------------------------------------- C / C++ / .ino

_DEFINE_RE = re.compile(r"^\s*#\s*define\s+(?P<name>\w+)(?:\((?P<args>[^)]*)\))?")
_KEYWORDS_NOT_FUNCS = frozenset(
    {
        "if", "for", "while", "switch", "catch", "return", "sizeof", "else",
        "do", "defined", "new", "delete", "throw", "using", "typedef",
    }
)
_C_TYPE_RE = re.compile(
    r"^(?:template\s*<[^>]*>\s*)?(?:typedef\s+)?"
    r"(?P<kw>class|struct|union|enum(?:\s+class)?|namespace|using)\s+(?P<name>\w+)"
)
_C_FUNC_RE = re.compile(
    r"^(?P<head>[A-Za-z_~][\w:<>,\s\*&]*?\b(?P<name>[A-Za-z_]\w*)\s*)\((?P<args>[^;{]*)\)\s*$"
)
_C_MEMBER_RE = re.compile(r"^(?P<name>[A-Za-z_]\w*)\s*\((?P<args>[^;{]*)\)\s*$")
_C_DECL_RE = re.compile(
    r"^(?:(?:virtual|static|inline|explicit|constexpr|friend|extern|mutable)\s+)*"
    r"(?:[\w:<>,\s\*&]+?\s+)?(?P<name>[A-Za-z_]\w*)\s*\((?P<args>[^;{]*)\)\s*$"
)


class _CScanner(_Scanner):
    def matchers(self) -> list[Any]:
        return [self._macro, self._type, self._function, self._declaration]

    def _macro(self, line: _Line) -> bool:
        match = _DEFINE_RE.match(line.raw)
        if match is None:
            return False
        args = match.group("args") or ""
        signature = (
            f"#define {match.group('name')}({args})"
            if args
            else f"#define {match.group('name')}"
        )
        self.emit(line, "macro", match.group("name"), signature)
        return True

    def _type(self, line: _Line) -> bool:
        match = _C_TYPE_RE.match(line.head)
        if match is None:
            return False
        keyword = match.group("kw")
        name = match.group("name")
        kind = {
            "class": "class",
            "struct": "struct",
            "union": "struct",
            "enum": "enum",
            "enum class": "enum",
            "namespace": "module",
            "typedef": "type",
            "using": "type",
        }.get(keyword, "type")
        if kind == "type" and keyword == "typedef":
            tail = line.stripped.rstrip(";").strip().split()
            name = tail[-1] if tail else name
        self.emit(line, kind, name, line.stripped)
        self.push(line, kind, name)
        return True

    def _function(self, line: _Line) -> bool:
        head = _strip_qualifiers(line.head)
        if "(" not in head or not head.endswith(")"):
            return False
        match: re.Match[str] | None = None
        if self.in_type and self.stack[-1].kind != "module":
            match = _C_MEMBER_RE.match(head)
            if match is not None:
                name = match.group("name")
                if name in _KEYWORDS_NOT_FUNCS:
                    return False
                self.emit(line, "method", name, line.stripped)
                self.push(line, "method", name)
                return True
        match = _C_FUNC_RE.match(head)
        if match is None:
            return False
        name = match.group("name")
        if name in _KEYWORDS_NOT_FUNCS:
            return False
        kind = "method" if self.in_type else "function"
        self.emit(line, kind, name, line.stripped)
        self.push(line, kind, name)
        return True

    def _declaration(self, line: _Line) -> bool:
        """Header-only member (``void draw(int x);``) - there is no body to find."""
        if not line.stripped.endswith(";") or not self.in_type:
            return False
        head = _strip_qualifiers(line.stripped.rstrip(";").strip())
        match = _C_DECL_RE.match(head)
        if match is None:
            return False
        name = match.group("name")
        if name in _KEYWORDS_NOT_FUNCS:
            return False
        self.emit(line, "method", name, line.stripped)
        return True


# --------------------------------------------------------------- JavaScript/TS

_JS_CLASS_RE = re.compile(
    r"^(?:export\s+(?:default\s+)?)?(?P<kw>class|interface|namespace|module|enum)\s+(?P<name>\w+)"
)
_JS_TYPE_RE = re.compile(r"^(?:export\s+)?(?:declare\s+)?type\s+(?P<name>\w+)")
_JS_FUNC_RE = re.compile(
    r"^(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s*\*?\s*(?P<name>\w+)"
    r"\s*(?:<[^>]*>)?\s*\("
)
_JS_ASSIGN_RE = re.compile(
    r"^(?:export\s+)?(?:const|let|var)\s+(?P<name>\w+)\s*(?::[^=]+)?=\s*(?P<tail>async\s*)?(?P<body>.*)$"
)
_JS_MEMBER_RE = re.compile(
    r"^(?:(?:public|private|protected|readonly|static|async|get|set)\s+)*\*?\s*"
    r"(?P<name>\w+)\s*\((?P<args>[^)]*)\)\s*(?::[^;{]+)?\s*$"
)
_JS_NOT_METHODS = frozenset(
    {"if", "for", "while", "switch", "catch", "function", "return", "do", "typeof"}
)


class _JSScanner(_Scanner):
    def matchers(self) -> list[Any]:
        return [self._class, self._type, self._function, self._member]

    def _class(self, line: _Line) -> bool:
        match = _JS_CLASS_RE.match(line.head)
        if match is None:
            return False
        keyword = match.group("kw")
        kind = {"class": "class", "interface": "interface", "enum": "enum"}.get(
            keyword, "module"
        )
        name = match.group("name")
        self.emit(line, kind, name, line.stripped)
        if keyword != "interface":
            self.push(line, kind, name)
        return True

    def _type(self, line: _Line) -> bool:
        match = _JS_TYPE_RE.match(line.stripped)
        if match is None:
            return False
        self.emit(line, "type", match.group("name"), line.stripped)
        return True

    def _function(self, line: _Line) -> bool:
        match = _JS_FUNC_RE.match(line.head)
        if match is not None:
            name = match.group("name")
            self.emit(line, "function", name, line.stripped)
            return True
        match = _JS_ASSIGN_RE.match(line.stripped)
        if match is None:
            return False
        name = match.group("name")
        body = match.group("body").strip()
        callable = "=>" in body or body.startswith("function") or bool(match.group("tail"))
        self.emit(line, "function" if callable else "variable", name, line.stripped)
        return True

    def _member(self, line: _Line) -> bool:
        head = _strip_qualifiers(line.head)
        if not self.in_type or "(" not in head or not head.endswith(")"):
            return False
        match = _JS_MEMBER_RE.match(head)
        if match is None:
            return False
        name = match.group("name")
        if name in _JS_NOT_METHODS or name == "constructor":
            return False
        self.emit(line, "method", name, line.stripped)
        self.push(line, "method", name)
        return True


# ---------------------------------------------------------------------- Java

_JAVA_TYPE_RE = re.compile(
    r"^(?:(?:public|private|protected|static|final|abstract|sealed)\s+)*"
    r"(?P<kw>class|interface|enum|record)\s+(?P<name>\w+)"
)
_JAVA_MEMBER_RE = re.compile(
    r"^(?P<mods>(?:(?:public|private|protected|static|final|abstract|synchronized|native|default)\s+)*)"
    r"(?:(?P<ret>[\w<>\[\],.?]+)\s+)?(?P<name>\w+)\s*\((?P<args>[^)]*)\)\s*(?P<tail>[;{]|$)"
)


class _JavaScanner(_Scanner):
    def matchers(self) -> list[Any]:
        return [self._type, self._member, self._field]

    def _type(self, line: _Line) -> bool:
        match = _JAVA_TYPE_RE.match(line.head)
        if match is None:
            return False
        keyword = match.group("kw")
        kind = {"interface": "interface", "enum": "enum"}.get(keyword, "class")
        name = match.group("name")
        self.emit(line, kind, name, line.stripped)
        self.push(line, kind, name)
        return True

    def _member(self, line: _Line) -> bool:
        match = _JAVA_MEMBER_RE.match(line.head)
        if match is None:
            return False
        if match.group("ret") is None and not match.group("mods"):
            return False  # a bare call, not a declaration
        name = match.group("name")
        if name in _KEYWORDS_NOT_FUNCS or name in {"new", "this", "super"}:
            return False
        kind = "method" if self.in_type else "function"
        self.emit(line, kind, name, line.stripped)
        self.push(line, kind, name)
        return True

    def _field(self, line: _Line) -> bool:
        if not self.in_type or not line.stripped.endswith(";"):
            return False
        head = line.stripped.rstrip(";").strip()
        if " " not in head or "(" in head:
            return False
        parts = head.split()
        if len(parts) < 2 or not re.fullmatch(r"\w+", parts[-1]):
            return False
        self.emit(line, "field", parts[-1], line.stripped)
        return True


# ---------------------------------------------------------------------- Rust

_RUST_ITEM_RE = re.compile(
    r'^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|unsafe\s+|const\s+|extern\s+"[^"]*"\s+)*'
    r"(?P<kw>fn|struct|enum|trait|impl|mod|type|union|macro_rules!|static|const)\s+(?P<rest>[^;{(]*)"
)
_RUST_KINDS = {
    "struct": "struct",
    "union": "struct",
    "enum": "enum",
    "trait": "trait",
    "impl": "impl",
    "mod": "module",
    "type": "type",
    "macro_rules!": "macro",
    "static": "constant",
    "const": "constant",
}


class _RustScanner(_Scanner):
    def matchers(self) -> list[Any]:
        return [self._item]

    def _item(self, line: _Line) -> bool:
        match = _RUST_ITEM_RE.match(line.head)
        if match is None:
            return False
        keyword = match.group("kw")
        rest = match.group("rest").strip()
        name = rest.split("!")[0].split("(")[0].split("<")[0].split(" ")[0].strip()
        if not name:
            return False
        if keyword == "fn":
            in_impl = any(ctx.kind == "impl" for ctx in self.stack)
            kind = "method" if in_impl else "function"
        else:
            kind = _RUST_KINDS.get(keyword, "variable")
        self.emit(line, kind, name, line.stripped)
        self.push(line, kind, name)
        return True


# ------------------------------------------------------------------------ Go

_GO_FUNC_RE = re.compile(r"^func\s+(?:\((?P<recv>[^)]*)\)\s*)?(?P<name>\w+)\s*\(")
_GO_TYPE_RE = re.compile(r"^type\s+(?P<name>\w+)\s+(?P<what>struct|interface|\S+)?")
_GO_CONST_RE = re.compile(r"^(?P<kw>const|var)\s+(?P<name>\w+)\b")


class _GoScanner(_Scanner):
    def matchers(self) -> list[Any]:
        return [self._function, self._type, self._const]

    def _function(self, line: _Line) -> bool:
        match = _GO_FUNC_RE.match(line.head)
        if match is None:
            return False
        kind = "method" if match.group("recv") else "function"
        self.emit(line, kind, match.group("name"), line.stripped)
        self.push(line, kind, match.group("name"))
        return True

    def _type(self, line: _Line) -> bool:
        match = _GO_TYPE_RE.match(line.head)
        if match is None:
            return False
        what = (match.group("what") or "").strip()
        kind = {"struct": "struct", "interface": "interface"}.get(what, "type")
        self.emit(line, kind, match.group("name"), line.stripped)
        self.push(line, kind, match.group("name"))
        return True

    def _const(self, line: _Line) -> bool:
        match = _GO_CONST_RE.match(line.stripped)
        if match is None:
            return False
        kind = "constant" if match.group("kw") == "const" else "variable"
        self.emit(line, kind, match.group("name"), line.stripped)
        return True


_SCANNERS: dict[str, type[_Scanner]] = {
    "c": _CScanner,
    "cpp": _CScanner,
    "arduino": _CScanner,
    "javascript": _JSScanner,
    "typescript": _JSScanner,
    "java": _JavaScanner,
    "rust": _RustScanner,
    "go": _GoScanner,
}


def scanner_symbols(text: str, language: str) -> list[dict[str, Any]]:
    """Regex/indentation extraction for the C-family, JS, Java, Rust and Go."""
    scanner = _SCANNERS.get(language)
    if scanner is None:
        return []
    return scanner.build(text, language).scan()


def extract_symbols(path: str | Path, text: str) -> list[dict[str, Any]]:
    """Extract symbol rows for *path* from *text*.

    Returns ``CodeSymbol``-shaped dicts (``file_id`` is left to the caller).
    An unsupported language yields an empty list rather than an error.
    """
    if text is None:
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            _log.debug("symbols.read_failed path=%s error=%s", path, exc)
            return []
    if not isinstance(text, str):
        raise TypeError("extract_symbols() expects the file contents as str")
    language = detect_language(path)
    try:
        if language == "python":
            return python_symbols(text)
        if language in SCANNER_LANGUAGES:
            return scanner_symbols(text, language)
    except Exception as exc:  # noqa: BLE001 - a broken buffer must not raise
        _log.warning("symbols.extract_failed path=%s language=%s error=%s", path, language, exc)
        return []
    _log.debug("symbols.no_extractor path=%s language=%s", path, language)
    return []


def outline(rows: list[dict[str, Any]], *, depth: int = 1) -> list[dict[str, Any]]:
    """Reduce *rows* to a shallow outline.

    ``depth`` counts qualified-name separators that are kept, so the default of
    1 yields module-level names plus their direct members - what an outline
    panel shows before the user expands anything.
    """
    limit = max(depth, 0)
    return [row for row in rows if row.get("qualified_name", "").count(".") <= limit]


__all__ = [
    "BLOCK_COMMENTS",
    "LINE_COMMENTS",
    "MAX_DOCSTRING",
    "MAX_SIGNATURE",
    "SCANNER_LANGUAGES",
    "block_comments",
    "extract_symbols",
    "indent_unit",
    "line_comments",
    "outline",
    "python_symbols",
    "scanner_symbols",
]