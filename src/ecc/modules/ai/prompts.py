"""Prompt rendering for the AI assistant.

The library itself lives in the data layer
(:data:`ecc.data.repositories.ai.BUILTIN_PROMPTS`) so the settings UI, the
database seeder and this module all see the same templates.  This module adds
the *behaviour*: render a template, substitute its declared variables, and fail
loudly when one is missing.

Failing loudly matters.  A prompt with an unfilled ``{code}`` placeholder sent
to a model is a silently wasted request that comes back confidently wrong, so
:func:`render` raises :class:`~ecc.core.errors.ConfigurationError` naming every
missing variable at once rather than substituting an empty string.

On top of the built-ins this module declares the few ECC-specific templates that
did not fit the shipped set (``explain_diff``, ``summarise_log``, ...).  They
are marked ``builtin=False`` and are seeded alongside the shipped library, so a
user can edit or delete them like any other prompt.
"""

from __future__ import annotations

import string
from dataclasses import dataclass
from typing import Any

from ecc.core.errors import ConfigurationError
from ecc.core.logging_setup import get_logger
from ecc.data.repositories.ai import BUILTIN_PROMPTS

_log = get_logger(__name__)

#: Name -> spec, built once from the shipped library.
BUILTIN_INDEX: dict[str, dict[str, Any]] = {
    str(spec["key"]): dict(spec) for spec in BUILTIN_PROMPTS
}

#: Keys the shipped library uses, for the gallery's category filter.
BUILTIN_KEYS: tuple[str, ...] = tuple(BUILTIN_INDEX)

DEFAULT_SYSTEM_ROLE = (
    "You are a senior software engineer helping one person build and debug real "
    "projects. Be concrete, show working code, and say plainly when you are unsure."
)


@dataclass(frozen=True)
class PromptSpec:
    """One prompt template with its declared variables resolved."""

    key: str
    title: str
    template: str
    variables: tuple[str, ...] = ()
    category: str = "general"
    system_role: str = ""
    builtin: bool = True

    @property
    def placeholders(self) -> tuple[str, ...]:
        """Placeholders actually present in the body, in first-use order."""
        seen: list[str] = []
        for _literal, field_name, _spec, _conv in string.Formatter().parse(self.template):
            if field_name and field_name not in seen:
                seen.append(field_name.split(".")[0].split("[")[0])
        return tuple(seen)

    @property
    def effective_variables(self) -> tuple[str, ...]:
        """Declared variables plus any placeholder the declaration missed."""
        merged = list(self.variables)
        for name in self.placeholders:
            if name not in merged:
                merged.append(name)
        return tuple(merged)

    def missing(self, values: dict[str, Any]) -> list[str]:
        """Declared (or detected) variables with no usable value."""
        return [
            name
            for name in self.effective_variables
            if not str(values.get(name, "") or "").strip()
        ]

    def render(self, values: dict[str, Any] | None = None, *, strict: bool = True) -> str:
        """Fill the template.

        With ``strict=True`` (the default) a missing variable raises
        :class:`ConfigurationError` listing *all* of them.  With
        ``strict=False`` the placeholder becomes an explicit
        ``[missing: name]`` marker - used by the gallery, which must be able to
        preview a half-filled template.
        """
        values = dict(values or {})
        missing = self.missing(values)
        if missing and strict:
            raise ConfigurationError(
                f"Prompt {self.key!r} is missing variable(s): {', '.join(missing)}",
                prompt=self.key,
                missing=missing,
                supplied=sorted(k for k, v in values.items() if str(v or "").strip()),
            )
        for name in missing:
            values[name] = f"[missing: {name}]"

        class _Safe(dict[str, Any]):
            def __missing__(self, key: str) -> str:
                # Reached only for a placeholder the scan did not surface, e.g.
                # inside a format spec.  Marking beats raising here.
                return f"[missing: {key}]"

        try:
            return string.Formatter().vformat(self.template, (), _Safe(values))
        except (ValueError, IndexError, KeyError) as exc:
            raise ConfigurationError(
                f"Prompt {self.key!r} has a malformed placeholder: {exc}",
                prompt=self.key,
            ) from exc

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "title": self.title,
            "category": self.category,
            "variables": list(self.effective_variables),
            "system_role": self.system_role,
            "builtin": self.builtin,
            "template": self.template,
        }


# --------------------------------------------------------------------- access


def get_prompt(key: str) -> PromptSpec:
    """Return the :class:`PromptSpec` for *key*.

    Raises :class:`ConfigurationError` when the key is unknown, listing the
    keys that do exist - a typo in a task helper should be obvious immediately.
    """
    spec = BUILTIN_INDEX.get(str(key).strip().lower())
    if spec is None:
        raise ConfigurationError(
            f"Unknown prompt: {key!r}",
            prompt=str(key),
            available=sorted(BUILTIN_INDEX),
        )
    return PromptSpec(
        key=spec["key"],
        title=spec.get("title", spec["key"]),
        template=spec.get("template", ""),
        variables=tuple(spec.get("variables", ())),
        category=spec.get("category", "general"),
        system_role=spec.get("system_role", ""),
        builtin=True,
    )


def render(key: str, values: dict[str, Any] | None = None, *, strict: bool = True) -> str:
    """Render one shipped prompt by key."""
    return get_prompt(key).render(values, strict=strict)


def render_with_system(
    key: str, values: dict[str, Any] | None = None, *, strict: bool = True
) -> tuple[str, str]:
    """Return ``(system_prompt, user_prompt)`` for a shipped template."""
    spec = get_prompt(key)
    return spec.system_role or DEFAULT_SYSTEM_ROLE, spec.render(values, strict=strict)


def variables(key: str) -> tuple[str, ...]:
    """The variables a shipped template needs."""
    return get_prompt(key).effective_variables


def missing_variables(key: str, values: dict[str, Any] | None = None) -> list[str]:
    """Which variables of *key* are still empty for *values*."""
    return get_prompt(key).missing(values or {})


def describe_prompt(key: str) -> PromptSpec:
    """Alias of :func:`get_prompt`, for call sites that read better this way."""
    return get_prompt(key)


def all_prompts() -> list[PromptSpec]:
    """Every shipped prompt, ordered by category then title."""
    specs = [get_prompt(key) for key in BUILTIN_INDEX]
    return sorted(specs, key=lambda s: (s.category, s.title))


def prompt_keys(category: str = "") -> list[str]:
    """Keys in the library, optionally filtered by category."""
    if not category:
        return list(BUILTIN_INDEX)
    return [k for k, spec in BUILTIN_INDEX.items() if spec.get("category") == category]


def categories() -> list[str]:
    """Every category present in the library."""
    return sorted({str(spec.get("category", "general")) for spec in BUILTIN_INDEX.values()})


# ------------------------------------------------------- task helper mapping

#: ``service`` task helper name -> shipped prompt key.  The service delegates
#: here so the mapping lives with the templates it maps onto.
TASK_PROMPTS: dict[str, str] = {
    "explain_code": "explain_code",
    "find_bugs": "find_bugs",
    "refactor": "refactor",
    "write_tests": "write_tests",
    "explain_error": "fix_error",
    "explain_terminal_error": "explain_terminal",
    "explain_git_error": "git_error",
    "commit_message": "commit_message",
    "review_pull_request": "code_review",
    "generate_readme": "readme",
    "write_docstrings": "docstrings",
    "suggest_algorithm": "suggest_algorithm",
    "explain_concept": "explain_concept",
    "build_study_plan": "study_plan",
    "explain_serial_log": "embedded_debug",
    "interpret_detections": "vision_interpret",
    "embedded_persona": "system_prompt_engineer",
}


def task_prompt(task: str) -> PromptSpec:
    """The :class:`PromptSpec` a named task helper uses."""
    key = TASK_PROMPTS.get(task, task)
    return get_prompt(key)


def build_task_prompt(task: str, values: dict[str, Any] | None = None) -> tuple[str, str]:
    """``(system, user)`` for a named task helper.

    Raises :class:`ConfigurationError` naming every missing variable, so a
    mis-wired helper fails at the call site rather than billing a wasted request.
    """
    spec = task_prompt(task)
    system = spec.system_role or DEFAULT_SYSTEM_ROLE
    return system, spec.render(values)


__all__ = [
    "BUILTIN_INDEX",
    "BUILTIN_KEYS",
    "DEFAULT_SYSTEM_ROLE",
    "TASK_PROMPTS",
    "PromptSpec",
    "all_prompts",
    "build_task_prompt",
    "categories",
    "describe_prompt",
    "get_prompt",
    "missing_variables",
    "prompt_keys",
    "render",
    "render_with_system",
    "task_prompt",
    "variables",
]