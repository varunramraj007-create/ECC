"""AI conversation, message and prompt-template persistence."""

from __future__ import annotations

import time
from typing import Any

from sqlalchemy import func, or_, select

from ecc.data.models import AIMessage, AIPromptTemplate, Conversation, Project
from ecc.data.repositories.base import BaseRepository

BUILTIN_PROMPTS: list[dict[str, Any]] = [
    {
        "key": "explain_code",
        "title": "Explain this code",
        "category": "code",
        "template": (
            "Explain the following {language} code line by line for an engineering "
            "student. Cover the algorithm, the data flow, any non-obvious syntax and "
            "likely bugs.\n\n```{language}\n{code}\n```"
        ),
        "variables": ["language", "code"],
        "system_role": "You are a precise senior software engineer and excellent technical teacher.",
    },
    {
        "key": "find_bugs",
        "title": "Review and find bugs",
        "category": "code",
        "template": (
            "Review this {language} code. List every bug, race condition, resource leak, "
            "off-by-one error and unchecked edge case you can find. For each one give the "
            "line, why it is wrong, and a corrected snippet.\n\n```{language}\n{code}\n```"
        ),
        "variables": ["language", "code"],
    },
    {
        "key": "refactor",
        "title": "Refactor for clarity",
        "category": "code",
        "template": (
            "Refactor this {language} code for readability and performance without changing "
            "behaviour. Explain each change and its rationale.\n\n```{language}\n{code}\n```"
        ),
        "variables": ["language", "code"],
    },
    {
        "key": "write_tests",
        "title": "Generate unit tests",
        "category": "code",
        "template": (
            "Write thorough unit tests for this {language} code using the standard test "
            "framework. Cover happy paths, boundaries and failure modes. Include edge cases "
            "you think the author missed.\n\n```{language}\n{code}\n```"
        ),
        "variables": ["language", "code"],
    },
    {
        "key": "fix_error",
        "title": "Diagnose an error",
        "category": "debug",
        "template": (
            "Diagnose this error and give the fix.\n\nLanguage: {language}\n"
            "Error:\n```\n{error}\n```\nRelevant code:\n```{language}\n{code}\n```"
        ),
        "variables": ["language", "error", "code"],
    },
    {
        "key": "explain_terminal",
        "title": "Explain a terminal error",
        "category": "debug",
        "template": (
            "I ran this command in {shell} and got this output. Explain what happened, why it "
            "failed, and how to fix it.\n\nCommand:\n```\n{command}\n```\nOutput:\n```\n{output}\n```"
        ),
        "variables": ["shell", "command", "output"],
    },
    {
        "key": "git_error",
        "title": "Explain a git error",
        "category": "git",
        "template": (
            "This git command failed. Explain the error and give the exact recovery steps.\n\n"
            "Repository state: {state}\nCommand:\n```\n{command}\n```\nOutput:\n```\n{output}\n```"
        ),
        "variables": ["state", "command", "output"],
    },
    {
        "key": "commit_message",
        "title": "Write a commit message",
        "category": "git",
        "template": (
            "Write a Conventional Commits message for these changes. Subject under 72 chars, "
            "imperative mood, then a body explaining *why*.\n\nBranch: {branch}\nDiff summary:\n{diff}"
        ),
        "variables": ["branch", "diff"],
    },
    {
        "key": "code_review",
        "title": "Review a pull request",
        "category": "git",
        "template": (
            "Review this pull request as a demanding senior reviewer. Group findings as "
            "blocking / should-fix / nitpick, and cite specific lines.\n\nTitle: {title}\n"
            "Description: {description}\nDiff:\n```diff\n{diff}\n```"
        ),
        "variables": ["title", "description", "diff"],
    },
    {
        "key": "readme",
        "title": "Generate a README",
        "category": "docs",
        "template": (
            "Write a professional README.md for this project: badge line, one-paragraph pitch, "
            "features, install, usage, configuration, project layout and contributing.\n\n"
            "Project: {name}\nDescription: {description}\nFiles:\n{files}"
        ),
        "variables": ["name", "description", "files"],
    },
    {
        "key": "docstrings",
        "title": "Write documentation",
        "category": "docs",
        "template": "Write docstrings (or equivalent) for this {language} code:\n\n```{language}\n{code}\n```",
        "variables": ["language", "code"],
    },
    {
        "key": "suggest_algorithm",
        "title": "Suggest an algorithm",
        "category": "dsa",
        "template": (
            "Problem: {problem}\nConstraints: {constraints}\n\nPropose 3 algorithms from easy to "
            "hard with time and space complexity, when each is appropriate, and a worked example."
        ),
        "variables": ["problem", "constraints"],
    },
    {
        "key": "explain_concept",
        "title": "Explain a DSA concept",
        "category": "dsa",
        "template": (
            "Explain {concept} for a computer engineering student. Start with intuition, then the "
            "formal definition, then an implementation, then complexity analysis, then when NOT to "
            "use it. Finish with two practice problems."
        ),
        "variables": ["concept"],
    },
    {
        "key": "study_plan",
        "title": "Build a study plan",
        "category": "learning",
        "template": (
            "Build a {weeks}-week study plan for {subject}. Target: {goal}. Available hours per "
            "week: {hours}. Include weekly milestones, practice problems and self-check questions."
        ),
        "variables": ["weeks", "subject", "goal", "hours"],
    },
    {
        "key": "embedded_debug",
        "title": "Debug embedded serial output",
        "category": "embedded",
        "template": (
            "This is serial output from an embedded board. Diagnose the problem. Consider timing, "
            "buffering, baud rate, watchdog resets, brownout and stack overflow.\n\n"
            "Board: {board}\nFirmware: {firmware}\nLog:\n```\n{log}\n```"
        ),
        "variables": ["board", "firmware", "log"],
    },
    {
        "key": "vision_interpret",
        "title": "Interpret CV detections",
        "category": "vision",
        "template": (
            "Interpret these computer-vision results and suggest pipeline improvements "
            "(accuracy, latency and false positives).\n\nPipeline: {pipeline}\n"
            "Detections: {detections}\nStats: {stats}"
        ),
        "variables": ["pipeline", "detections", "stats"],
    },
    {
        "key": "system_prompt_engineer",
        "title": "Act as embedded systems expert",
        "category": "persona",
        "template": (
            "You are an embedded systems engineer specialising in ESP32 and STM32. "
            "Focus on timing budgets, DMA, interrupt latency, power domains and memory maps."
        ),
        "variables": [],
    },
]


class ConversationRepository(BaseRepository[Conversation]):
    model = Conversation
    default_order = ("updated_at",)
    search_fields = ("title",)

    def recent(self, limit: int = 20, project_id: int | None = None) -> list[Conversation]:
        stmt = select(Conversation)
        if project_id is not None:
            stmt = stmt.where(Conversation.project_id == project_id)
        return list(
            self.session.execute(
                stmt.order_by(Conversation.is_pinned.desc(), Conversation.updated_at.desc()).limit(limit)
            ).scalars()
        )

    def search(self, query: str, limit: int = 50) -> list[tuple[Conversation, str]]:
        """Full-text-ish search across conversation titles and message bodies."""
        if not query.strip():
            return []
        escaped = query.replace("%", "")
        conversations = list(
            self.session.execute(
                select(Conversation).where(Conversation.title.ilike(f"%{escaped}%")).limit(limit)
            ).scalars()
        )
        hits = list(
            self.session.execute(
                select(AIMessage, Conversation)
                .join(Conversation, AIMessage.conversation_id == Conversation.id)
                .where(AIMessage.content.ilike(f"%{escaped}%"))
                .order_by(AIMessage.created_at.desc())
                .limit(limit)
            ).all()
        )
        seen = {c.id for c in conversations}
        for _message, conversation in hits:
            if conversation.id not in seen:
                conversations.append(conversation)
                seen.add(conversation.id)
        return [(c, query) for c in conversations]

    def create(
        self, title: str = "New conversation", *, project_id: int | None = None, kind: str = "chat"
    ) -> Conversation:
        return self.add(Conversation(title=title, project_id=project_id, kind=kind))

    def rename(self, conversation: Conversation, title: str) -> Conversation:
        conversation.title = title[:400]
        self.session.flush()
        return conversation

    def touch(self, conversation: Conversation) -> Conversation:
        conversation.updated_at = time.time()
        conversation.message_count = (
            self.session.execute(
                select(func.count())
                .select_from(AIMessage)
                .where(AIMessage.conversation_id == conversation.id)
            ).scalar_one()
        )
        self.session.flush()
        return conversation

    def delete(self, instance: Conversation) -> None:
        self.session.execute(
            AIMessage.__table__.delete().where(AIMessage.conversation_id == instance.id)
        )
        self.session.delete(instance)
        self.session.flush()

    def export(self, conversation: Conversation) -> dict[str, Any]:
        """Serialisable transcript for markdown / JSON export."""
        messages = list(
            self.session.execute(
                select(AIMessage)
                .where(AIMessage.conversation_id == conversation.id)
                .order_by(AIMessage.sequence)
            ).scalars()
        )
        return {
            "id": conversation.id,
            "title": conversation.title,
            "provider": conversation.provider,
            "model": conversation.model,
            "created_at": conversation.created_at,
            "updated_at": conversation.updated_at,
            "messages": [
                {
                    "sequence": m.sequence,
                    "role": m.role,
                    "content": m.content,
                    "model": m.model,
                    "tokens_in": m.tokens_in,
                    "tokens_out": m.tokens_out,
                    "created_at": m.created_at,
                }
                for m in messages
            ],
        }

    def to_markdown(self, conversation: Conversation) -> str:
        lines = [f"# {conversation.title}", ""]
        for message in conversation.messages:
            lines.append(f"**{message.role.capitalize()}**  \n{message.content}\n")
        return "\n".join(lines)


class MessageRepository(BaseRepository[AIMessage]):
    model = AIMessage
    default_order = ("sequence",)

    def append(
        self,
        conversation: Conversation,
        role: str,
        content: str,
        *,
        sequence: int | None = None,
        provider: str = "",
        model: str = "",
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost_usd: float = 0.0,
        latency_ms: float = 0.0,
        finish_reason: str = "",
        context: dict[str, Any] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> AIMessage:
        if sequence is None:
            last = self.session.execute(
                select(func.max(AIMessage.sequence)).where(
                    AIMessage.conversation_id == conversation.id
                )
            ).scalar()
            sequence = int(last or 0) + 1
        message = AIMessage(
            conversation_id=conversation.id,
            sequence=sequence,
            role=role,
            content=content,
            provider=provider,
            model=model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
            context_snapshot=context or {},
            meta=meta or {},
        )
        self.session.add(message)
        conversation.updated_at = time.time()
        conversation.message_count = (conversation.message_count or 0) + 1
        conversation.total_tokens = (conversation.total_tokens or 0) + tokens_in + tokens_out
        self.session.flush()
        return message

    def context_window(
        self, conversation: Conversation, limit: int, *, reserve: int = 2048
    ) -> list[AIMessage]:
        """Most recent messages that fit in *limit* tokens.

        Token count is approximated at 4 characters per token.  ``reserve`` is
        held back for the reply, and at least one message is always returned so
        the request never loses its most recent turn.
        """
        budget = max(limit - reserve, 0)
        selected: list[AIMessage] = []
        used = 0
        for message in reversed(conversation.messages):
            cost = max(len(message.content or "") // 4, 1)
            if selected and used + cost > budget:
                break
            selected.append(message)
            used += cost
        return list(reversed(selected))

    def delete_last_exchange(self, conversation: Conversation) -> int:
        """Drop the trailing exchange so the same prompt can be regenerated.

        An assistant reply is removed together with the user turn that produced
        it.  If the last turn is a user message with no reply yet, only that
        message is removed.  System turns are never touched.
        """
        messages = self.session.execute(
            select(AIMessage)
            .where(AIMessage.conversation_id == conversation.id)
            .order_by(AIMessage.sequence.desc())
        ).scalars().all()
        removed = 0
        for message in messages:
            if message.role in ("assistant", "tool"):
                self.session.delete(message)
                removed += 1
                continue
            if message.role == "user":
                self.session.delete(message)
                removed += 1
                break
            break  # stop at a system turn
        if removed:
            conversation.message_count = max((conversation.message_count or 0) - removed, 0)
            self.session.flush()
        return removed

    def ledger_rows(
        self, *, since: float | None = None, project_id: int | None = None
    ) -> list[tuple[AIMessage, str, int | None, str]]:
        """Every AI reply, newest first, with its conversation's kind and project.

        One row per request: the reply carries the request's model, tokens in
        and out, latency and outcome.  Returns ``(message, kind, project_id,
        project_name)``.
        """
        query = (
            select(AIMessage, Conversation.kind, Conversation.project_id, Project.name)
            .join(Conversation, AIMessage.conversation_id == Conversation.id)
            .outerjoin(Project, Conversation.project_id == Project.id)
            .where(AIMessage.role == "assistant")
            .order_by(AIMessage.created_at.desc(), AIMessage.id.desc())
        )
        if since is not None:
            query = query.where(AIMessage.created_at >= since)
        if project_id is not None:
            query = query.where(Conversation.project_id == project_id)
        return [
            (message, str(kind or ""), project, str(name or ""))
            for message, kind, project, name in self.session.execute(query).all()
        ]

    def total_tokens(self) -> dict[str, int]:
        rows = self.session.execute(
            select(AIMessage.role, func.coalesce(func.sum(AIMessage.tokens_in + AIMessage.tokens_out), 0))
            .group_by(AIMessage.role)
        ).all()
        return {role: int(count) for role, count in rows}


class PromptRepository(BaseRepository[AIPromptTemplate]):
    model = AIPromptTemplate
    default_order = ("category", "title")

    def seed_builtins(self) -> int:
        """Insert the shipped prompt library (idempotent)."""
        created = 0
        for spec in BUILTIN_PROMPTS:
            if self.find_one(key=spec["key"]) is None:
                self.add(
                    AIPromptTemplate(
                        key=spec["key"],
                        title=spec["title"],
                        category=spec["category"],
                        template=spec["template"],
                        variables=spec.get("variables", []),
                        system_role=spec.get("system_role", ""),
                        requires_context="{" in spec["template"] and "}" in spec["template"],
                        builtin=True,
                    )
                )
                created += 1
        return created

    def get_by_key(self, key: str) -> AIPromptTemplate | None:
        return self.find_one(key=key)

    def categories(self) -> list[str]:
        return sorted({t.category for t in self.find_all()})

    def search(self, query: str) -> list[AIPromptTemplate]:
        if not query.strip():
            return self.find_all()
        escaped = query.replace("%", "")
        return list(
            self.session.execute(
                select(AIPromptTemplate).where(
                    or_(
                        AIPromptTemplate.title.ilike(f"%{escaped}%"),
                        AIPromptTemplate.key.ilike(f"%{escaped}%"),
                        AIPromptTemplate.template.ilike(f"%{escaped}%"),
                    )
                )
            ).scalars()
        )