"""The token ledger: every AI request, what sent it and what it used.

Requests go through the real service and database with the offline echo
provider (and one that always fails), so the numbers checked here are the ones
the Usage tab shows.
"""

from __future__ import annotations

import time

import pytest

from ecc.core.config import AppConfig
from ecc.core.errors import ProviderError
from ecc.core.events import EventBus
from ecc.core.security import CredentialService
from ecc.core.services import ServiceContainer
from ecc.data.models import AIMessage
from ecc.data.repositories.projects import ProjectRepository
from ecc.modules.ai.providers import PROVIDER_FACTORIES, EchoProvider, ProviderRegistry
from ecc.modules.ai.service import AIService, is_priced, purpose_label


class _MemoryStore:
    name = "memory"

    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self.data.get(key)

    def set(self, key: str, value: str) -> None:
        self.data[key] = value

    def delete(self, key: str) -> bool:
        return self.data.pop(key, None) is not None

    def list_keys(self) -> list[str]:
        return sorted(self.data)


class _Broken(EchoProvider):
    """A provider whose every request fails, like a router that timed out."""

    name = "broken"

    def complete(self, request, *, cancel=None):
        raise ProviderError("Request timed out after 120s", provider=self.name)

    def stream(self, request, *, cancel=None):
        raise ProviderError("Request timed out after 120s", provider=self.name)


@pytest.fixture
def ai(database):
    bus = EventBus()
    container = ServiceContainer(bus)
    container.register(database, "database", replace=True)
    credentials = CredentialService(_MemoryStore())
    factories = dict(PROVIDER_FACTORIES)
    factories["echo"] = lambda creds, **kw: EchoProvider(creds, delay=0)
    factories["broken"] = lambda creds, **kw: _Broken(creds, delay=0)
    config = AppConfig()
    config.ai.default_provider = "echo"
    config.ai.default_model = ""
    return AIService(
        container, bus, config=config, credentials=credentials,
        registry=ProviderRegistry(credentials, factories=factories),
    )


def ask(ai: AIService, text: str = "What does this do?", **kwargs):
    conversation = ai.create_conversation(kind=kwargs.pop("kind", "chat"),
                                          project_id=kwargs.pop("project_id", None))
    return conversation, ai.send(conversation.id, text, stream=False, **kwargs)


# ---------------------------------------------------------------- totals
def test_input_and_output_are_counted_separately(ai: AIService):
    _, first = ask(ai)
    _, second = ask(ai, "and this?")
    usage = ai.token_usage()
    assert usage["requests"] == 2
    # Regression: input used to show 0, with everything filed as output.
    assert usage["tokens_in"] == first.tokens_in + second.tokens_in > 0
    assert usage["tokens_out"] == first.tokens_out + second.tokens_out > 0
    assert usage["tokens_total"] == usage["tokens_in"] + usage["tokens_out"]
    assert usage["avg_in"] == round(usage["tokens_in"] / 2)


def test_empty_ledger(ai: AIService):
    usage = ai.token_usage()
    assert usage["requests"] == usage["tokens_in"] == usage["tokens_out"] == 0
    assert usage["avg_in"] == 0
    assert usage["recent"] == []
    assert usage["priced"] is False


def test_feature_is_recorded(ai: AIService):
    ask(ai)
    ask(ai, kind="editor", purpose="editor")
    ask(ai, purpose="commit_message")
    features = ai.token_usage()["by_feature"]
    assert set(features) == {"Chat", "Editor assistant", "Commit message"}
    assert all(row["requests"] == 1 for row in features.values())
    assert [e["purpose"] for e in ai.ledger()] == ["commit_message", "editor", "chat"]


def test_failures_are_counted_but_not_averaged(ai: AIService):
    ask(ai)
    ai.ai_config.default_provider = "broken"
    _, failed = ask(ai)
    assert failed.finish_reason == "error"
    usage = ai.token_usage()
    assert usage["requests"] == 2
    assert usage["failed"] == 1
    assert ai.ledger()[0]["status"] == "error"
    ok_in = ai.ledger()[1]["tokens_in"]
    assert usage["avg_in"] == ok_in  # a failed request sent nothing back to count


def test_usage_by_folder(ai: AIService, database):
    with database.session() as session:
        project_id = ProjectRepository(session).create("blinky", "C:/work/blinky").id
    ask(ai, project_id=project_id)
    ask(ai, project_id=project_id)
    ask(ai)
    usage = ai.token_usage()
    assert usage["by_project"]["blinky"]["requests"] == 2
    assert usage["by_project"]["No folder"]["requests"] == 1
    assert len(ai.ledger(project_id=project_id)) == 2
    assert ai.token_usage(project_id=project_id)["requests"] == 2


def test_today_leaves_out_older_requests(ai: AIService, database):
    ask(ai)
    ask(ai)
    with database.session() as session:
        oldest = session.query(AIMessage).filter_by(role="assistant").order_by(AIMessage.id).first()
        oldest.created_at = time.time() - 3 * 86_400
    usage = ai.token_usage()
    assert usage["requests"] == 2
    assert usage["today"]["requests"] == 1


def test_older_replies_without_a_feature_use_the_conversation_kind(ai: AIService, database):
    ask(ai, kind="editor")
    with database.session() as session:
        reply = session.query(AIMessage).filter_by(role="assistant").one()
        reply.meta = {}
    assert ai.ledger()[0]["feature"] == "Editor assistant"


def test_recent_list_is_capped(ai: AIService):
    for _ in range(3):
        ask(ai)
    assert len(ai.ledger(limit=2)) == 2
    assert len(ai.ledger(limit=None)) == 3


# ---------------------------------------------------------------- pricing
def test_router_and_local_models_are_not_priced(ai: AIService):
    assert is_priced("gpt-4o")
    assert not is_priced("claude-all-mix")
    assert not is_priced("echo")
    ask(ai)
    usage = ai.token_usage()
    assert usage["priced"] is False
    assert usage["by_model"]["echo"]["cost_usd"] is None
    assert ai.ledger()[0]["cost_usd"] is None


def test_purpose_labels():
    assert purpose_label("editor") == "Editor assistant"
    assert purpose_label("commit_message") == "Commit message"
    assert purpose_label("") == "Other"


# -------------------------------------------------------------------- UI
def test_usage_panel_shows_the_ledger(qapp, ai: AIService):
    from ecc.modules.ai.view import UsagePanel

    ask(ai)
    ask(ai, kind="editor", purpose="editor")
    panel = UsagePanel()
    try:
        panel.update_usage(ai.token_usage())
        text = panel.totals.text()
        assert "2 requests" in text
        assert "not priced" in text
        recent = panel.tables["aiUsageRecent"]
        assert recent.rowCount() == 2
        assert recent.item(0, 1).text() == "Editor assistant"
        assert recent.item(0, 6).text() == "ok"
        assert panel.tables["aiUsageFeatures"].rowCount() == 2
        assert panel.table.item(0, 4).text() == "not priced"
        assert panel.tables["aiUsageFolders"].item(0, 0).text() == "No folder"
    finally:
        panel.deleteLater()
