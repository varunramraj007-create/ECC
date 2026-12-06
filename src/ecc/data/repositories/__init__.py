"""Repositories: the only place that writes SQLAlchemy queries.

Services never touch the ORM directly.  That keeps query logic testable,
lets the Database module inspect every query, and makes it possible to swap the
storage engine later.
"""

from __future__ import annotations

from ecc.data.repositories.activity import ActivityRepository, StatsRepository
from ecc.data.repositories.ai import (
    BUILTIN_PROMPTS,
    ConversationRepository,
    MessageRepository,
    PromptRepository,
)
from ecc.data.repositories.base import BaseRepository, Page
from ecc.data.repositories.devices import DeviceRepository
from ecc.data.repositories.git import GitRepositoryStore
from ecc.data.repositories.learning import (
    DSAStore,
    LearningRepository,
    NoteRepository,
    TaskRepository,
)
from ecc.data.repositories.projects import (
    FileRepository,
    ProjectRepository,
    SymbolRepository,
    detect_language,
)

__all__ = [
    "ActivityRepository",
    "BUILTIN_PROMPTS",
    "BaseRepository",
    "ConversationRepository",
    "DSAStore",
    "DeviceRepository",
    "FileRepository",
    "GitRepositoryStore",
    "LearningRepository",
    "MessageRepository",
    "NoteRepository",
    "Page",
    "ProjectRepository",
    "PromptRepository",
    "StatsRepository",
    "SymbolRepository",
    "TaskRepository",
    "detect_language",
]