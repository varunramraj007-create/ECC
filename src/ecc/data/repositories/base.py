"""Generic repository scaffolding.

:class:`BaseRepository` gives every entity the same CRUD surface plus a small
filter/sort/page builder driven by a declarative :class:`QuerySpec`.  Hand-written
methods are added in the subclasses for anything non-trivial.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from sqlalchemy import and_, delete, func, or_, select
from sqlalchemy.orm import DeclarativeBase, Session

Model = TypeVar("Model")

MAX_PAGE_SIZE = 1000


def _ilike(column: Any, value: str) -> Any:
    """Case-insensitive contains match, with escaped wildcards."""
    escaped = value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return column.ilike(f"%{escaped}%", escape="\\")


@dataclass
class Page(Generic[Model]):
    """One page of results plus pagination metadata."""

    items: list[Model]
    total: int
    offset: int
    limit: int

    @property
    def has_more(self) -> bool:
        return self.offset + len(self.items) < self.total

    @property
    def next_offset(self) -> int:
        return self.offset + self.limit

    @classmethod
    def single_page(cls, items: Sequence[Model]) -> Page[Model]:
        return cls(items=list(items), total=len(items), offset=0, limit=max(len(items), 1))


class BaseRepository(Generic[Model]):
    """CRUD + filtered paging for one model.

    Subclasses set :attr:`model`::

        class TaskRepository(BaseRepository[Task]):
            model = Task

    For one-off use, bind the model at construction time instead::

        repo = BaseRepository(ExecutionRun, session)
    """

    model: type[Model]
    default_order: tuple[str, ...] = ("id",)
    search_fields: tuple[str, ...] = ()
    filter_fields: tuple[str, ...] = ()

    def __new__(cls, *args: Any, **kwargs: Any) -> BaseRepository[Model]:
        # ``BaseRepository(Model, session)`` returns a lightweight subclass
        # bound to that model, so callers needing a repository for an entity
        # that has no dedicated class do not have to define one.
        if cls is BaseRepository and args and isinstance(args[0], type):
            model = args[0]
            bound = type(
                f"{model.__name__}Repository",
                (BaseRepository,),
                {
                    "model": model,
                    "search_fields": BaseRepository._infer_search_fields(model),
                },
            )
            return object.__new__(bound)
        return object.__new__(cls)

    @staticmethod
    def _infer_search_fields(model: type) -> tuple[str, ...]:
        text_like = {"name", "title", "slug", "code", "path", "message", "summary", "text", "port"}
        return tuple(
            c.name
            for c in model.__table__.columns
            if c.name in text_like and "id" not in c.name
        )

    def __init__(self, session: Session | None = None, *args: Any) -> None:
        # ``__new__`` consumed the model argument; shift the session across.
        if isinstance(session, type) and issubclass(session, DeclarativeBase):
            session = args[0] if args else None
        if session is None:
            raise TypeError("BaseRepository requires a Session")
        self.session = session

    # ------------------------------------------------------------------ read
    def get(self, pk: Any) -> Model | None:
        return self.session.get(self.model, pk)

    def require(self, pk: Any) -> Model:
        obj = self.get(pk)
        if obj is None:
            from ecc.core.errors import StorageError

            raise StorageError(
                f"{self.model.__name__} {pk} not found", model=self.model.__name__, pk=pk
            )
        return obj

    def find_one(self, **filters: Any) -> Model | None:
        stmt = select(self.model)
        for key, value in filters.items():
            column = getattr(self.model, key, None)
            if column is not None:
                stmt = stmt.where(column == value)
        return self.session.execute(stmt.limit(1)).scalar_one_or_none()

    def find_all(self, **filters: Any) -> list[Model]:
        stmt = select(self.model)
        for key, value in filters.items():
            column = getattr(self.model, key, None)
            if column is not None:
                stmt = stmt.where(column == value)
        return list(self.session.execute(stmt).scalars())

    def list(
        self,
        *,
        filters: dict[str, Any] | None = None,
        search: str = "",
        sort: str = "",
        desc: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> Page[Model]:
        filters = {k: v for k, v in (filters or {}).items() if v is not None}
        stmt = select(self.model)
        clauses = []
        for key, value in filters.items():
            column = getattr(self.model, key, None)
            if column is None:
                continue
            if isinstance(value, (list, tuple, set)):
                clauses.append(column.in_(list(value)))
            else:
                clauses.append(column == value)
        if search and self.search_fields:
            clauses.append(
                or_(*[_ilike(getattr(self.model, f), search) for f in self.search_fields])
            )
        if clauses:
            stmt = stmt.where(and_(*clauses))
        total = self.session.execute(
            select(func.count()).select_from(stmt.subquery())
        ).scalar_one()
        order_attr = getattr(self.model, sort, None) if sort else None
        if order_attr is None:
            order_attr = getattr(self.model, self.default_order[0])
        stmt = stmt.order_by(order_attr.desc() if desc else order_attr.asc())
        stmt = stmt.limit(min(max(int(limit), 1), MAX_PAGE_SIZE)).offset(max(int(offset), 0))
        items = list(self.session.execute(stmt).scalars())
        return Page(items=items, total=int(total), offset=offset, limit=limit)

    def count(self, **filters: Any) -> int:
        stmt = select(func.count()).select_from(self.model)
        for key, value in filters.items():
            column = getattr(self.model, key, None)
            if column is not None:
                stmt = stmt.where(column == value)
        return int(self.session.execute(stmt).scalar_one())

    def exists(self, **filters: Any) -> bool:
        return self.find_one(**filters) is not None

    # ----------------------------------------------------------------- write
    def add(self, instance: Model, *, flush: bool = True) -> Model:
        self.session.add(instance)
        if flush:
            self.session.flush()
        return instance

    def add_all(self, instances: Iterable[Model]) -> list[Model]:
        instances = list(instances)
        self.session.add_all(instances)
        self.session.flush()
        return instances

    def update(self, instance: Model, **values: Any) -> Model:
        for key, value in values.items():
            if hasattr(instance, key):
                setattr(instance, key, value)
        self.session.flush()
        return instance

    def upsert(self, defaults: dict[str, Any], match: dict[str, Any], **values: Any) -> Model:
        instance = self.find_one(**match)
        if instance is None:
            instance = self.model(**{**match, **defaults, **values})
            return self.add(instance)
        self.update(instance, **{**defaults, **values})
        return instance

    def delete(self, instance: Model) -> None:
        self.session.delete(instance)
        self.session.flush()

    def delete_where(self, **filters: Any) -> int:
        """Bulk delete.  A list/tuple/set value becomes an ``IN`` clause."""
        stmt = delete(self.model)
        for key, value in filters.items():
            column = getattr(self.model, key, None)
            if column is None:
                continue
            if isinstance(value, (list, tuple, set, frozenset)):
                if not value:
                    return 0
                stmt = stmt.where(column.in_(list(value)))
            else:
                stmt = stmt.where(column == value)
        result = self.session.execute(stmt)
        self.session.flush()
        return int(result.rowcount or 0)

    # ---------------------------------------------------------------- helpers
    def columns(self) -> list[str]:
        return [c.name for c in self.model.__table__.columns]

    def as_dicts(self, items: Iterable[Model]) -> list[dict[str, Any]]:
        return [
            {c: getattr(item, c) for c in self.columns()} for item in items
        ]