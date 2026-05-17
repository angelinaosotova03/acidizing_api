from sqlalchemy import Engine
from sqlmodel import create_engine

_engine: Engine | None = None


def setup(database_url: str) -> None:
    global _engine
    _engine = create_engine(
        database_url,
        pool_size=5,
        max_overflow=10,
        pool_pre_ping=True,
    )


def get() -> Engine:
    if _engine is None:
        raise RuntimeError("движок БД не инициализирован")
    return _engine


def dispose() -> None:
    global _engine
    if _engine:
        _engine.dispose()
        _engine = None


def ready() -> bool:
    return _engine is not None
