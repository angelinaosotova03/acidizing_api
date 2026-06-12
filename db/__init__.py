import logging

import tables  # noqa: импортирует все классы, регистрируя их в SQLModel.metadata
from db import engine as _engine
from db.predictions import upsert_prediction, get_recent  # noqa: F401
from sqlmodel import SQLModel

log = logging.getLogger(__name__)

__all__ = ["init", "close", "is_ready", "upsert_prediction", "get_recent"]


def init(database_url: str) -> None:
    _engine.setup(database_url)
    SQLModel.metadata.create_all(_engine.get())
    log.info("БД инициализирована")


def close() -> None:
    _engine.dispose()


def is_ready() -> bool:
    return _engine.ready()
