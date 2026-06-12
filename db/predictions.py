import logging
from datetime import datetime, timezone

from sqlalchemy import desc, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from db import engine
from tables.well_prediction import WellPrediction

log = logging.getLogger(__name__)


def upsert_prediction(well_id: str, username: str, data: dict) -> None:
    """Сохраняет/обновляет строку `well_predictions` для `well_id`.

    `data` — только колонки, которые относятся к текущему вызову (входные
    параметры запроса + выходы конкретного эндпоинта). При конфликте по
    `well_id` обновляются ровно эти колонки — результаты, сохранённые ранее
    другими эндпоинтами для этой же скважины, не затираются.
    """
    now = datetime.now(timezone.utc)
    payload = {**data, "well_id": well_id, "username": username,
               "created_at": now, "updated_at": now}

    stmt = pg_insert(WellPrediction).values(**payload)
    update_cols = {k: stmt.excluded[k] for k in payload if k not in ("well_id", "created_at")}
    stmt = stmt.on_conflict_do_update(index_elements=["well_id"], set_=update_cols)

    with engine.get().connect() as conn:
        conn.execute(stmt)
        conn.commit()

    log.info("сохранён прогноз для скважины %s", well_id)


def get_recent(username: str, limit: int = 20) -> list[dict]:
    with engine.get().connect() as conn:
        stmt = (select(WellPrediction)
                .where(WellPrediction.username == username)
                .order_by(desc(WellPrediction.updated_at))
                .limit(limit))
        return list(conn.execute(stmt).mappings())
