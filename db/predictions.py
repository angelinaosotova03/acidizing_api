import logging
from datetime import datetime, timezone

from sqlalchemy import select, desc
from sqlalchemy.dialects.postgresql import insert as pg_insert

from db import engine
from tables.well_prediction import WellPrediction

log = logging.getLogger(__name__)


def save_prediction(
    well_id: str,
    inputs: dict,
    months_after: list[float],
    effect: float,
    cumulative: float,
    username: str = 'unknown',
) -> None:
    now = datetime.now(timezone.utc)
    data = {
        "well_id"      : well_id,
        "username"     : username,
        **{f"month_{i}_before": inputs[f"month_{i}_before"] for i in range(1, 13)},
        "ks_vol"       : inputs["ks_vol"],
        "flush_vol"    : inputs["flush_vol"],
        "perf_sum"     : inputs["perf_sum"],
        "nkt_vol"      : inputs["nkt_vol"],
        "to_lower_perf": inputs["to_lower_perf"],
        "grp_done"     : inputs["grp_done"],
        "grp_mass"     : inputs["grp_mass"],
        "is_horizontal": inputs["is_horizontal"],
        **{f"month_{i}_after": months_after[i - 1] for i in range(1, 13)},
        "effect"       : effect,
        "cumulative"   : cumulative,
        "created_at"   : now,
        "updated_at"   : now,
    }

    stmt = pg_insert(WellPrediction).values(**data)
    stmt = stmt.on_conflict_do_update(
        index_elements=["well_id"],
        set_={k: stmt.excluded[k] for k in data if k not in ("well_id", "created_at")},
    )

    with engine.get().connect() as conn:
        conn.execute(stmt)
        conn.commit()

    log.info("сохранена скважина %s", well_id)


def get_recent(username: str, limit: int = 20) -> list[WellPrediction]:
    with engine.get().connect() as conn:
        stmt = (select(WellPrediction)
                .where(WellPrediction.username == username)
                .order_by(desc(WellPrediction.updated_at))
                .limit(limit))
        return list(conn.execute(stmt).mappings())
