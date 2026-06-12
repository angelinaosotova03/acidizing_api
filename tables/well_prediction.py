from datetime import datetime, timezone

from sqlalchemy import JSON, Column
from sqlmodel import Field, SQLModel


class WellPrediction(SQLModel, table=True):
    """Одна строка на скважину (`well_id`) — накапливает входные параметры и
    результаты всех эндпоинтов `/api/v1/predict/*`, которые были вызваны для
    этой скважины. Каждый эндпоинт обновляет только свои колонки (partial
    upsert по `well_id`), поэтому все output-колонки nullable."""

    __tablename__ = "well_predictions"

    well_id : str = Field(primary_key=True)
    username: str = Field(default="unknown", index=True)

    # входные параметры — объединение ExtendedWellInput и LiquidCurveInput
    month_1_before : float
    month_2_before : float
    month_3_before : float
    month_4_before : float
    month_5_before : float
    month_6_before : float
    month_7_before : float
    month_8_before : float
    month_9_before : float
    month_10_before: float
    month_11_before: float
    month_12_before: float

    ks_vol       : float
    flush_vol    : float
    perf_sum     : float
    nkt_vol      : float
    vol_ek       : float
    grp_done     : int
    grp_mass     : float
    is_horizontal: int

    reservoir_pressure: float
    pzab_before       : float
    kpr_before        : float

    # дебиты жидкости до ОПЗ — заполняются только эндпоинтом /liquid_curve
    month_1_before_liquid : float | None = None
    month_2_before_liquid : float | None = None
    month_3_before_liquid : float | None = None
    month_4_before_liquid : float | None = None
    month_5_before_liquid : float | None = None
    month_6_before_liquid : float | None = None
    month_7_before_liquid : float | None = None
    month_8_before_liquid : float | None = None
    month_9_before_liquid : float | None = None
    month_10_before_liquid: float | None = None
    month_11_before_liquid: float | None = None
    month_12_before_liquid: float | None = None

    # /kpr
    kpr_after: float | None = None

    # /pzab
    pzab_after: float | None = None

    # /liquid
    debit_liquid_after: float | None = None

    # /oil
    oil_months_after          : list[float] | None = Field(default=None, sa_column=Column(JSON))
    oil_months_baseline       : list[float] | None = Field(default=None, sa_column=Column(JSON))
    oil_effect                : float | None = None
    oil_cumulative            : float | None = None
    oil_effect_duration_months: int | None = None

    # /liquid_curve
    liquid_months_after          : list[float] | None = Field(default=None, sa_column=Column(JSON))
    liquid_months_baseline       : list[float] | None = Field(default=None, sa_column=Column(JSON))
    liquid_effect                : float | None = None
    liquid_cumulative            : float | None = None
    liquid_effect_duration_months: int | None = None
    liquid_anchored               : bool | None = None

    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
