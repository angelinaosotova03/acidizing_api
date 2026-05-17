import logging
import os
import sys
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

import db
from auth import get_current_user
from typing import Optional
from predict import OPZPredictor, compute_arps_baseline, compute_effect_from_deltas

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s",
    stream=sys.stdout,
    force=True,
)
for _name in ("uvicorn", "uvicorn.access", "uvicorn.error"):
    _l = logging.getLogger(_name)
    _l.handlers.clear()
    _l.propagate = True

log = logging.getLogger("opz_api")

_model: OPZPredictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model

    load_dotenv()

    try:
        _model = OPZPredictor.load("months_delta")
        log.info("модель months_delta загружена")
    except FileNotFoundError:
        log.error("модель months_delta не найдена")

    db_url = os.getenv("DATABASE_URL", "")
    if db_url:
        try:
            db.init(db_url)
        except Exception as e:
            log.error("не удалось подключиться к БД: %s", e)
    else:
        log.warning("DATABASE_URL не задан — сохранение в БД отключено")

    yield

    _model = None
    db.close()


app = FastAPI(
    title="ОПЗ API",
    version="2.0.0",
    description="Прогноз эффекта матричного кислотного ОПЗ",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

router = APIRouter(prefix="/api/v1/predict", tags=["prediction"])


class WellInput(BaseModel):
    well_id       : str | None = Field(None, description="идентификатор скважины (для сохранения в БД)")
    # дебиты жидкости (Арпс) по месяцам 1–12 до ОПЗ
    month_1_before : float = Field(..., ge=0, description="дебит жидкости месяц 1 до ОПЗ, м³/сут")
    month_2_before : float = Field(..., ge=0, description="дебит жидкости месяц 2 до ОПЗ, м³/сут")
    month_3_before : float = Field(..., ge=0, description="дебит жидкости месяц 3 до ОПЗ, м³/сут")
    month_4_before : float = Field(..., ge=0, description="дебит жидкости месяц 4 до ОПЗ, м³/сут")
    month_5_before : float = Field(..., ge=0, description="дебит жидкости месяц 5 до ОПЗ, м³/сут")
    month_6_before : float = Field(..., ge=0, description="дебит жидкости месяц 6 до ОПЗ, м³/сут")
    month_7_before : float = Field(..., ge=0, description="дебит жидкости месяц 7 до ОПЗ, м³/сут")
    month_8_before : float = Field(..., ge=0, description="дебит жидкости месяц 8 до ОПЗ, м³/сут")
    month_9_before : float = Field(..., ge=0, description="дебит жидкости месяц 9 до ОПЗ, м³/сут")
    month_10_before: float = Field(..., ge=0, description="дебит жидкости месяц 10 до ОПЗ, м³/сут")
    month_11_before: float = Field(..., ge=0, description="дебит жидкости месяц 11 до ОПЗ, м³/сут")
    month_12_before: float = Field(..., ge=0, description="дебит жидкости месяц 12 до ОПЗ, м³/сут")
    # параметры обработки
    ks_vol        : float = Field(...,  gt=0, description="объём КС, м³")
    flush_vol     : float = Field(0.0,  ge=0, description="объём продавки, м³")
    perf_sum      : float = Field(...,  gt=0, description="сумма перфорации, м")
    nkt_vol       : float = Field(...,  gt=0, description="объём НКТ, м³")
    to_lower_perf : float = Field(...,  ge=0, description="до нижней перфорации, м")
    grp_done      : int   = Field(0,   ge=0, le=1, description="ГРП выполнено (0/1)")
    grp_mass      : float = Field(0.0, ge=0,  description="масса пропанта ГРП, т")
    is_horizontal : int   = Field(0,   ge=0, le=1, description="горизонтальная скважина (0/1)")

    @model_validator(mode="after")
    def check_grp_consistency(self):
        if self.grp_done == 1 and self.grp_mass == 0:
            raise ValueError("grp_mass должен быть > 0 если grp_done=1")
        if self.grp_done == 0 and self.grp_mass > 0:
            raise ValueError("grp_mass должен быть 0 если grp_done=0")
        return self


class PredictResponse(BaseModel):
    months_after: list[float] = Field(description="фактический дебит после ОПЗ по месяцам 1–12, м³/сут")
    effect      : float       = Field(description="эффект в первый месяц после ОПЗ, м³/сут")
    cumulative  : float       = Field(description="накопленный эффект (доп. добыча), м³")


class BaselineResponse(BaseModel):
    months_baseline: list[float] = Field(description="Арпс-экстраполяция без ОПЗ по месяцам 1–12, м³/сут")


class BatchInput(BaseModel):
    wells: list[WellInput] = Field(..., min_length=1, max_length=500)


class BatchResponse(BaseModel):
    results: list[PredictResponse]


def _run_predict(well: WellInput) -> tuple[dict, list[float], dict]:
    data          = well.model_dump(exclude={"well_id"})
    deltas        = _model.predict_one(**data)
    months_before = [data[f"month_{i}_before"] for i in range(1, 13)]
    baseline      = compute_arps_baseline(months_before)
    months_after  = [round(b + d, 4) for b, d in zip(baseline, deltas)]
    derived       = compute_effect_from_deltas(deltas)
    return data, months_after, derived


def _try_save(well_id: str | None, data: dict, months_after: list[float], derived: dict, username: str = 'unknown') -> None:
    if not well_id or not db.is_ready():
        return
    try:
        db.save_prediction(well_id, data, months_after, derived["effect"], derived["cumulative"], username)
    except Exception as e:
        log.error("ошибка записи в БД (well_id=%s): %s", well_id, e)


class PredictHistoryItem(BaseModel):
    well_id:       str
    effect:        float
    cumulative:    float
    perf_sum:      float
    ks_vol:        float
    months_before: list[float]
    months_after:  list[float]
    updated_at:    str


@router.get("/history", response_model=list[PredictHistoryItem])
def get_history(limit: int = 20, current_user: str = Depends(get_current_user)):
    """Последние прогнозы текущего пользователя из БД."""
    if not db.is_ready():
        raise HTTPException(503, "БД недоступна")
    rows = db.get_recent(current_user, limit)
    return [
        PredictHistoryItem(
            well_id=r["well_id"],
            effect=r["effect"],
            cumulative=r["cumulative"],
            perf_sum=r["perf_sum"],
            ks_vol=r["ks_vol"],
            months_before=[r[f"month_{i}_before"] for i in range(1, 13)],
            months_after=[r[f"month_{i}_after"] for i in range(1, 13)],
            updated_at=r["updated_at"].isoformat() if hasattr(r["updated_at"], "isoformat") else str(r["updated_at"]),
        )
        for r in rows
    ]


@app.get("/health", tags=["service"])
def health():
    return {"status": "ok", "model_loaded": _model is not None, "db_ready": db.is_ready()}


@router.post("", response_model=PredictResponse)
def predict(well: WellInput, current_user: str = Depends(get_current_user)):
    """Прогноз фактических дебитов после ОПЗ, эффекта и накопленной добычи."""
    if _model is None:
        raise HTTPException(503, "модель не загружена")

    try:
        data, months_after, derived = _run_predict(well)
    except Exception as e:
        log.error("ошибка предсказания: %s", e)
        raise HTTPException(500, str(e))

    _try_save(well.well_id, data, months_after, derived, current_user)

    log.info("predict effect=%.2f cumulative=%.1f", derived["effect"], derived["cumulative"])
    return PredictResponse(months_after=months_after, **derived)


@router.post("/baseline", response_model=BaselineResponse)
def predict_baseline(well: WellInput, _: str = Depends(get_current_user)):
    """Арпс-экстраполяция без ОПЗ."""
    data          = well.model_dump(exclude={"well_id"})
    months_before = [data[f"month_{i}_before"] for i in range(1, 13)]
    baseline      = compute_arps_baseline(months_before)
    return BaselineResponse(months_baseline=baseline)


@router.post("/batch", response_model=BatchResponse)
def predict_batch(batch: BatchInput, current_user: str = Depends(get_current_user)):
    """Прогноз для нескольких скважин за один запрос (до 500)."""
    if _model is None:
        raise HTTPException(503, "модель не загружена")

    results = []
    for well in batch.wells:
        try:
            data, months_after, derived = _run_predict(well)
            _try_save(well.well_id, data, months_after, derived, current_user)
            results.append(PredictResponse(months_after=months_after, **derived))
        except Exception as e:
            log.error("ошибка в батч-предсказании: %s", e)
            raise HTTPException(500, str(e))

    log.info("batch predict: %d скважин", len(results))
    return BatchResponse(results=results)


app.include_router(router)
