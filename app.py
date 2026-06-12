import logging
import os
import sys
from contextlib import asynccontextmanager

import pandas as pd
from dotenv import load_dotenv
from fastapi import APIRouter, Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

import db
from auth import get_current_user
from predict import (
    OPZPredictor,
    anchor_liquid_curve,
    compute_arps_baseline,
    compute_effect_duration,
    compute_effect_from_deltas,
    is_flush_insufficient,
    predict_liquid_debit_after,
)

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

_oil_model: OPZPredictor | None = None
_kpr_model: OPZPredictor | None = None
_pzab_model: OPZPredictor | None = None
_liquid_curve_model: OPZPredictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _oil_model, _kpr_model, _pzab_model, _liquid_curve_model

    load_dotenv()

    try:
        _oil_model = OPZPredictor.load("debit_after_curve")
        log.info("модель debit_after_curve загружена")
    except FileNotFoundError:
        log.error("модель debit_after_curve не найдена")

    try:
        _kpr_model = OPZPredictor.load("kpr")
        log.info("модель kpr загружена")
    except FileNotFoundError:
        log.error("модель kpr не найдена")

    try:
        _pzab_model = OPZPredictor.load("pzab_after")
        log.info("модель pzab_after загружена")
    except FileNotFoundError:
        log.error("модель pzab_after не найдена")

    try:
        _liquid_curve_model = OPZPredictor.load("debit_after_curve_liquid")
        log.info("модель debit_after_curve_liquid загружена")
    except FileNotFoundError:
        log.error("модель debit_after_curve_liquid не найдена")

    database_url = os.getenv("DATABASE_URL")
    if database_url:
        try:
            db.init(database_url)
        except Exception as e:
            log.error("ошибка подключения к БД: %s", e)
    else:
        log.warning("DATABASE_URL не задан — история прогнозов недоступна")

    yield

    _oil_model = None
    _kpr_model = None
    _pzab_model = None
    _liquid_curve_model = None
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
    well_id: str | None = Field(None, description="идентификатор скважины (для сохранения в БД)")
    # дебиты нефти (Арпс) по месяцам 1–12 до ОПЗ
    month_1_before : float = Field(..., ge=0, description="дебит нефти месяц 1 до ОПЗ, м³/сут")
    month_2_before : float = Field(..., ge=0, description="дебит нефти месяц 2 до ОПЗ, м³/сут")
    month_3_before : float = Field(..., ge=0, description="дебит нефти месяц 3 до ОПЗ, м³/сут")
    month_4_before : float = Field(..., ge=0, description="дебит нефти месяц 4 до ОПЗ, м³/сут")
    month_5_before : float = Field(..., ge=0, description="дебит нефти месяц 5 до ОПЗ, м³/сут")
    month_6_before : float = Field(..., ge=0, description="дебит нефти месяц 6 до ОПЗ, м³/сут")
    month_7_before : float = Field(..., ge=0, description="дебит нефти месяц 7 до ОПЗ, м³/сут")
    month_8_before : float = Field(..., ge=0, description="дебит нефти месяц 8 до ОПЗ, м³/сут")
    month_9_before : float = Field(..., ge=0, description="дебит нефти месяц 9 до ОПЗ, м³/сут")
    month_10_before: float = Field(..., ge=0, description="дебит нефти месяц 10 до ОПЗ, м³/сут")
    month_11_before: float = Field(..., ge=0, description="дебит нефти месяц 11 до ОПЗ, м³/сут")
    month_12_before: float = Field(..., ge=0, description="дебит нефти месяц 12 до ОПЗ, м³/сут")
    # параметры обработки
    ks_vol        : float = Field(...,  gt=0, description="объём КС, м³")
    flush_vol     : float = Field(0.0,  ge=0, description="объём продавки, м³")
    perf_sum      : float = Field(...,  gt=0, description="сумма перфорации, м")
    nkt_vol       : float = Field(...,  gt=0, description="объём НКТ, м³")
    vol_ek        : float = Field(...,  ge=0, description="объём эксплуатационной колонны, м³")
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


class ExtendedWellInput(WellInput):
    """WellInput + давления и Кпр_до — нужны моделям debit_after_curve/kpr/pzab_after."""
    reservoir_pressure: float = Field(..., gt=0, description="пластовое давление, атм")
    pzab_before       : float = Field(..., gt=0, description="забойное давление до ОПЗ, атм")
    kpr_before        : float = Field(..., gt=0, description="Кпр до ОПЗ, м³/сут/атм")


class LiquidCurveInput(ExtendedWellInput):
    """ExtendedWellInput + дебиты ЖИДКОСТИ месяцы 1-12 до ОПЗ — нужны для
    Арпс-базиса (effect/cumulative/effect_duration_months) модели
    debit_after_curve_liquid; сама модель использует те же признаки,
    что и debit_after_curve (без истории дебита)."""
    month_1_before_liquid : float = Field(..., ge=0, description="дебит жидкости месяц 1 до ОПЗ, м³/сут")
    month_2_before_liquid : float = Field(..., ge=0, description="дебит жидкости месяц 2 до ОПЗ, м³/сут")
    month_3_before_liquid : float = Field(..., ge=0, description="дебит жидкости месяц 3 до ОПЗ, м³/сут")
    month_4_before_liquid : float = Field(..., ge=0, description="дебит жидкости месяц 4 до ОПЗ, м³/сут")
    month_5_before_liquid : float = Field(..., ge=0, description="дебит жидкости месяц 5 до ОПЗ, м³/сут")
    month_6_before_liquid : float = Field(..., ge=0, description="дебит жидкости месяц 6 до ОПЗ, м³/сут")
    month_7_before_liquid : float = Field(..., ge=0, description="дебит жидкости месяц 7 до ОПЗ, м³/сут")
    month_8_before_liquid : float = Field(..., ge=0, description="дебит жидкости месяц 8 до ОПЗ, м³/сут")
    month_9_before_liquid : float = Field(..., ge=0, description="дебит жидкости месяц 9 до ОПЗ, м³/сут")
    month_10_before_liquid: float = Field(..., ge=0, description="дебит жидкости месяц 10 до ОПЗ, м³/сут")
    month_11_before_liquid: float = Field(..., ge=0, description="дебит жидкости месяц 11 до ОПЗ, м³/сут")
    month_12_before_liquid: float = Field(..., ge=0, description="дебит жидкости месяц 12 до ОПЗ, м³/сут")


class OilPredictResponse(BaseModel):
    months_after          : list[float] = Field(description="прогноз дебита нефти, месяцы 1–12 после ОПЗ, м³/сут")
    months_baseline       : list[float] = Field(description="Арпс-экстраполяция дебита нефти без ОПЗ, м³/сут")
    effect                : float       = Field(description="эффект в 1-й месяц (Δ к базису), м³/сут")
    cumulative            : float       = Field(description="накопленная доп. добыча нефти, м³")
    effect_duration_months: int         = Field(description="длительность эффекта — число месяцев подряд с положительной Δ к базису")


class LiquidCurvePredictResponse(BaseModel):
    months_after          : list[float] = Field(description="прогноз дебита жидкости, месяцы 1–12 после ОПЗ, м³/сут")
    months_baseline       : list[float] = Field(description="Арпс-экстраполяция дебита жидкости без ОПЗ, м³/сут")
    effect                : float       = Field(description="эффект в 1-й месяц (Δ к базису), м³/сут")
    cumulative            : float       = Field(description="накопленная доп. добыча жидкости, м³")
    effect_duration_months: int         = Field(description="длительность эффекта — число месяцев подряд с положительной Δ к базису")
    anchored               : bool       = Field(description="months_after[0] совпадает с /liquid (Кпр_после·ΔP_после); "
                                                              "false — формула Кпр·ΔP дала некорректное значение или "
                                                              "масштабирование нарушило бы дебит_жидкости > дебит_нефти, "
                                                              "и кривая отдана как есть, без якорения")


class KprPredictResponse(BaseModel):
    kpr_after: float = Field(description="Кпр после ОПЗ, м³/сут/атм")


class PzabPredictResponse(BaseModel):
    pzab_after: float = Field(description="забойное давление после ОПЗ, атм")


class LiquidDebitResponse(BaseModel):
    debit_liquid_after: float = Field(description="дебит жидкости после ОПЗ = Кпр_после · ΔP_после, м³/сут")


class PredictHistoryItem(BaseModel):
    well_id : str
    username: str

    month_1_before : float | None = None
    month_2_before : float | None = None
    month_3_before : float | None = None
    month_4_before : float | None = None
    month_5_before : float | None = None
    month_6_before : float | None = None
    month_7_before : float | None = None
    month_8_before : float | None = None
    month_9_before : float | None = None
    month_10_before: float | None = None
    month_11_before: float | None = None
    month_12_before: float | None = None

    ks_vol       : float | None = None
    flush_vol    : float | None = None
    perf_sum     : float | None = None
    nkt_vol      : float | None = None
    vol_ek       : float | None = None
    grp_done     : int | None = None
    grp_mass     : float | None = None
    is_horizontal: int | None = None

    reservoir_pressure: float | None = None
    pzab_before       : float | None = None
    kpr_before        : float | None = None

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

    kpr_after         : float | None = None
    pzab_after        : float | None = None
    debit_liquid_after: float | None = None

    oil_months_after          : list[float] | None = None
    oil_months_baseline       : list[float] | None = None
    oil_effect                : float | None = None
    oil_cumulative            : float | None = None
    oil_effect_duration_months: int | None = None

    liquid_months_after          : list[float] | None = None
    liquid_months_baseline       : list[float] | None = None
    liquid_effect                : float | None = None
    liquid_cumulative            : float | None = None
    liquid_effect_duration_months: int | None = None
    liquid_anchored               : bool | None = None

    created_at: str
    updated_at: str


def _try_save(well_id: str | None, username: str, data: dict, outputs: dict) -> None:
    if not well_id or not db.is_ready():
        return
    try:
        db.upsert_prediction(well_id, username, {**data, **outputs})
    except Exception as e:
        log.error("ошибка записи в БД (well_id=%s): %s", well_id, e)


@app.get("/health", tags=["service"])
def health():
    return {
        "status": "ok",
        "oil_model_loaded": _oil_model is not None,
        "kpr_model_loaded": _kpr_model is not None,
        "pzab_model_loaded": _pzab_model is not None,
        "liquid_curve_model_loaded": _liquid_curve_model is not None,
        "db_ready": db.is_ready(),
    }


@router.get("/history", response_model=list[PredictHistoryItem])
def get_history(limit: int = 20, current_user: str = Depends(get_current_user)):
    """Последние сохранённые прогнозы текущего пользователя из БД."""
    if not db.is_ready():
        raise HTTPException(503, "БД недоступна")
    rows = db.get_recent(current_user, limit)
    return [
        PredictHistoryItem(**{
            **{k: v for k, v in r.items() if k not in ("created_at", "updated_at")},
            "created_at": r["created_at"].isoformat() if hasattr(r["created_at"], "isoformat") else str(r["created_at"]),
            "updated_at": r["updated_at"].isoformat() if hasattr(r["updated_at"], "isoformat") else str(r["updated_at"]),
        })
        for r in rows
    ]


@router.post("/oil", response_model=OilPredictResponse)
def predict_oil(well: ExtendedWellInput, current_user: str = Depends(get_current_user)):
    """Прогноз дебита нефти по месяцам 1–12 после ОПЗ, эффект и длительность эффекта."""
    if _oil_model is None:
        raise HTTPException(503, "модель не загружена")

    try:
        data          = well.model_dump(exclude={"well_id"})
        months_before = [data[f"month_{i}_before"] for i in range(1, 13)]
        baseline      = compute_arps_baseline(months_before)

        if is_flush_insufficient(data):
            # объёма продавки не хватает, чтобы вытеснить КС к пласту —
            # эффект ОПЗ = 0 (прогноз = базис без обработки)
            months_after = baseline
            deltas       = [0.0] * 12
        else:
            months_after = _oil_model.predict_one(**data)
            deltas       = [round(a - b, 4) for a, b in zip(months_after, baseline)]

        derived  = compute_effect_from_deltas(deltas)
        duration = compute_effect_duration(deltas)
    except Exception as e:
        log.error("ошибка предсказания дебита нефти: %s", e)
        raise HTTPException(500, str(e))

    _try_save(well.well_id, current_user, data, {
        "oil_months_after": months_after, "oil_months_baseline": baseline,
        "oil_effect": derived["effect"], "oil_cumulative": derived["cumulative"],
        "oil_effect_duration_months": duration,
    })

    return OilPredictResponse(months_after=months_after, months_baseline=baseline,
                               effect=derived["effect"], cumulative=derived["cumulative"],
                               effect_duration_months=duration)


@router.post("/liquid_curve", response_model=LiquidCurvePredictResponse)
def predict_liquid_curve(well: LiquidCurveInput, current_user: str = Depends(get_current_user)):
    """Прогноз дебита жидкости по месяцам 1–12 после ОПЗ, эффект и длительность эффекта.

    months_after[0] якорится на /liquid (Кпр_после·ΔP_после) — кривая
    пропорционально масштабируется так, чтобы 1-й месяц совпадал с /liquid.
    Если это невозможно (см. anchored=false), кривая отдаётся без изменений.
    """
    if _liquid_curve_model is None or _kpr_model is None or _pzab_model is None or _oil_model is None:
        raise HTTPException(503, "модель не загружена")

    try:
        data          = well.model_dump(exclude={"well_id"})
        months_before = [data[f"month_{i}_before_liquid"] for i in range(1, 13)]
        baseline      = compute_arps_baseline(months_before)

        if is_flush_insufficient(data):
            # объёма продавки не хватает, чтобы вытеснить КС к пласту —
            # эффект ОПЗ = 0 (прогноз = базис без обработки), якорение не имеет смысла
            months_after = baseline
            deltas       = [0.0] * 12
            anchored     = False
        else:
            months_after = _liquid_curve_model.predict_one(**data)
            anchor    = float(predict_liquid_debit_after(pd.DataFrame([data]), _kpr_model, _pzab_model)[0])
            oil_curve = _oil_model.predict_one(**data)
            months_after, anchored = anchor_liquid_curve(months_after, anchor, oil_curve)
            deltas = [round(a - b, 4) for a, b in zip(months_after, baseline)]

        derived  = compute_effect_from_deltas(deltas)
        duration = compute_effect_duration(deltas)
    except Exception as e:
        log.error("ошибка предсказания дебита жидкости (curve): %s", e)
        raise HTTPException(500, str(e))

    _try_save(well.well_id, current_user, data, {
        "liquid_months_after": months_after, "liquid_months_baseline": baseline,
        "liquid_effect": derived["effect"], "liquid_cumulative": derived["cumulative"],
        "liquid_effect_duration_months": duration, "liquid_anchored": anchored,
    })

    return LiquidCurvePredictResponse(months_after=months_after, months_baseline=baseline,
                                       effect=derived["effect"], cumulative=derived["cumulative"],
                                       effect_duration_months=duration, anchored=anchored)


@router.post("/kpr", response_model=KprPredictResponse)
def predict_kpr(well: ExtendedWellInput, current_user: str = Depends(get_current_user)):
    """Прогноз коэффициента продуктивности (Кпр) после ОПЗ."""
    if _kpr_model is None:
        raise HTTPException(503, "модель не загружена")

    try:
        data = well.model_dump(exclude={"well_id"})
        if is_flush_insufficient(data):
            # объёма продавки не хватает, чтобы вытеснить КС к пласту — Кпр не меняется
            kpr_after = round(data["kpr_before"], 4)
        else:
            kpr_after = round(_kpr_model.predict_one(**data), 4)
    except Exception as e:
        log.error("ошибка предсказания Кпр: %s", e)
        raise HTTPException(500, str(e))

    _try_save(well.well_id, current_user, data, {"kpr_after": kpr_after})

    return KprPredictResponse(kpr_after=kpr_after)


@router.post("/pzab", response_model=PzabPredictResponse)
def predict_pzab(well: ExtendedWellInput, current_user: str = Depends(get_current_user)):
    """Прогноз забойного давления после ОПЗ."""
    if _pzab_model is None:
        raise HTTPException(503, "модель не загружена")

    try:
        data = well.model_dump(exclude={"well_id"})
        if is_flush_insufficient(data):
            # объёма продавки не хватает, чтобы вытеснить КС к пласту — Рзаб не меняется
            pzab_after = round(data["pzab_before"], 4)
        else:
            pzab_after = round(_pzab_model.predict_one(**data), 4)
    except Exception as e:
        log.error("ошибка предсказания Рзаб: %s", e)
        raise HTTPException(500, str(e))

    _try_save(well.well_id, current_user, data, {"pzab_after": pzab_after})

    return PzabPredictResponse(pzab_after=pzab_after)


@router.post("/liquid", response_model=LiquidDebitResponse)
def predict_liquid(well: ExtendedWellInput, current_user: str = Depends(get_current_user)):
    """Прогноз дебита жидкости после ОПЗ = Кпр_после_pred · ΔP_after_pred."""
    if _kpr_model is None or _pzab_model is None:
        raise HTTPException(503, "модель не загружена")

    try:
        data = well.model_dump(exclude={"well_id"})
        if is_flush_insufficient(data):
            # объёма продавки не хватает, чтобы вытеснить КС к пласту — Кпр и Рзаб
            # не меняются, поэтому дебит жидкости = Кпр_до · ΔP_до
            q = round(data["kpr_before"] * (data["reservoir_pressure"] - data["pzab_before"]), 4)
        else:
            q = round(float(predict_liquid_debit_after(pd.DataFrame([data]), _kpr_model, _pzab_model)[0]), 4)
    except Exception as e:
        log.error("ошибка предсказания дебита жидкости: %s", e)
        raise HTTPException(500, str(e))

    _try_save(well.well_id, current_user, data, {"debit_liquid_after": q})

    return LiquidDebitResponse(debit_liquid_after=q)


app.include_router(router)
