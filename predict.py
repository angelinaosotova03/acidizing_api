import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config import BASE_INPUT_COLS, FEATURE_COLS, MODELS_DIR, MONTHS_BEFORE
from features import _fit_arps_row, add_engineered_features

log = logging.getLogger(__name__)

_DAYS_PER_MONTH = 30.5


class OPZPredictor:
    def __init__(self, pipe, use_log: bool, target: str, month_cols: list | None = None,
                 transform: str | None = None, base_col: str | None = None,
                 feature_cols: list | None = None):
        self._pipe         = pipe
        self._use_log      = use_log
        self._transform    = transform
        self._base_col     = base_col
        self._feature_cols = feature_cols
        self.target     = target
        self.month_cols = month_cols or []

    @classmethod
    def load(cls, target: str) -> "OPZPredictor":
        path = Path(MODELS_DIR) / f"model_{target}_latest.pkl"
        if not path.exists():
            raise FileNotFoundError(f"модель не найдена: {path}")
        meta = joblib.load(path)
        log.info("загружена модель %s", path)
        return cls(
            meta["pipe"],
            meta.get("use_log", False),
            target,
            meta.get("month_cols"),
            meta.get("transform"),
            meta.get("base_col"),
            meta.get("feature_cols"),
        )

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        self._validate(df)
        df = add_engineered_features(df)
        feature_cols = self._feature_cols or FEATURE_COLS
        cols = [f for f in feature_cols if f in df.columns]
        raw = self._pipe.predict(df[cols])

        if self._transform == "log_ratio":
            base = df[self._base_col].to_numpy(dtype=float)
            return base * np.exp(raw)

        return np.expm1(raw) if self._use_log else raw

    def predict_one(self, **kwargs) -> float | list[float]:
        result = self.predict(pd.DataFrame([kwargs]))
        if result.ndim == 2:
            return result[0].tolist()
        return float(result[0])

    def _validate(self, df: pd.DataFrame):
        missing = set(BASE_INPUT_COLS) - set(df.columns)
        if missing:
            raise ValueError(f"не хватает полей: {sorted(missing)}")
        nulls = df[BASE_INPUT_COLS].isnull().sum()
        nulls = nulls[nulls > 0]
        if not nulls.empty:
            log.warning("пропуски в признаках: %s", nulls.to_dict())


def is_flush_insufficient(data: dict) -> bool:
    """Объёма продавки недостаточно, чтобы вытеснить кислотный состав к пласту
    (`flush_ratio = flush_vol / vol_required_flush < 1`) — кислота остаётся в
    стволе/НКТ, химического воздействия на пласт не происходит, поэтому эффект
    ОПЗ принимается равным нулю независимо от прогноза моделей."""
    df = add_engineered_features(pd.DataFrame([data]))
    return bool(df["flush_ratio"].iloc[0] < 1.0)


def compute_arps_baseline(months_before: list[float]) -> list[float]:
    """Арпс-экстраполяция месяцев 1–12 на период 13–24 (прогноз без ОПЗ)."""
    n   = len(months_before)
    row = pd.Series(months_before,
                    index=[f"month_{i+1}_before" for i in range(n)])
    q0, Di = _fit_arps_row(row)

    t_after = np.arange(n, n + 12, dtype=float)

    if np.isfinite(q0) and np.isfinite(Di):
        baseline = q0 * np.exp(-Di * t_after)
    else:
        baseline = np.full(12, float(months_before[-1]))

    baseline = np.minimum(baseline, float(months_before[-1]))
    baseline = np.maximum(baseline, 0.0)
    return [round(float(v), 4) for v in baseline]


def compute_effect_from_deltas(months_delta: list[float]) -> dict[str, float]:
    """Эффект и накопленная добыча из предсказанных дельт (прирост к Арпс-базису)."""
    delta = np.array(months_delta, dtype=float)
    effect     = float(delta[0])
    cumulative = float(np.sum(np.maximum(delta, 0.0)) * _DAYS_PER_MONTH)
    return {"effect": round(effect, 4), "cumulative": round(cumulative, 4)}


def compute_effect_duration(months_delta: list[float]) -> int:
    """Длительность эффекта ОПЗ — число месяцев подряд от начала с положительной
    дельтой к Арпс-базису (как только дельта <= 0, отсчёт останавливается)."""
    duration = 0
    for d in months_delta:
        if d <= 0:
            break
        duration += 1
    return duration


def anchor_liquid_curve(
    months_after_liquid: list[float],
    anchor: float,
    oil_curve: list[float],
) -> tuple[list[float], bool]:
    """Якорит кривую дебита жидкости (debit_after_curve_liquid) на anchor —
    дебит жидкости месяца 1, рассчитанный по формуле Кпр_после·ΔP_после
    (`predict_liquid_debit_after`) — пропорционально масштабируя все 12 месяцев
    так, чтобы months_after[0] == anchor. Это устраняет расхождение между
    /liquid (точка, формула) и /liquid_curve.months_after[0] (модель).

    Если anchor некорректен (NaN или <= 0) или после масштабирования
    нарушается ограничение "дебит жидкости > дебит нефти" хотя бы в одном
    из 12 месяцев — кривая возвращается без изменений (anchored=False).
    """
    curve = np.array(months_after_liquid, dtype=float)

    if not np.isfinite(anchor) or anchor <= 0 or curve[0] <= 0:
        return [round(float(v), 4) for v in curve], False

    ratio  = anchor / curve[0]
    scaled = curve * ratio

    oil = np.array(oil_curve, dtype=float)
    if np.any(scaled <= oil):
        return [round(float(v), 4) for v in curve], False

    return [round(float(v), 4) for v in scaled], True


def predict_liquid_debit_after(
    df: pd.DataFrame,
    kpr_model: "OPZPredictor | None" = None,
    pzab_model: "OPZPredictor | None" = None,
) -> np.ndarray:
    """Дебит жидкости после ОПЗ = Кпр_после_pred * ΔP_after_pred.

    По определению Кпр = Q_жидкости / ΔP, поэтому дебит жидкости не предсказывается
    отдельной моделью, а вычисляется из уже обученных моделей `kpr` (лог-отношение
    Кпр_после/Кпр_до) и `pzab_after` — это гарантирует физическую согласованность
    с тем, как Кпр определён в обучающих данных.
    """
    kpr_model  = kpr_model or OPZPredictor.load("kpr")
    pzab_model = pzab_model or OPZPredictor.load("pzab_after")
    kpr_after_pred  = kpr_model.predict(df)
    pzab_after_pred = pzab_model.predict(df)
    delta_p_after_pred = df["reservoir_pressure"].to_numpy(dtype=float) - pzab_after_pred
    return kpr_after_pred * delta_p_after_pred


