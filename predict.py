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
    def __init__(self, pipe, use_log: bool, target: str, month_cols: list | None = None):
        self._pipe      = pipe
        self._use_log   = use_log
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
        )

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        self._validate(df)
        df = add_engineered_features(df)
        cols = [f for f in FEATURE_COLS if f in df.columns]
        raw = self._pipe.predict(df[cols])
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


