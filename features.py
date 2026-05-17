import numpy as np
import pandas as pd

from config import MONTHS_AFTER, MONTHS_BEFORE

_EPS = 1e-9
_EK_INNER_DIAMETER = 0.150  # внутренний диаметр ЭК 168мм, м


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    month_cols = [c for c in MONTHS_BEFORE if c in df.columns]
    if month_cols:
        month_data = df[month_cols]
        df["debit_mean_before"] = month_data.mean(axis=1)
        df["debit_last_before"] = month_data.apply(
            lambda r: r.dropna().iloc[-1] if r.notna().any() else np.nan, axis=1
        )
        df["debit_trend_before"] = month_data.apply(_row_trend, axis=1)
        df["debit_cv_before"]    = (
            month_data.std(axis=1) / (month_data.mean(axis=1).abs() + _EPS)
        )
        df["debit_deficit"] = df["debit_mean_before"].mean() - df["debit_mean_before"]

        # параметры экспоненциальной кривой Арпса: q(t) = q0 * exp(-Di * t)
        arps = month_data.apply(_fit_arps_row, axis=1, result_type="expand")
        arps.columns = ["arps_q0", "arps_Di"]
        df[["arps_q0", "arps_Di"]] = arps

        # дельты к экспоненциальному Арпс-базису (таргет для обучения)
        after_cols = [c for c in MONTHS_AFTER if c in df.columns]
        if after_cols:
            last_before = df[month_cols[-1]]
            n = len(month_cols)
            for i, after_col in enumerate(after_cols):
                t        = float(n + i)
                baseline = _arps_baseline_vector(df["arps_q0"], df["arps_Di"], t, last_before)
                baseline = baseline.clip(upper=last_before).clip(lower=0.0)
                df[f"delta_month_{i + 1}"] = (df[after_col] - baseline).where(
                    df[after_col].notna()
                )

    # объём ЭК: от нижней точки НКТ до нижней точки перфорации
    if "to_lower_perf" in df.columns:
        df["vol_ek"] = df["to_lower_perf"] * np.pi * _EK_INNER_DIAMETER ** 2 / 4

    # объём трещины ГРП по массе пропанта
    if {"grp_mass", "grp_done"}.issubset(df.columns):
        df["vol_grp_tracer"] = np.where(
            df["grp_done"] == 1,
            1000.0 * 0.37 * df["grp_mass"].fillna(0) / 1550.0,
            0.0,
        )

    # минимально необходимый объём продавки
    if {"nkt_vol", "vol_ek", "vol_grp_tracer"}.issubset(df.columns):
        df["vol_required_flush"] = df["nkt_vol"] + df["vol_ek"] + df["vol_grp_tracer"]

    # flush_vol из данных; если нет — 0
    if "flush_vol" not in df.columns:
        df["flush_vol"] = 0.0

    # суммарный объём: кислота + продавка
    if "ks_vol" in df.columns:
        df["flush_total"] = df["ks_vol"] + df["flush_vol"].fillna(0.0)

    # коэффициент достаточности продавки
    if {"flush_total", "vol_required_flush"}.issubset(df.columns):
        df["flush_ratio"] = df["flush_total"] / (df["vol_required_flush"] + _EPS)

    if {"ks_vol", "perf_sum"}.issubset(df.columns):
        df["ks_per_meter"] = df["ks_vol"] / (df["perf_sum"] + _EPS)

    if {"ks_vol", "to_lower_perf"}.issubset(df.columns):
        df["coverage"] = df["ks_vol"] / (df["to_lower_perf"] + _EPS)

    if {"ks_vol", "nkt_vol"}.issubset(df.columns):
        df["ks_nkt_ratio"] = df["ks_vol"] / (df["nkt_vol"] + _EPS)

    if {"is_horizontal", "ks_per_meter"}.issubset(df.columns):
        df["horiz_ks_intensity"] = df["is_horizontal"] * df["ks_per_meter"]

    if "date" in df.columns:
        df["month"] = df["date"].dt.month

    return df


def _fit_arps_row(row: pd.Series) -> tuple[float, float]:
    """Подгонка экспоненциального Арпса: q(t) = q0 * exp(-Di * t).
    Использует линейную регрессию по ln(q) — устойчивее curve_fit.
    """
    vals = row.dropna()
    if len(vals) < 2:
        return np.nan, np.nan

    t   = np.arange(len(vals), dtype=float)
    q   = np.maximum(vals.values.astype(float), _EPS)
    log_q = np.log(q)

    coeffs = np.polyfit(t, log_q, 1)   # coeffs[0]=slope, coeffs[1]=intercept
    Di = float(max(-coeffs[0], 0.0))   # темп падения ≥ 0
    q0 = float(np.exp(coeffs[1]))
    return q0, Di


def _arps_baseline_vector(
    q0: pd.Series, Di: pd.Series, t: float, fallback: pd.Series,
) -> pd.Series:
    """Векторизованный экспоненциальный Арпс-базис для момента t."""
    result = fallback.copy().astype(float)
    mask = q0.notna() & Di.notna()
    result[mask] = q0[mask] * np.exp(-Di[mask] * t)
    return result


def _row_trend(row: pd.Series) -> float:
    vals = row.dropna()
    if len(vals) < 2:
        return 0.0
    x = np.arange(len(vals), dtype=float)
    return float(np.polyfit(x, vals.values.astype(float), 1)[0])
