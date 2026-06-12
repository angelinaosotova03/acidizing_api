import numpy as np
import pandas as pd

from config import MONTHS_AFTER, MONTHS_BEFORE, MONTHS_BEFORE_LIQUID

_EPS = 1e-9
_EK_INNER_DIAMETER = 0.150   # внутренний диаметр ЭК 168мм, м
_KS_PENETRATION_RADIUS = 0.30  # радиус проникновения кислотного состава, м
_KS_POROSITY = 0.27            # пористость пласта, доли ед.

# калибровка требуемых объёмов на исходную продуктивность скважины:
# медианный Кпр_до по обучающей выборке (фиксированная константа, чтобы
# поправка была воспроизводима для одной строки на инференсе)
_KPR_REF = 0.0947
# поправочный коэффициент ограничен [0.6, 1.5], чтобы требуемый объём
# оставался близким к исходной геометрической оценке (НКТ+ЭК+ГРП / цилиндр
# проникновения КС), но рос для скважин с повышенным Кпр_до — по EDA именно
# у таких скважин эффект ОПЗ чаще оказывается нулевым/отрицательным, и
# дефицит факт/требуемый объём там должен быть заметнее
_KPR_CORRECTION_MIN = 0.25
_KPR_CORRECTION_MAX = 2.5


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

        # эффект ОПЗ: разница дебита месяц 13 (первый после) - месяц 12 (последний до)
        if "month_1_after" in df.columns:
            df["effect"] = df["month_1_after"] - df[month_cols[-1]]

    # параметры кривой Арпса по дебиту жидкости (месяцы 1-12 до ОПЗ)
    month_cols_liquid = [c for c in MONTHS_BEFORE_LIQUID if c in df.columns]
    if month_cols_liquid:
        month_data_liquid = df[month_cols_liquid]
        df["debit_mean_before_liquid"] = month_data_liquid.mean(axis=1)
        df["debit_last_before_liquid"] = month_data_liquid.apply(
            lambda r: r.dropna().iloc[-1] if r.notna().any() else np.nan, axis=1
        )
        arps_liquid = month_data_liquid.apply(_fit_arps_row, axis=1, result_type="expand")
        arps_liquid.columns = ["arps_q0_liquid", "arps_Di_liquid"]
        df[["arps_q0_liquid", "arps_Di_liquid"]] = arps_liquid

    # объём ЭК: от нижней точки НКТ до нижней точки перфорации.
    # На входе либо to_lower_perf (м, обучающие данные), либо vol_ek (м³,
    # вход API) — восстанавливаем to_lower_perf тем же диаметром ЭК, чтобы
    # остальной пайплайн (vol_required_flush, coverage, FEATURE_COLS) не менялся
    if "to_lower_perf" not in df.columns and "vol_ek" in df.columns:
        df["to_lower_perf"] = df["vol_ek"] / (np.pi * _EK_INNER_DIAMETER ** 2 / 4)

    if "to_lower_perf" in df.columns:
        df["vol_ek"] = df["to_lower_perf"] * np.pi * _EK_INNER_DIAMETER ** 2 / 4

    # объём трещины ГРП по массе пропанта
    if {"grp_mass", "grp_done"}.issubset(df.columns):
        df["vol_grp_tracer"] = np.where(
            df["grp_done"] == 1,
            1000.0 * 0.37 * df["grp_mass"].fillna(0) / 1550.0,
            0.0,
        )

    # поправочный коэффициент на исходную продуктивность скважины
    if "kpr_before" in df.columns:
        df["_kpr_correction"] = (df["kpr_before"] / _KPR_REF).clip(
            _KPR_CORRECTION_MIN, _KPR_CORRECTION_MAX
        )

    # минимально необходимый объём продавки (НКТ+ЭК+ГРП), скорректированный
    # коэффициентом выше
    if {"nkt_vol", "vol_ek", "vol_grp_tracer", "_kpr_correction"}.issubset(df.columns):
        df["vol_required_flush"] = (
            (df["nkt_vol"] + df["vol_ek"] + df["vol_grp_tracer"]) * df["_kpr_correction"]
        )

    # flush_vol из данных; если нет — 0
    if "flush_vol" not in df.columns:
        df["flush_vol"] = 0.0

    # коэффициент: факт/требуемый объём продавки
    if {"flush_vol", "vol_required_flush"}.issubset(df.columns):
        df["flush_ratio"] = df["flush_vol"] / (df["vol_required_flush"] + _EPS)

    # требуемый объём кислотного состава: цилиндр по перфорированной толщине
    # и радиусу проникновения 30см, с учётом пористости пласта 27%, также
    # скорректированный коэффициентом выше
    if {"perf_sum", "_kpr_correction"}.issubset(df.columns):
        df["vol_required_ks"] = (
            np.pi * _KS_PENETRATION_RADIUS ** 2 * df["perf_sum"] * _KS_POROSITY
            * df["_kpr_correction"]
        )

    # коэффициент: факт/требуемый объём кислотного состава
    if {"ks_vol", "vol_required_ks"}.issubset(df.columns):
        df["ks_ratio"] = df["ks_vol"] / (df["vol_required_ks"] + _EPS)

    # служебный столбец-поправка больше не нужен в признаках модели
    if "_kpr_correction" in df.columns:
        df.drop(columns=["_kpr_correction"], inplace=True)

    # депрессия до ОПЗ: пластовое давление - забойное давление до обработки
    if {"reservoir_pressure", "pzab_before"}.issubset(df.columns):
        df["delta_p_before"] = df["reservoir_pressure"] - df["pzab_before"]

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
