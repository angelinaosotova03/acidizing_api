import logging

import pandas as pd

from config import (
    COL_MAP,
    CRITICAL_COLS,
    FLUID_COL_MAP,
    MONTHS_AFTER,
    MONTHS_AFTER_LIQUID,
    MONTHS_BEFORE_LIQUID,
    OIL_COL_MAP,
)
from features import add_engineered_features

log = logging.getLogger(__name__)


def load_and_clean(filepath: str) -> pd.DataFrame:
    df = pd.read_excel(filepath, parse_dates=True)
    df = _rename_columns(df)
    df = _parse_dates(df)
    df = _add_grp_features(df)
    df = _add_horizontal_flag(df)
    df = _drop_missing_critical(df)
    df = _drop_missing_targets(df)
    df = _drop_negative_volumes(df)
    df = add_engineered_features(df)
    return df.reset_index(drop=True)


def load_and_clean_oil(filepath: str) -> pd.DataFrame:
    """Очистка consolidated_report_arps_smoothed_enriched.xlsx для переобучения
    модели прогноза дебита нефти (debit_after) — те же скважины, что и в
    training_dataset.xlsx, но с другими названиями части колонок (см. OIL_COL_MAP)
    и готовым флагом качества сопоставления `опз_статус`.
    """
    df = pd.read_excel(filepath, parse_dates=True)
    df = _rename_columns(df, {**COL_MAP, **OIL_COL_MAP})
    df = _parse_dates(df)
    df = _add_grp_features(df)
    df = _add_horizontal_flag(df)
    df = _drop_unmatched(df)
    df = _drop_missing_critical(df)
    df = _drop_missing_targets(df)
    df = _drop_negative_volumes(df)
    df = add_engineered_features(df)
    return df.reset_index(drop=True)


def _rename_columns(df: pd.DataFrame, col_map: dict | None = None) -> pd.DataFrame:
    col_map = col_map or COL_MAP
    col_stripped = {c.strip().lower(): c for c in df.columns}
    rename = {
        col_stripped[orig.strip().lower()]: alias
        for alias, orig in col_map.items()
        if orig.strip().lower() in col_stripped
    }
    df = df.rename(columns=rename)
    log.info("загружено %d строк", len(df))
    return df


def _drop_unmatched(df: pd.DataFrame) -> pd.DataFrame:
    """Убирает строки, для которых обогащённый отчёт не нашёл соответствия
    в исходных файлах ОПЗ (`опз_статус == 'НЕ НАЙДЕНО НИ В ОДНОМ ФАЙЛЕ'`)."""
    if "match_status" not in df.columns:
        return df
    before = len(df)
    df = df[df["match_status"] != "НЕ НАЙДЕНО НИ В ОДНОМ ФАЙЛЕ"]
    df = df.drop(columns=["match_status"])
    if len(df) < before:
        log.info("удалено %d строк без сопоставления (опз_статус)", before - len(df))
    return df


def _parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def _add_grp_features(df: pd.DataFrame) -> pd.DataFrame:
    # grp_done берётся из колонки "ГРП сделано" (уже переименована)
    if "grp_done" in df.columns:
        col = df["grp_done"]
        if pd.api.types.is_numeric_dtype(col):
            df["grp_done"] = col.fillna(0).astype(int).clip(0, 1)
        else:
            true_vals = {"1", "true", "yes", "да", "+", "✓"}
            df["grp_done"] = (
                col.astype(str).str.strip().str.lower().isin(true_vals).astype(int)
            )
    elif "grp_mass" in df.columns:
        df["grp_done"] = (pd.to_numeric(df["grp_mass"], errors="coerce").fillna(0) > 0).astype(int)
    else:
        log.warning("колонка 'grp_done' не найдена, ставим 0")
        df["grp_done"] = 0

    log.info("скважин с ГРП: %d / %d", df["grp_done"].sum(), len(df))
    return df


def _add_horizontal_flag(df: pd.DataFrame) -> pd.DataFrame:
    if "is_horizontal" not in df.columns:
        log.warning("колонка 'is_horizontal' не найдена, ставим 0")
        df["is_horizontal"] = 0
        return df

    col = df["is_horizontal"]
    if pd.api.types.is_numeric_dtype(col):
        df["is_horizontal"] = col.fillna(0).astype(int).clip(0, 1)
    else:
        true_vals = {"1", "true", "yes", "да", "г", "горизонтальная", "горизонт"}
        df["is_horizontal"] = (
            col.astype(str).str.strip().str.lower().isin(true_vals).astype(int)
        )
    return df


def _drop_missing_critical(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in CRITICAL_COLS if c in df.columns]
    before = len(df)
    df = df.dropna(subset=cols)
    if len(df) < before:
        log.info("удалено %d строк с пропусками в критичных полях", before - len(df))
    return df


def _drop_missing_targets(df: pd.DataFrame) -> pd.DataFrame:
    scalar_targets = [t for t in ("effect", "cumulative") if t in df.columns]
    month_targets  = [c for c in MONTHS_AFTER if c in df.columns]
    all_targets    = scalar_targets + month_targets
    if not all_targets:
        return df
    before = len(df)
    df = df.dropna(subset=all_targets, how="all")
    if len(df) < before:
        log.info("удалено %d строк без целевых переменных", before - len(df))
    return df


def _drop_negative_volumes(df: pd.DataFrame) -> pd.DataFrame:
    for col in ("ks_vol", "perf_sum", "nkt_vol"):
        if col not in df.columns:
            continue
        before = len(df)
        df = df[df[col].isna() | (df[col] >= 0)]
        if len(df) < before:
            log.info("удалено %d строк с отрицательным %s", before - len(df), col)
    return df


def load_and_clean_liquid(df: pd.DataFrame, fluid_filepath: str) -> pd.DataFrame:
    """Подмешивает к уже очищенному df (load_and_clean) дебиты ЖИДКОСТИ месяцев
    1-12 до/после ОПЗ из consolidated_report_fullFluid_arps_smoothed_enriched.xlsx —
    это те же строки (Файл+Дата), что и в основном датасете, но "Месяц N (Арпс)" в
    этом файле — дебит жидкости, а не нефти (используется для debit_after_curve_liquid).
    """
    fluid = pd.read_excel(fluid_filepath, parse_dates=True)
    fluid = _rename_columns(fluid, FLUID_COL_MAP)
    fluid = _parse_dates(fluid)

    cols  = ["Файл", "date"] + MONTHS_BEFORE_LIQUID + MONTHS_AFTER_LIQUID
    fluid = fluid[[c for c in cols if c in fluid.columns]]
    fluid = fluid.drop_duplicates(subset=["Файл", "date"])

    merged = df.merge(fluid, on=["Файл", "date"], how="inner")
    log.info("дебит жидкости подмёшан: %d -> %d строк", len(df), len(merged))
    return merged
