import logging

import pandas as pd

from config import COL_MAP, CRITICAL_COLS, MONTHS_AFTER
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


def _rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    col_stripped = {c.strip().lower(): c for c in df.columns}
    rename = {
        col_stripped[orig.strip().lower()]: alias
        for alias, orig in COL_MAP.items()
        if orig.strip().lower() in col_stripped
    }
    df = df.rename(columns=rename)
    log.info("загружено %d строк", len(df))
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
