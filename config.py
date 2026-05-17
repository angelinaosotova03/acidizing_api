MONTHS_BEFORE = [f"month_{i}_before" for i in range(1, 13)]
MONTHS_AFTER  = [f"month_{i}_after"  for i in range(1, 13)]
DELTA_COLS    = [f"delta_month_{i}"  for i in range(1, 13)]

COL_MAP = {
    "date"         : "Дата",
    "grp_mass"     : "Масса ГРП по шахматке",
    "effect"       : "Рассчет: Эффект",
    "cumulative"   : "Рассчет: Накопленный эффект/Доп добыча",
    "nkt_vol"      : "Объем НКТ - рассчет",
    "ks_vol"       : "Отчет: Объем КС",
    "perf_sum"     : "Сумма перфорации, м",
    "to_lower_perf": "До нижней перфорации",
    "grp_done"     : "ГРП сделано",
    "is_horizontal": "Горизонтальная",
    "flush_vol"    : "Объем продавки (расчет), м3",
    **{f"month_{i}_before": f"Месяц {i} (Арпс)"       for i in range(1, 13)},
    **{f"month_{i}_after" : f"Месяц {i + 12} (Арпс)"  for i in range(1, 13)},
}

# Минимальный набор колонок, который должен присутствовать в запросе к API
BASE_INPUT_COLS = [
    "ks_vol",
    "flush_vol",
    "perf_sum",
    "nkt_vol",
    "to_lower_perf",
    "grp_done",
    "is_horizontal",
    *MONTHS_BEFORE,
]

FEATURE_COLS = [
    # параметры обработки
    "ks_vol",
    "perf_sum",
    "nkt_vol",
    "to_lower_perf",
    "grp_done",
    "grp_mass",
    "is_horizontal",
    # агрегаты и параметры кривой Арпса (месяцы 1–12 до ОПЗ)
    "debit_mean_before",
    "debit_last_before",
    "debit_trend_before",
    "debit_cv_before",
    "debit_deficit",
    "arps_q0",
    "arps_Di",
    # конструктивные признаки
    "ks_per_meter",
    "ks_nkt_ratio",
    "horiz_ks_intensity",
    # объём продавки
    "vol_ek",
    "vol_grp_tracer",
    "vol_required_flush",
]

CRITICAL_COLS = ["ks_vol", "perf_sum", "grp_done", "is_horizontal"]

TARGETS = {
    "months_delta": "Прирост дебита после ОПЗ (месяцы 1–12, дельта к Арпс-базису)",
}

RANDOM_FOREST_PARAMS = {
    "n_estimators": 500,
    "max_depth"   : None,
    "random_state": 42,
}

MIN_ROWS_FOR_TRAINING = 15
CV_FOLDS_THRESHOLD    = 50

MODELS_DIR      = "models"
CLEAN_DATA_PATH = "dataset_clean.xlsx"
