MONTHS_BEFORE        = [f"month_{i}_before"        for i in range(1, 13)]
MONTHS_AFTER         = [f"month_{i}_after"         for i in range(1, 13)]
MONTHS_BEFORE_LIQUID = [f"month_{i}_before_liquid" for i in range(1, 13)]
MONTHS_AFTER_LIQUID  = [f"month_{i}_after_liquid"  for i in range(1, 13)]

COL_MAP = {
    "date"                : "Дата",
    "grp_mass"            : "Масса ГРП по шахматке",
    "effect"              : "Рассчет: Эффект",
    "cumulative"          : "Рассчет: Накопленный эффект/Доп добыча",
    "nkt_vol"             : "Объем НКТ - рассчет",
    "ks_vol"              : "Отчет: Объем КС",
    "perf_sum"            : "Сумма перфорации, м",
    "to_lower_perf"       : "До нижней перфорации",
    "grp_done"            : "ГРП сделано",
    "is_horizontal"       : "Горизонтальная",
    "flush_vol"           : "Объем продавки (расчет), м3",
    # пластовые и забойные давления, коэффициент продуктивности
    "reservoir_pressure"  : "Пластовое давление, атм",
    "pzab_before"         : "Рзаб до, атм",
    "kpr_before"          : "Кпр до, м3/сут/атм",
    "pzab_after"          : "Рзаб после, атм",
    "kpr_after"           : "Кпр после, м3/сут/атм",
    **{f"month_{i}_before": f"Месяц {i} (Арпс)"       for i in range(1, 13)},
    **{f"month_{i}_after" : f"Месяц {i + 12} (Арпс)"  for i in range(1, 13)},
    # дебиты по жидкости (месяцы 1-12 до ОПЗ) — из consolidated_report_fullFluid_*
    **{f"month_{i}_before_liquid": f"Месяц {i} (Арпс) - Жидкость" for i in range(1, 13)},
}

# Минимальный набор колонок, который должен присутствовать в запросе к API.
# vol_ek (объём ЭК, м³) — вход API; внутри add_engineered_features из него
# восстанавливается to_lower_perf (м), который используется моделью (FEATURE_COLS).
BASE_INPUT_COLS = [
    "ks_vol",
    "flush_vol",
    "perf_sum",
    "nkt_vol",
    "vol_ek",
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
    # агрегаты и параметры кривой Арпса по нефти (месяцы 1–12 до ОПЗ)
    "debit_mean_before",
    "debit_last_before",
    "debit_trend_before",
    "debit_cv_before",
    "debit_deficit",
    "arps_q0",
    "arps_Di",
    # агрегаты и параметры кривой Арпса по жидкости (месяцы 1–12 до ОПЗ)
    "debit_mean_before_liquid",
    "debit_last_before_liquid",
    "arps_q0_liquid",
    "arps_Di_liquid",
    # конструктивные признаки
    "ks_per_meter",
    "ks_nkt_ratio",
    "horiz_ks_intensity",
    # объём продавки
    "flush_vol",            # факт. объём продавочной жидкости
    "vol_required_flush",   # требуемый объём продавки (НКТ+ЭК+ГРП) / Кпр_до
    "flush_ratio",          # факт/требуемый объём продавки
    # объём кислотного состава
    "vol_required_ks",     # требуемый объём КС: цилиндр R=0.3м по перф. толщине, пористость 27%, / Кпр_до
    "ks_ratio",            # факт/требуемый объём КС
    # пластовые и забойные условия до обработки
    "reservoir_pressure",
    "pzab_before",
    "kpr_before",
    "delta_p_before",      # депрессия до ОПЗ: пластовое - забойное
]

# признаки для модели прогноза Кпр_после
KPR_FEATURE_COLS = FEATURE_COLS  # kpr_before уже включён выше

# история дебита по нефти/жидкости (автокорреляция с предыдущими месяцами) —
# исключается из модели прогноза дебита после ОПЗ, чтобы прогноз опирался на
# Кпр_до, давления и объёмы обработки, а не просто переносил предыдущий дебит.
#
# Исключение — `debit_last_before` (дебит нефти в последний месяц до ОПЗ):
# без какого-либо "якоря" на текущий уровень добычи модель `debit_after_curve`
# может предсказать абсолютный дебит после ОПЗ, никак не связанный с тем,
# сколько скважина добывала до обработки (на практике: скважина с дебитом
# ~1 м³/сут получала прогноз ~14 м³/сут даже при ks_vol=1, flush_vol=1).
# `debit_last_before` оставлен в признаках (с ограничением монотонности
# в train.py — выше дебит до ⇒ не ниже дебит после, при прочих равных), чтобы
# дать модели физический якорь по масштабу, не возвращая всю историю целиком.
DEBIT_HISTORY_COLS = {
    "debit_mean_before", "debit_trend_before",
    "debit_cv_before", "debit_deficit", "arps_q0", "arps_Di",
    "debit_mean_before_liquid", "debit_last_before_liquid",
    "arps_q0_liquid", "arps_Di_liquid",
}

# признаки для модели прогноза дебита после ОПЗ
DEBIT_FEATURE_COLS = [f for f in FEATURE_COLS if f not in DEBIT_HISTORY_COLS]

# признаки для модели прогноза дебита жидкости после ОПЗ (debit_after_curve_liquid) —
# жидкостный аналог DEBIT_FEATURE_COLS, тот же набор (без истории дебита)
LIQUID_FEATURE_COLS = DEBIT_FEATURE_COLS

# доп./переопределяющие маппинги колонок для consolidated_report_arps_smoothed_enriched.xlsx
# (объединяется с COL_MAP как {**COL_MAP, **OIL_COL_MAP}); используется в data.load_and_clean_oil
OIL_COL_MAP = {
    "reservoir_pressure": "опз_пластовое_давление_атм",
    "pzab_before"       : "опз_pзаб_до_атм",
    "kpr_before"        : "опз_кпр_до_м3сут_атм",
    "pzab_after"        : "опз_pзаб_после_атм",
    "kpr_after"         : "опз_кпр_после_м3сут_атм",
    "flush_vol"         : "опз_продавка_м3",
    "nkt_vol"           : "Объем НКТ - Расчет",
    "is_horizontal"     : "Горизонтальная скважина (1=да, AV>=50 м; 0=вертикальная)",
    "match_status"      : "опз_статус",
}

# маппинг колонок consolidated_report_fullFluid_arps_smoothed_enriched.xlsx — те же
# строки (Файл+Дата), что и в consolidated_report_arps_smoothed_enriched.xlsx, но
# "Месяц N (Арпс)" в этом файле — дебит ЖИДКОСТИ, а не нефти; используется в
# data.load_and_clean_liquid для подмешивания month_i_before/after_liquid
FLUID_COL_MAP = {
    "date": "Дата",
    **{f"month_{i}_before_liquid": f"Месяц {i} (Арпс)"      for i in range(1, 13)},
    **{f"month_{i}_after_liquid" : f"Месяц {i + 12} (Арпс)" for i in range(1, 13)},
}

CRITICAL_COLS = ["ks_vol", "perf_sum", "grp_done", "is_horizontal"]

TARGETS = {
    "kpr"              : "Коэффициент продуктивности после ОПЗ (Кпр_после, м³/сут/атм)",
    "pzab_after"       : "Забойное давление после ОПЗ (Рзаб_после, атм)",
    "debit_after_curve": "Прогноз дебита нефти по месяцам 1–12 после ОПЗ (м³/сут)",
    "debit_after_curve_liquid": "Прогноз дебита жидкости по месяцам 1–12 после ОПЗ (м³/сут)",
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
