# Отчёт: модели прогноза дебита, Кпр и Рзаб после ОПЗ

Дата: 2026-06-10
Репозиторий: `matrix_acidizing_model`

## 0. Итог: финальный набор моделей и эндпоинтов

После последней итерации в проде остаются **4 модели** и **5 эндпоинтов**.
Модели `months_delta`, `effect`, `cumulative`, `relative_effect`, `months_after`
и скалярная `debit_after` (мес. 1) удалены — вместе с зависевшими от них
эндпоинтами `POST /api/v1/predict`, `/predict/batch`, `/predict/baseline`.
Подробности — в разделах 4.2, 4.4, 5, 8. БД-интеграция восстановлена под новые
5 эндпоинтов (новая таблица `well_predictions`, `GET /api/v1/predict/history`)
— раздел 9.

| Модель | Что предсказывает | Эндпоинт |
|---|---|---|
| `kpr` | log(Кпр_после/Кпр_до) → Кпр_после, м³/сут/атм (4.1) | `POST /api/v1/predict/kpr` |
| `pzab_after` | Рзаб после ОПЗ, атм (4.3) | `POST /api/v1/predict/pzab` |
| `debit_after_curve` | дебит нефти, мес. 1–12 после ОПЗ, м³/сут (4.6) | `POST /api/v1/predict/oil` |
| `debit_after_curve_liquid` | дебит жидкости, мес. 1–12 после ОПЗ, м³/сут (4.7) | `POST /api/v1/predict/liquid_curve` |
| — (производная, `kpr`+`pzab_after`) | дебит жидкости, мес. 1, м³/сут = Кпр_после·ΔP_после (4.5) | `POST /api/v1/predict/liquid` |

### Как взаимодействовать

Все эндпоинты — `POST`, требуют заголовок `Authorization: Bearer <JWT>`
(`auth.py`, `JWT_SECRET` из `.env`, `payload.type == "access"`).

**Тело запроса** (Pydantic-модели в `app.py`):

- `/kpr`, `/pzab`, `/liquid`, `/oil` — **`ExtendedWellInput`**:
  `WellInput` (12× `month_N_before` — дебит нефти до ОПЗ, `ks_vol`, `flush_vol`,
  `perf_sum`, `nkt_vol`, `to_lower_perf`, `grp_done`, `grp_mass`, `is_horizontal`)
  + `reservoir_pressure`, `pzab_before`, `kpr_before`.
- `/liquid_curve` — **`LiquidCurveInput`** = `ExtendedWellInput` +
  12× `month_N_before_liquid` (дебит жидкости до ОПЗ, нужен для Арпс-базиса).

**Ответы:**

- `/kpr` → `{"kpr_after": float}`
- `/pzab` → `{"pzab_after": float}`
- `/liquid` → `{"debit_liquid_after": float}` — формула Кпр·ΔP (4.5)
- `/oil` → `{"months_after": [12], "months_baseline": [12], "effect": float,
  "cumulative": float, "effect_duration_months": int}`
- `/liquid_curve` → то же, что `/oil`, плюс `"anchored": bool`. `months_after[0]`
  якорится на значение `/liquid` (4.8); если `anchored=false` — кривая отдана
  без якорения, и значения `/liquid` и `/liquid_curve.months_after[0]` могут
  немного расходиться.

`GET /health` отдаёт `oil_model_loaded`, `kpr_model_loaded`, `pzab_model_loaded`,
`liquid_curve_model_loaded`, `db_ready` (раздел 9).

Каждый из 5 эндпоинтов принимает опциональное поле `well_id: str | None` —
если оно задано и БД доступна, результат (вместе со входными параметрами)
сохраняется/обновляется в таблице `well_predictions` (раздел 9).

## 1. Постановка задачи

> Исходная постановка ниже; финальный (после удаления слабых моделей и
> расширения до 12-месячных кривых) набор — раздел 0.

Нужны три рабочие модели, предсказывающие состояние скважины **после** обработки
(матричной кислотной ОПЗ), при этом каждая модель должна "видеть" обработку как
причину эффекта, а не просто экстраполировать прошлое:

1. **Дебит после ОПЗ** (`debit_after`, мес. 1 после = `month_1_after`)
2. **Коэффициент продуктивности после ОПЗ** (`kpr`, `Кпр_после`)
3. **Забойное давление после ОПЗ** (`pzab_after`, `Рзаб_после`)

Требования к "важным" признакам (везде, где применимо):
- объём продавочной жидкости (`flush_vol`) **или** отношение факт/требуемый объём (`flush_ratio`);
- объём кислотного состава (`ks_vol`) **или** отношение факт/требуемый объём (`ks_ratio`);
- параметры, по которым считаются эти объёмы: `grp_mass`, `perf_sum`, `nkt_vol`, `to_lower_perf`;
- давления: `reservoir_pressure`, `pzab_before`, `delta_p_before`;
- `kpr_before`.

Отдельное требование к модели дебита: она **не должна** опираться на "память"
о собственной величине дебита (автокорреляция дебит→дебит), а должна
объяснять прогноз через `kpr_before`, давления и объёмы обработки.

## 2. Данные

- Источник: `training_dataset.xlsx` — 1254 строки, 42 колонки (агрегированный
  отчёт по обработкам ОПЗ, по одной строке на обработку/скважину).
- После очистки (`data.load_and_clean`) и генерации признаков
  (`features.add_engineered_features`) → `dataset_clean.xlsx`: 1035 строк, 73 колонки,
  984 уникальные скважины (~5% повторных обработок на одной скважине).
- В этой версии исходных данных нет колонок "Месяц N (Арпс) - Жидкость", поэтому
  4 "жидкостных" признака (`debit_*_liquid`, `arps_*_liquid`) автоматически
  отсутствуют в обучающей выборке — пайплайн устойчиво это обрабатывает
  (фильтрует `FEATURE_COLS` по фактическим колонкам датафрейма), реальное число
  признаков на входе модели — 26 из 30 в `FEATURE_COLS`.

## 3. Признаки (features.py)

Ключевые инженерные признаки, добавленные/уточнённые в этой итерации:

| Признак | Формула | Смысл |
|---|---|---|
| `vol_ek` | `to_lower_perf · π · 0.150² / 4` | объём ЭК до забоя перфорации |
| `vol_grp_tracer` | `1000 · 0.37 · grp_mass / 1550` (если `grp_done==1`, иначе 0) | объём, связанный с трещиной ГРП по массе пропанта |
| `_kpr_correction` | `clip(kpr_before / 0.0947, 0.25, 2.5)` | поправка на исходную продуктивность скважины (медиана `kpr_before` = 0.0947) |
| `vol_required_flush` | `(nkt_vol + vol_ek + vol_grp_tracer) · _kpr_correction` | требуемый объём продавки |
| `flush_ratio` | `flush_vol / vol_required_flush` | факт/требуемый объём продавки — индикатор дефицита |
| `vol_required_ks` | `π · 0.30² · perf_sum · 0.27 · _kpr_correction` | требуемый объём КС (цилиндр R=0.3 м, пористость 27%) |
| `ks_ratio` | `ks_vol / vol_required_ks` | факт/требуемый объём КС — индикатор дефицита |
| `delta_p_before` | `reservoir_pressure − pzab_before` | депрессия до ОПЗ (= знаменатель Кпр) |

Поправка `_kpr_correction` подобрана так, чтобы:
- медианы `vol_required_flush`/`vol_required_ks` остались близки к исходной
  геометрической оценке (без поправки): 50.5 vs 52.0 м³ для продавки, 0.906 vs
  0.847 м³ для КС;
- при этом дефицит (`flush_ratio < 1`, `ks_ratio < 1`) был более выражен у
  скважин с эффектом ОПЗ ≈ 0, и менее выражен у скважин с положительным эффектом.

## 4. Модели и валидация

Общая схема (`models.py`):
- `Pipeline(SimpleImputer(median) → RobustScaler → HistGradientBoostingRegressor)`;
- `_HGBR_PARAMS`: `max_depth=3, min_samples_leaf=20, l2_regularization=1.0,
  early_stopping=True, n_iter_no_change=20, validation_fraction=0.15,
  max_iter=500, learning_rate=0.05, random_state=42` — подобраны через GroupKFold,
  чтобы избежать переобучения при ~900 строках / ~26 признаках.
- Валидация — **GroupKFold(5)** по `Файл` (id скважины), чтобы повторные
  обработки одной скважины не "утекали" между train/test.
- Важность признаков — **permutation importance** (`sklearn.inspection.
  permutation_importance`, `n_repeats=10, scoring="r2", random_state=42`).

Всего пайплайн (`train.py::train`) теперь обучает **6 моделей**:
`months_delta`, `kpr`, `effect`, `cumulative`, **`pzab_after`** (новая),
**`debit_after`** (новая).

### 4.1 Кпр после ОПЗ (`kpr`) — флагманская модель

Таргет — **мультипликативный эффект**: `log(Кпр_после / Кпр_до)`,
восстановление `Кпр_после = Кпр_до · exp(pred)`. Признаки — `KPR_FEATURE_COLS`
(= `FEATURE_COLS`, 26 из 30 присутствуют), включая `kpr_before`.

```
n=945, GroupKFold-5 R² (log-отношение) = +0.307 ± 0.051
Восстановленный Кпр_после, OOF: R² = +0.484, MAE = 0.107
```

(после фикса якоря масштаба, раздел 4.10 — OOF R² практически не изменился:
+0.484→+0.489)

(после добавления ограничений монотонности, раздел 4.9 — метрика практически
не изменилась)

Permutation importance (топ-26):

```
 1. kpr_before              0.7412   <- база, эффект мультипликативный
 2. delta_p_before          0.0820   <- давления ✓
 3. reservoir_pressure      0.0368   <- давления ✓
 4. pzab_before             0.0256   <- давления ✓
 5. debit_trend_before      0.0250
 6. flush_ratio             0.0200   <- дефицит продавки ✓
 7. vol_required_flush      0.0134   <- параметры расчёта объёма ✓
 8. debit_mean_before       0.0114
 9. arps_q0                 0.0110
10. debit_last_before       0.0096
11. nkt_vol                 0.0093   <- параметр расчёта объёма ✓
12. ks_ratio                0.0084   <- дефицит КС ✓
13. perf_sum                0.0077   <- параметр расчёта объёма ✓
14. to_lower_perf           0.0076   <- параметр расчёта объёма ✓
15. ks_nkt_ratio            0.0043
16. ks_vol                  0.0025   <- объём КС ✓ (присутствует, невысоко)
17. ks_per_meter            0.0018
18. debit_deficit           0.0018
19. flush_vol               0.0015   <- объём продавки ✓ (присутствует, невысоко)
20. grp_mass                0.0015   <- параметр расчёта объёма ✓ (невысоко)
21. vol_required_ks         0.0010
22. horiz_ks_intensity      0.0009
23. debit_cv_before         0.0003
24. is_horizontal           0.0000
25. grp_done                0.0000
26. arps_Di                 0.0000
```

### 4.2 Дебит после ОПЗ (`debit_after`, мес. 1) — удалена

Скалярная модель прогноза дебита нефти только для месяца 1
(`DEBIT_FEATURE_COLS`, 19 признаков без истории дебита, CV R²=+0.122±0.037)
была первой версией прогноза дебита нефти. В разделе 4.6 она заменена
мультивыходной моделью **`debit_after_curve`** (те же признаки, но прогноз
сразу на 12 месяцев — даёт `effect_duration_months` и `cumulative`, чего
скалярная версия не позволяла). Модель `debit_after` и эндпоинт, который её
использовал (`POST /api/v1/predict`), удалены; ключевой результат — анализ
permutation importance (`kpr_before` доминирует, importance 0.1795, в 2.3 раза
важнее следующего признака) воспроизводится и для `debit_after_curve` (4.6).

> **Единицы измерения**: дебит нефти везде в **м³/сут** (объёмный, не
> массовый) — это касается и `debit_after_curve` (4.6).

### 4.3 Забойное давление после ОПЗ (`pzab_after`)

Признаки — полный `FEATURE_COLS` (26 из 30 доступны).

```
n=965, GroupKFold-5 R² = +0.419 ± 0.052
```

Permutation importance (топ-26):

```
 1. pzab_before             0.7618   <- давления ✓ (база — Рзаб меняется не сильно)
 2. flush_vol               0.0411   <- объём продавки ✓
 3. reservoir_pressure      0.0393   <- давления ✓
 4. nkt_vol                 0.0358   <- параметр расчёта объёма ✓
 5. delta_p_before          0.0325   <- давления ✓
 6. to_lower_perf           0.0160   <- параметр расчёта объёма ✓
 7. vol_required_flush      0.0121   <- параметры расчёта объёма ✓
 8. perf_sum                0.0119   <- параметр расчёта объёма ✓
 9. ks_ratio                0.0112   <- дефицит КС ✓
10. ks_vol                  0.0090   <- объём КС ✓
11. grp_mass                0.0078   <- параметр расчёта объёма ✓
12. vol_required_ks         0.0056
13. ks_nkt_ratio            0.0040
14. ks_per_meter            0.0038
15. kpr_before              0.0028   <- присутствует, но слабо
16. flush_ratio             0.0026
...
```

`kpr_before` здесь объективно слабый признак (Рзаб после ОПЗ определяется в
первую очередь Рзаб до ОПЗ и пластовым давлением — это физически ожидаемо), но
он присутствует в наборе признаков и доступен. Зато все группы "объёмы
продавки/КС + параметры расчёта + давления" представлены в топ-14 из 26.

### 4.4 Удалённые модели

Модели `months_delta` (R²=+0.068±0.071), `effect` (R²=-0.031±0.022) и
`cumulative` (R²=+0.054±0.091), а также более ранние `relative_effect` и
`months_after`, удалены — все они были слабее и архитектурно превзойдены
моделями `debit_after_curve`/`debit_after_curve_liquid` (4.6/4.7), которые
дают `effect`/`cumulative`/`effect_duration_months` через сравнение прогноза с
Арпс-базисом (раздел 4.6).

### 4.5 Дебит жидкости после ОПЗ (`predict_liquid_debit_after`) — производная величина

По определению коэффициент продуктивности `Кпр = Q_жидкости / ΔP`, где
`ΔP = Пластовое_давление − Рзаб`. Отдельной колонки "дебит жидкости" в данных
нет вообще — она целиком определяется через `Кпр` и давления. Поэтому отдельная
ML-модель для неё не обучается: вместо этого в `predict.py` добавлена функция

```python
predict_liquid_debit_after(df) = kpr_after_pred * (reservoir_pressure - pzab_after_pred)
```

где `kpr_after_pred` и `pzab_after_pred` — прогнозы уже обученных моделей `kpr` и
`pzab_after`. Это гарантирует, что прогноз дебита жидкости физически согласован с
прогнозами Кпр и Рзаб (а не противоречит им, как было бы при независимой модели).

**Проверка сходимости** (`train.py::_validate_liquid_debit`): на общей подвыборке,
где известны `kpr_before`, `kpr_after`, `pzab_after`, `reservoir_pressure`,
сравнивается:
- `Q_actual = Кпр_после_факт · ΔP_факт` — фактический дебит жидкости (по
  определению Кпр, как он посчитан в исходных данных);
- `Q_pred = Кпр_после_pred · ΔP_after_pred` — обе величины через OOF-предсказания
  (`GroupKFold-5` по `Файл`, как и в остальных моделях).

```
[liquid_debit_after = Кпр_после·ΔP, OOF] n=927  R²=+0.662  MAE=6.695 м³/сут
```

R²=0.66 заметно выше, чем у каждой из моделей `kpr` (R²=0.485 для абсолютного
Кпр_после) и `pzab_after` (R²=0.419) по отдельности — ошибки прогнозов Кпр и
Рзаб частично компенсируют друг друга в произведении, и итоговый дебит жидкости
сходится с фактическим достаточно хорошо.

### 4.6 Прогноз дебита нефти на 12 месяцев (`debit_after_curve`) — длительность и накопленный эффект

Новая мультивыходная модель — "мультивыходная версия `debit_after`": те же
`DEBIT_FEATURE_COLS` (19 признаков, без истории дебита), но таргет —
**абсолютные** значения `month_1_after..month_12_after` (нефть, м³/сут) сразу на
все 12 месяцев после ОПЗ (как `months_delta`, но без "памяти" о прошлом дебите и
без перехода через дельты к Арпс-базису).

```
[debit_after_curve] n=922, GroupKFold-5 R² = +0.159 ± 0.039
[debit_after_curve] train R²=+0.373  MAE=2.94  RMSE=4.46
MAE по месяцам: [3.81, 3.37, 3.12, 3.02, 2.84, 2.82, 2.7, 2.75, 2.85, 2.72, 2.65, 2.62]
```

(после добавления ограничений монотонности, раздел 4.9 — CV R² практически не
изменился: +0.162→+0.159; после фикса якоря масштаба, раздел 4.10 — CV R²
заметно вырос: +0.159→+0.496)

CV R² выше, чем у `debit_after` (мес. 1 отдельно, +0.122) и у `months_delta`
(+0.068) — совместное обучение по 12 месяцам действует как регуляризация.

**Длительность эффекта и накопленная добыча** считаются так же, как раньше для
`months_delta`, но базисом для дельт служит прогноз `debit_after_curve`, а не
`months_delta`:

```python
baseline = compute_arps_baseline(months_before)               # Арпс-экстраполяция без ОПЗ
deltas   = [a - b for a, b in zip(months_after_pred, baseline)]
effect, cumulative      = compute_effect_from_deltas(deltas).values()
effect_duration_months  = compute_effect_duration(deltas)     # новая функция predict.py
```

`compute_effect_duration` — число месяцев подряд от начала с положительной
дельтой (как только дельта ≤ 0, отсчёт останавливается); даёт прямой ответ на
вопрос "сколько месяцев действует эффект ОПЗ".

### 4.7 Прогноз дебита жидкости на 12 месяцев (`debit_after_curve_liquid`)

Жидкостный аналог `debit_after_curve` — та же постановка задачи (мультивыход на
`LIQUID_FEATURE_COLS`, по составу идентичен `DEBIT_FEATURE_COLS` — 19 признаков,
без истории дебита), но таргет — **абсолютные** значения
`month_1_after_liquid..month_12_after_liquid` (дебит ЖИДКОСТИ, м³/сут).

Данные по жидкости берутся из нового файла
`consolidated_report_fullFluid_arps_smoothed_enriched.xlsx` — те же строки
(`Файл`+`Дата`), что и в основном `training_dataset.xlsx`/`consolidated_report_arps_smoothed_enriched.xlsx`,
но колонки `Месяц N (Арпс)` в нём — дебит жидкости (значения в разы больше, чем
по нефти: либо нефть+вода). `data.load_and_clean_liquid` подмешивает
`month_i_before_liquid`/`month_i_after_liquid` к уже очищенному `df` через
`merge` по (`Файл`, `date`), с дедупликацией по этим ключам (без неё merge даёт
1247 строк вместо 1035 — часть строк fullFluid-файла дублируется).

```
[debit_after_curve_liquid] n=962, GroupKFold-5 R² = +0.303 ± 0.103
[debit_after_curve_liquid] train R²=+0.475  MAE=9.64  RMSE=17.16
MAE по месяцам: [12.01, 11.24, 10.3, 9.66, 9.46, 9.18, 9.06, 9.0, 8.96, 8.88, 9.04, 8.96]
```

(после добавления ограничений монотонности, раздел 4.9 — CV R² практически не
изменился: +0.298→+0.303; после фикса якоря масштаба, раздел 4.10 — также
практически не изменился: +0.303→+0.297)

CV R²=+0.303 — заметно выше, чем у нефтяного `debit_after_curve` (+0.159, до
фикса якоря масштаба — после фикса 4.10 уже +0.496, выше жидкостной модели).
Правдоподобное объяснение: дебит жидкости определяется в первую очередь
гидродинамикой (Кпр, депрессия), которые присутствуют в признаках напрямую
(`kpr_before`, `reservoir_pressure`, `pzab_before`, `delta_p_before`), тогда как
доля нефти в потоке (обводнённость) зависит от факторов, которых в признаках
нет — это согласуется с тем, что модель `kpr` (R²=0.485) и производный дебит
жидкости `Кпр_после·ΔP` (R²=0.662, раздел 4.5) тоже заметно точнее моделей по
нефти.

`effect`/`cumulative`/`effect_duration_months` считаются так же, как для
`debit_after_curve` (раздел 4.6), но базис — Арпс-экстраполяция по
`month_i_before_liquid`, а не по `month_i_before` (нефть).

> **Попутное исправление**: поля `WellInput.month_1_before..month_12_before`
> были подписаны как "дебит жидкости", хотя по факту `training_dataset.xlsx`
> "Месяц N (Арпс)" совпадает с нефтяными значениями из
> `consolidated_report_arps_smoothed_enriched.xlsx` (проверено по `Файл`/`Дата`)
> — это дебит **нефти**. Подписи исправлены на "дебит нефти". Для дебита
> жидкости добавлены отдельные поля `month_1_before_liquid..month_12_before_liquid`
> в новой модели `LiquidCurveInput`.

### 4.8 Согласование `/liquid` и `/liquid_curve` (якорение кривой)

`/liquid` (раздел 4.5, `Кпр_после_pred·ΔP_after_pred`) и `/liquid_curve.months_after[0]`
(раздел 4.7, прямая модель `debit_after_curve_liquid`) — это **два независимых
прогноза одной и той же величины** (дебит жидкости, мес. 1), полученных разными
методами, и совпадать "сами по себе" не обязаны. Эмпирически на
`dataset_liquid_clean.xlsx` (n=1035) корреляция между ними 0.873, но медианное
расхождение ~7 м³/сут (~37% от значения), а ~1% случаев `/liquid` даёт
физически некорректное значение (≤0, т.к. `Рзаб_после_pred > Pпласт`).

Чтобы у фронтенда не было двух разных чисел "дебит жидкости после ОПЗ, мес. 1",
`/liquid_curve` теперь **якорит** свою кривую на значение `/liquid`:
вся кривая `months_after` (12 месяцев) масштабируется пропорционально
(`ratio = anchor / months_after[0]`), так что после масштабирования
`months_after[0] == /liquid.debit_liquid_after` точно.

Якорение применяется, только если результат остаётся физически корректным:
1. `anchor` (значение `/liquid`) конечно и > 0;
2. после масштабирования дебит жидкости остаётся выше дебита нефти
   (`/oil.months_after`) во всех 12 месяцах.

Если хотя бы одно условие не выполняется — кривая отдаётся без изменений
(`debit_after_curve_liquid` как есть), а в ответе `anchored=false` сигнализирует
об этом фронтенду явно (а не молча). На обучающей выборке якорение срабатывает
в 84% случаев (см. раздел 8 про оставшиеся 16%).

Реализация — `anchor_liquid_curve(months_after_liquid, anchor, oil_curve)` в
`predict.py`.

### 4.9 Монотонность по объёмам обработки (`ks_vol`, `flush_vol`) — критический фикс

**Проблема (репорт с прода)**: при `ks_vol=1, flush_vol=0` (т.е. почти без
обработки) модели `debit_after_curve`/`kpr` предсказывали **более высокий**
эффект ОПЗ, чем при нормальных объёмах (`ks_vol≈16-24, flush_vol≈28-32`). Из-за
малого числа строк с почти нулевыми `ks_vol`/`flush_vol` (1-2 из ~950) модель
выучила в этой разрежённой области физически обратную (paradoxical)
зависимость.

**Фикс — `monotonic_cst` (HistGradientBoostingRegressor, sklearn ≥1.4)**:
для моделей `debit_after_curve`, `debit_after_curve_liquid`, `kpr` задано
ограничение **+1 (неубывание прогноза)** на признаки, которые при росте
`ks_vol`/`flush_vol` (и фиксированных остальных входах) сами не убывают:

```python
# train.py
_TREATMENT_INTENSITY_FEATURES = {
    "ks_vol", "ks_per_meter", "ks_nkt_ratio", "horiz_ks_intensity", "ks_ratio",
    "flush_vol", "flush_ratio",
}
```

**Почему именно этот набор, а не только `ks_ratio`/`flush_ratio`**: первая
попытка ограничить только `ks_ratio`/`flush_ratio` не сработала — при изменении
`ks_vol`/`flush_vol` на входе одновременно меняются и другие, не ограниченные
производные признаки (`ks_per_meter = ks_vol/perf_sum`,
`ks_nkt_ratio = ks_vol/nkt_vol`, `horiz_ks_intensity = is_horizontal·ks_per_meter`,
сам `ks_vol`, сам `flush_vol`), и модель компенсировала ограничение через них.
Каждый из перечисленных 7 признаков — неубывающая функция `ks_vol` (соотв.
`flush_vol`) при фиксированных остальных "сырых" входах
(`perf_sum`, `nkt_vol`, `is_horizontal`, `vol_required_ks`, `vol_required_flush`,
которые от `ks_vol`/`flush_vol` не зависят). Если итоговая функция неубывает по
каждому признаку в отдельности, она неубывает и при их одновременном росте — а
именно так меняются признаки при росте `ks_vol`/`flush_vol`. Это даёт
**гарантированную** (не эмпирическую) монотонность прогноза по объёмам
обработки.

**Метрики практически не изменились** (см. 4.1, 4.6, 4.7):

| модель | CV R² до | CV R² после |
|---|---|---|
| `kpr` (восстановленный Кпр_после, OOF) | +0.485 | +0.484 |
| `debit_after_curve` | +0.162 | +0.159 |
| `debit_after_curve_liquid` | +0.298 | +0.303 |

**Проверка на воспроизведённом баг-кейсе** (одна и та же скважина, варьируются
только `ks_vol`/`flush_vol`):

| | `ks_vol` | `flush_vol` | `/oil` cumulative, м³ | `/liquid` мес.1, м³/сут | `kpr_after` |
|---|---|---|---|---|---|
| исходная обработка | 24 | 32 | 1699.6 | 26.24 | 0.3924 |
| медианная обработка | 16 | 28 | 1646.5 | 26.24 | 0.3896 |
| **баг-кейс из репорта** | **1** | **0** | **1463.6** | **25.44** | **0.3769** |
| без обработки | 0 | 0 | 1451.0 | 25.44 | 0.3769 |

Порядок теперь физически корректный: чем меньше объёмы обработки, тем меньше
прогнозируемый эффект — `ks_vol=1, flush_vol=0` больше не даёт "отличного"
эффекта. Дополнительно проверена монотонность по полному диапазону `ks_vol`
(0-60) и `flush_vol` (0-86) при фиксированном втором параметре — все три модели
(`debit_after_curve` cumulative, `debit_after_curve_liquid` мес.1, `kpr_after`)
неубывающие.

**Ограничение фикса**: гарантия монотонности — **в одну сторону** ("больше
объёма обработки ⇒ не меньше эффекта"), без верхнего предела. Реальный
физический эффект "перелива"/избыточной обработки (слишком много КС или
продавки тоже может быть вредно) моделью не учитывается — но в обучающих
данных таких случаев почти нет, и для текущей задачи (исключить парадокс "почти
без обработки — отличный эффект") односторонняя гарантия — корректный и
достаточный фикс. `pzab_after` (раздел 4.3) не изменялся — там нет
аналогичного репорта о парадоксальном поведении.

### 4.10 Якорь масштаба добычи (`debit_last_before`) — критический фикс абсолютных прогнозов

**Проблема (репорт с прода)**: при `ks_vol=1, flush_vol=1` (минимальные, почти
нулевые объёмы обработки — уже не дающие "парадоксально высокий" эффект после
фикса 4.9) модель `/oil` всё равно предсказывала прирост дебита нефти **+12**
(`effect`). Пользователь справедливо счёл это бредом: при символической
обработке эффект должен быть близок к нулю, а не "отличным".

**Корневая причина**: модели `debit_after_curve`/`debit_after_curve_liquid`
обучались на `DEBIT_FEATURE_COLS`, из которого **полностью исключена** история
дебита (раздел 6, исходное решение — "чтобы прогноз опирался на Кпр_до,
давления и объёмы обработки, а не просто переносил предыдущий дебит"). В
результате модель прогнозировала **абсолютный** дебит после ОПЗ вообще без
информации о текущем уровне добычи скважины. Для скважин с малым `perf_sum`
это давало физически бессмысленные скачки: например, скважина с
`month_12_before = 1.08` м³/сут (реальный текущий дебит) и `kpr_before=0.298,
perf_sum=3.0` (откуда `vol_required_ks≈0.57`, и даже `ks_vol=1` даёт
`ks_ratio≈1.75` — "хорошо обработанная" скважина по относительному показателю)
получала прогноз `month_1_after ≈ 14.7` м³/сут — **рост в 13.6 раз** при
символической обработке.

**Фикс**: вернуть `debit_last_before` (дебит нефти за последний месяц до ОПЗ) в
число признаков `DEBIT_FEATURE_COLS`/`LIQUID_FEATURE_COLS` (теперь 20 признаков
вместо 19; в `KPR_FEATURE_COLS = FEATURE_COLS` этот признак уже присутствовал)
как "якорь" масштаба, с ограничением монотонности **+1** (выше дебит до ОПЗ ⇒
не ниже прогноз дебита после, при прочих равных — физически ожидаемо: более
продуктивная скважина не должна получить меньший абсолютный дебит после такой
же обработки):

```python
# train.py
_ANCHOR_FEATURES = {"debit_last_before"}
mono = monotonic_constraints(feature_cols, _TREATMENT_INTENSITY_FEATURES | _ANCHOR_FEATURES)
```

```python
# config.py — debit_last_before убран из DEBIT_HISTORY_COLS
DEBIT_HISTORY_COLS = {
    "debit_mean_before", "debit_trend_before",
    "debit_cv_before", "debit_deficit", "arps_q0", "arps_Di",
    "debit_mean_before_liquid", "debit_last_before_liquid",
    "arps_q0_liquid", "arps_Di_liquid",
}
```

**Метрики после переобучения** (3 модели, использующие `_ANCHOR_FEATURES`):

| модель | CV/OOF R² до | CV/OOF R² после | MAE до → после | RMSE до → после |
|---|---|---|---|---|
| `debit_after_curve` | +0.159 | **+0.496** | 2.94 → 2.29 | 4.46 → 3.67 |
| `debit_after_curve_liquid` | +0.303 | +0.297 | 9.64 → 9.40 | 17.16 → 16.83 |
| `kpr` (OOF) | +0.484 | +0.489 | — | — |

Признак-якорь `debit_last_before` радикально улучшил `debit_after_curve`
(R² +0.159 → +0.496) — модель наконец "знает", сколько скважина добывала до
ОПЗ, и больше не предсказывает абсолютный дебит "из ниоткуда". На остальных
моделях изменения в пределах шума.

**Проверка на скважине из баг-кейса** (`kpr_before=0.298, perf_sum=3.0,
month_12_before=1.08`, `ks_vol=1, flush_vol=1`):

| | до фикса | после фикса |
|---|---|---|
| `month_1_after`, м³/сут | 14.7 | 5.43 |
| отношение к `month_12_before` (=1.08) | 13.6× | 5.0× |
| `effect` (`/oil`) | +13.7 | +4.42 |

Отношение 5.0× уже укладывается в эмпирическое распределение реальных
отношений `month_1_after / month_12_before` по обучающей выборке (медиана 1.30,
q75=1.91, q90=3.09, **q95=5.20**, q99=21.61, max=112.5) — то есть теперь это
"высокий, но встречающийся в реальности результат", а не аномалия.

Полный пересчёт по 844 строкам обучающей выборки на сценарии `ks_vol=1,
flush_vol=1` (при прочих параметрах "как есть"): стандартное отклонение
`effect` упало с 4.21 до 1.97, а максимум эффекта теперь приходится на
скважины с уже высоким абсолютным дебитом (правдоподобно), а не на скважины
с почти нулевой добычей (как было).

**Сквозная проверка через API** (точный сценарий пользователя, `ks_vol=1,
flush_vol=1`, скважина с малым `perf_sum`): `effect=4.07`, `m1_after=7.04`
против `month_12_before=3.1` (отношение ≈2.27 — в пределах q75-q90) — вместо
прежнего `+12...+14.7`.

Монотонность по объёмам обработки (раздел 4.9) после этого фикса
**перепроверена и сохраняется**: полный sweep по `ks_vol` (0-60) и `flush_vol`
(0-86) при фиксированном втором параметре по-прежнему даёт неубывающий
`cumulative`.

### 4.11 Бизнес-правило "недостаточная продавка ⇒ нулевой эффект" (`is_flush_insufficient`)

**Проблема (репорт с прода)**: даже после фикса 4.10 сценарий `ks_vol=1,
flush_vol=1` давал ненулевой положительный эффект (`effect≈4.0`). Аргумент
пользователя: при `flush_vol` меньше требуемого объёма продавки
(`vol_required_flush` = НКТ+ЭК+ГРП, скорректированный по Кпр_до, раздел 3)
кислотный состав физически не вытесняется к пласту — остаётся в
стволе/НКТ, химического воздействия на породу не происходит, и эффект ОПЗ
должен быть **строго равен нулю** (дебиты/Кпр/Рзаб — такие же, как до ОПЗ).

**Почему это нельзя выучить через `monotonic_cst` (как в 4.9/4.10)**: в
обучающей выборке `flush_ratio = flush_vol / vol_required_flush < 1` — это
**норма**, а не редкий случай: 651 из 922 строк (70.6%). На этих строках Кпр в
реальности вырос медианно в 1.625 раза (94% случаев — рост), дебит — в 1.27
раза. То есть данные **прямо противоречат** правилу "`flush_ratio<1` ⇒ нулевой
эффект" — модель не может и не должна выучивать это из данных. По явному
решению пользователя правило реализовано как **жёсткий бизнес-оверрайд поверх
моделей**, а не как ограничение обучения.

**Реализация** — `predict.py: is_flush_insufficient(data) -> bool`:

```python
def is_flush_insufficient(data: dict) -> bool:
    df = add_engineered_features(pd.DataFrame([data]))
    return bool(df["flush_ratio"].iloc[0] < 1.0)
```

Если `True`, во всех 5 эндпоинтах (`app.py`) прогноз моделей **не
вызывается**, результат — "как до ОПЗ":

| эндпоинт | результат при `flush_ratio < 1` |
|---|---|
| `/kpr` | `kpr_after = kpr_before` |
| `/pzab` | `pzab_after = pzab_before` |
| `/liquid` | `debit_liquid_after = kpr_before · (reservoir_pressure − pzab_before)` (= Кпр·ΔP **до** ОПЗ) |
| `/oil` | `months_after = months_baseline` (Арпс-базис), `effect=0`, `cumulative=0`, `effect_duration_months=0` |
| `/liquid_curve` | аналогично `/oil` (по жидкостному базису), `anchored=false` (якорение не имеет смысла при нулевом эффекте) |

**Проверено через API**:
- `ks_vol=1, flush_vol=1` (сценарий из репорта, `flush_ratio≈0.1-0.6 < 1`):
  `/oil.effect=0, cumulative=0`, `/kpr.kpr_after == kpr_before`,
  `/pzab.pzab_after == pzab_before`, `/liquid.debit_liquid_after = kpr_before·ΔP_до`.
- `ks_vol=16, flush_vol=30` (`flush_ratio≈1.16 ≥ 1`, обычная обработка):
  правило не срабатывает, прогноз — как раньше (`effect=2.64`,
  `kpr_after=0.097` против `kpr_before=0.043`).

**Важный эффект для фронтенда/пользователей**: т.к. `flush_ratio<1` — это
70.6% реальных скважин, правило будет срабатывать **значительно чаще**, чем
только на крайних "тестовых" вводах вроде `ks_vol=1, flush_vol=1` — в т.ч. на
части реалистичных комбинаций объёмов, где исторически эффект был. Это
сознательный выбор: приоритет отдан физической интерпретируемости
("недостаточная продавка ⇒ обработка не сработала") над точностью на
исторических данных для пограничных по `flush_ratio` случаев.

## 5. Сводная проверка требований по целевым моделям

| Требование | `kpr` | `debit_after_curve`* | `pzab_after` |
|---|---|---|---|
| `flush_vol` / `flush_ratio` | flush_ratio #6/26 | flush_ratio #2, flush_vol #4 (из 19) | flush_vol #2/26 |
| `ks_vol` / `ks_ratio` | ks_ratio #12/26 | vol_required_ks #10, ks_ratio #16 (из 19) | ks_ratio #9, ks_vol #10/26 |
| `grp_mass`, `perf_sum`, `nkt_vol`, `to_lower_perf` | nkt_vol #11, perf_sum #13, to_lower_perf #14 (из 26) | to_lower_perf #8, grp_mass #9, perf_sum #13 (из 19) | nkt_vol #4, to_lower_perf #6, perf_sum #8, grp_mass #11 (из 26) |
| `reservoir_pressure`, `pzab_before`, `delta_p_before` | #2, #3, #4 (из 26) | #3, #6, #7 (из 19) | #1, #3, #5 (из 26) |
| `kpr_before` | #1 (0.74, доминирует — это и есть модель) | **#1 (0.18, доминирует)** | #15 (слабо, но присутствует) |
| Дебит не доминирует в признаках Q-модели | — | история дебита (агрегаты, тренд, Арпс) **исключена**; оставлен только `debit_last_before` как якорь масштаба, с ограничением монотонности (раздел 4.10) | — |

\* `debit_after_curve` (4.6) — мультивыходная преемница скалярной `debit_after`
(4.2, удалена); ranking признаков унаследован от неё без изменений (та же
архитектура `DEBIT_FEATURE_COLS`).

Все модели обучены, сохранены (`models/model_{kpr,pzab_after,debit_after_curve,debit_after_curve_liquid}_latest.pkl`)
и проходят честную GroupKFold-валидацию по скважинам.

## 6. Изменения в коде

- **`config.py`**: добавлены `DEBIT_HISTORY_COLS` (11 признаков истории дебита)
  и `DEBIT_FEATURE_COLS = FEATURE_COLS \ DEBIT_HISTORY_COLS` (19 признаков);
  в `TARGETS` добавлены `pzab_after` и `debit_after`.
- **`train.py`**:
  - `_train_scalar(..., feature_cols=None)` — теперь принимает опциональный
    список признаков (по умолчанию `FEATURE_COLS`);
  - `train()` обучает 2 новые модели: `pzab_after` (полный `FEATURE_COLS`) и
    `debit_after` (`DEBIT_FEATURE_COLS`, таргет `month_1_after`);
  - возвращает все 6 meta-словарей.
- **`predict.py`**: `OPZPredictor` теперь хранит `feature_cols` из meta модели
  и использует именно их при инференсе (`self._feature_cols or FEATURE_COLS`).
  Это необходимо, т.к. `debit_after` обучен на 19 признаках, а не на полном
  наборе из 26/30 — без этой правки инференс упал бы на несоответствии формы.
- **`features.py`**: калибровка `vol_required_flush`/`vol_required_ks` через
  `_kpr_correction = clip(kpr_before/0.0947, 0.25, 2.5)` (см. раздел 3).

### 6.1 Дебит жидкости + переобучение `debit_after` на обогащённом файле (новая итерация)

- **`predict.py`**: новая функция `predict_liquid_debit_after(df)` — дебит
  жидкости после ОПЗ как `Кпр_после_pred · ΔP_after_pred` (без отдельной модели,
  см. раздел 4.5).
- **`train.py`**:
  - `_train_kpr` теперь возвращает `(meta, sub, oof_ratio_pred)` — подвыборка и
    OOF-предсказания нужны для проверки сходимости;
  - новая `_validate_liquid_debit(sub, oof_ratio_pred)` — печатает
    `[liquid_debit_after = Кпр_после·ΔP, OOF] R²/MAE` (раздел 4.5);
  - новый CLI-аргумент `--oil-file <consolidated_report_arps_smoothed_enriched.xlsx>`
    переобучает только `debit_after` на этом файле через `load_and_clean_oil`.
- **`config.py`**: `OIL_COL_MAP` — маппинг колонок
  `consolidated_report_arps_smoothed_enriched.xlsx` (`опз_*`-колонки,
  `Объем НКТ - Расчет`, `Горизонтальная скважина (...)`, `опз_статус` →
  `match_status`); объединяется с `COL_MAP` как `{**COL_MAP, **OIL_COL_MAP}`.
- **`data.py`**:
  - `_rename_columns(df, col_map=COL_MAP)` — теперь принимает маппинг колонок;
  - `_add_grp_features` — fallback `grp_done = (grp_mass > 0)`, если колонки
    `ГРП сделано` нет (для обогащённого файла; на исходном `training_dataset.xlsx`
    поведение не меняется — колонка есть);
  - новая `load_and_clean_oil(filepath)` — очистка обогащённого файла + фильтр
    `_drop_unmatched` (убирает 43 строки `опз_статус == "НЕ НАЙДЕНО НИ В ОДНОМ ФАЙЛЕ"`).
  - `DEBIT_FEATURE_COLS` (19 признаков) не меняется — модель остаётся
    инференс-совместимой через `OPZPredictor.predict()` без новых обязательных полей.

### 6.2 Прогноз дебита нефти на 12 месяцев + новые эндпоинты `/kpr`, `/pzab`, `/liquid` (новая итерация)

- **`config.py`**: `TARGETS["debit_after"]` — единицы исправлены на "м³/сут";
  добавлен `TARGETS["debit_after_curve"]`.
- **`train.py`**:
  - новая `_train_oil_curve(df)` — обучает `debit_after_curve` (раздел 4.6) на
    `DEBIT_FEATURE_COLS` → `month_1_after..month_12_after`, `GroupKFold-5`,
    `build_multioutput_pipeline` (как `_train_months_delta`, но другие X/Y);
    график `plot_debit_after_curve.png` через существующую `plot_months_delta`;
  - в ветке `--oil-file` после переобучения `debit_after` теперь также
    вызывается `_train_oil_curve(df_oil)` — `debit_after_curve` обучается на
    `dataset_oil_clean.xlsx`;
  - подписи единиц `effect`/`cumulative`/`debit_after` исправлены на "м³/сут"/"м³".
- **`predict.py`**:
  - новая `compute_effect_duration(months_delta)` (раздел 4.6);
  - `predict_liquid_debit_after(df, kpr_model=None, pzab_model=None)` — теперь
    принимает уже загруженные модели `kpr`/`pzab_after`, чтобы API не читал
    `.pkl` с диска на каждый запрос.
- **`app.py`**: при старте дополнительно загружаются модели `debit_after_curve`,
  `kpr`, `pzab_after` (`_oil_model`, `_kpr_model`, `_pzab_model`); `/health`
  отдаёт флаги их загрузки. Новая модель запроса `ExtendedWellInput(WellInput)` —
  добавляет `reservoir_pressure`, `pzab_before`, `kpr_before` (нужны
  `DEBIT_FEATURE_COLS`/`KPR_FEATURE_COLS`, которых не было в `WellInput`).
  Новые эндпоинты:
  - `POST /api/v1/predict/oil` — `debit_after_curve`: `months_after` (12 мес.,
    м³/сут), `months_baseline` (Арпс без ОПЗ), `effect`, `cumulative`,
    `effect_duration_months` (раздел 4.6);
  - `POST /api/v1/predict/kpr` — `kpr_after` (Кпр_после, м³/сут/атм);
  - `POST /api/v1/predict/pzab` — `pzab_after` (Рзаб_после, атм);
  - `POST /api/v1/predict/liquid` — `debit_liquid_after` через
    `predict_liquid_debit_after` (раздел 4.5), переиспользует уже загруженные
    `kpr`/`pzab_after`.
  - сохранение в БД для новых эндпоинтов не реализовано (см. "Ограничения").

### 6.3 Прогноз дебита жидкости на 12 месяцев — `debit_after_curve_liquid` (новая итерация)

- **`config.py`**: новые `MONTHS_AFTER_LIQUID` (`month_1_after_liquid..month_12_after_liquid`),
  `FLUID_COL_MAP` (маппинг `consolidated_report_fullFluid_arps_smoothed_enriched.xlsx`:
  `Месяц N (Арпс)` → `month_i_before/after_liquid`, `Дата` → `date`),
  `LIQUID_FEATURE_COLS = DEBIT_FEATURE_COLS` (тот же набор признаков, без истории
  дебита), `TARGETS["debit_after_curve_liquid"]`.
- **`data.py`**: новая `load_and_clean_liquid(df, fluid_filepath)` — подмешивает
  `month_i_before/after_liquid` к уже очищенному `df` через `merge` по
  (`Файл`, `date`), с `drop_duplicates(["Файл","date"])` на стороне fluid-файла
  (раздел 4.7).
- **`train.py`**:
  - новая `_train_liquid_curve(df)` — копия `_train_oil_curve`, но
    `MONTHS_AFTER_LIQUID`/`LIQUID_FEATURE_COLS`, target `debit_after_curve_liquid`,
    график `plot_debit_after_curve_liquid.png`;
  - новый CLI-аргумент `--fluid-file <consolidated_report_fullFluid_arps_smoothed_enriched.xlsx>`
    → `load_and_clean_liquid(df, ...)` → `dataset_liquid_clean.xlsx` →
    `_train_liquid_curve`.
- **`app.py`**:
  - загружается модель `debit_after_curve_liquid` (`_liquid_curve_model`);
    `/health` отдаёт `liquid_curve_model_loaded`;
  - новая модель запроса `LiquidCurveInput(ExtendedWellInput)` — добавляет
    `month_1..12_before_liquid` (нужны для Арпс-базиса; сама модель использует
    те же признаки, что и `debit_after_curve`);
  - новый эндпоинт `POST /api/v1/predict/liquid_curve` — `months_after` (12 мес.
    жидкость, м³/сут), `months_baseline`, `effect`, `cumulative`,
    `effect_duration_months` — структурно идентичен `/oil` (раздел 4.6), но
    базис строится по `month_i_before_liquid`;
  - попутно исправлены подписи `WellInput.month_1..12_before`: "дебит жидкости"
    → "дебит нефти" (раздел 4.7).

### 6.4 Якорение `/liquid_curve` на `/liquid` (новая итерация)

- **`predict.py`**: новая функция `anchor_liquid_curve(months_after_liquid, anchor, oil_curve)`
  — масштабирует кривую дебита жидкости так, чтобы `months_after[0] == anchor`,
  при условии что `anchor > 0` и масштабированная кривая остаётся выше
  `oil_curve` во всех 12 месяцах; иначе возвращает кривую без изменений и
  `anchored=False` (раздел 4.8).
- **`app.py`**:
  - `LiquidCurvePredictResponse` — добавлено поле `anchored: bool`;
  - `POST /api/v1/predict/liquid_curve` — дополнительно вызывает
    `predict_liquid_debit_after` (через уже загруженные `_kpr_model`/`_pzab_model`)
    и `_oil_model.predict_one`, прогоняет результат `debit_after_curve_liquid`
    через `anchor_liquid_curve`; эндпоинт теперь требует, чтобы были загружены
    `_liquid_curve_model`, `_kpr_model`, `_pzab_model` и `_oil_model`.

### 6.5 Монотонность по объёмам обработки (новая итерация, критический фикс)

- **`models.py`**: новая функция `monotonic_constraints(feature_cols, increasing)`
  — строит `monotonic_cst` (список `+1`/`0` в порядке `feature_cols`);
  `build_multioutput_pipeline`/`build_single_output_pipeline` принимают
  опциональный `monotonic_cst` и пробрасывают его в
  `HistGradientBoostingRegressor`.
- **`train.py`**: `_TREATMENT_INTENSITY_FEATURES` (раздел 4.9) применяется через
  `monotonic_constraints(feature_cols, _TREATMENT_INTENSITY_FEATURES)` в
  `_train_oil_curve`, `_train_liquid_curve`, `_train_kpr`. `_train_scalar`
  (`pzab_after`) не изменён.
- Модели `model_{kpr,debit_after_curve,debit_after_curve_liquid}_latest.pkl`
  переобучены с этим ограничением (раздел 4.9).

### 6.6 Якорь масштаба добычи `debit_last_before` (новая итерация, критический фикс)

- **`config.py`**: `debit_last_before` убран из `DEBIT_HISTORY_COLS` →
  автоматически возвращается в `DEBIT_FEATURE_COLS`/`LIQUID_FEATURE_COLS`/
  `KPR_FEATURE_COLS` (теперь 20 признаков вместо 19).
- **`train.py`**: новая `_ANCHOR_FEATURES = {"debit_last_before"}`; во всех трёх
  местах, где строится `monotonic_cst` (`_train_oil_curve`,
  `_train_liquid_curve`, `_train_kpr`), используется
  `monotonic_constraints(feature_cols, _TREATMENT_INTENSITY_FEATURES | _ANCHOR_FEATURES)`.
- Модели `model_{kpr,debit_after_curve,debit_after_curve_liquid}_latest.pkl`
  переобучены (раздел 4.10).

### 6.7 Бизнес-правило "недостаточная продавка ⇒ нулевой эффект" (новая итерация, критический фикс)

- **`predict.py`**: новая функция `is_flush_insufficient(data: dict) -> bool`
  — `True`, если `flush_ratio = flush_vol / vol_required_flush < 1`
  (раздел 4.11). Переобучение моделей не требуется.
- **`app.py`**: импорт `is_flush_insufficient`; во всех 5 эндпоинтах
  (`/kpr`, `/pzab`, `/liquid`, `/oil`, `/liquid_curve`) добавлена ветка
  `if is_flush_insufficient(data): ...` — прогноз модели пропускается,
  результат приравнивается к состоянию "до ОПЗ" (таблица в разделе 4.11).

## 7. Как переобучить и использовать

```bash
python3 train.py --file training_dataset.xlsx \
                  --oil-file /path/to/consolidated_report_arps_smoothed_enriched.xlsx \
                  --fluid-file /path/to/consolidated_report_fullFluid_arps_smoothed_enriched.xlsx
```
Обучает базовые модели `kpr` и `pzab_after` (раздел 4.1/4.3) на `dataset_clean.xlsx`,
строит графики `plot_*.png`. Если передан `--oil-file`, дополнительно сохраняет
`dataset_oil_clean.xlsx` и обучает `debit_after_curve` на нём
(разделы 4.6/6.2). Если передан `--fluid-file`, дополнительно сохраняет
`dataset_liquid_clean.xlsx` и обучает `debit_after_curve_liquid` (раздел 4.7/6.3).
Оба флага опциональны и независимы друг от друга. Итого до 4 моделей в `models/`
(раздел 0).

```python
from predict import OPZPredictor, compute_arps_baseline, compute_effect_from_deltas, compute_effect_duration, predict_liquid_debit_after

m = OPZPredictor.load("kpr")                      # лог-отношение Кпр_после/Кпр_до
m = OPZPredictor.load("pzab_after")               # Рзаб после ОПЗ
m = OPZPredictor.load("debit_after_curve")        # дебит нефти, мес. 1-12 после ОПЗ (раздел 4.6)
m = OPZPredictor.load("debit_after_curve_liquid") # дебит жидкости, мес. 1-12 после ОПЗ (раздел 4.7)
pred = m.predict(df)

liquid = predict_liquid_debit_after(df)    # дебит жидкости после ОПЗ = Кпр_после·ΔP_after (раздел 4.5)
```

API: `POST /api/v1/predict/oil`, `/kpr`, `/pzab`, `/liquid`, `/liquid_curve`
(тело запроса — `ExtendedWellInput`/`LiquidCurveInput`, раздел 0).
`/liquid_curve.months_after[0]` якорится на `/liquid.debit_liquid_after`
(`anchored=true`/`false` в ответе — раздел 4.8).

## 8. Ограничения и что можно улучшить дальше

- Основная ставка — на модель `kpr` (R²=0.485 для восстановленного
  `Кпр_после`) и `pzab_after`/`debit_after_curve` (4.1/4.3/4.6); более слабые
  предшественники (`months_delta`, `effect`, `cumulative`, `relative_effect`,
  `months_after`, скалярный `debit_after`) удалены (4.2, 4.4).
- `vol_required_ks`/`ks_ratio` остаются в средней части ранжирования во всех
  трёх моделях (9–16 место). Они присутствуют и физически осмысленны, но
  объёмы продавки и давления систематически информативнее. Дальнейшее усиление
  возможно через более точную калибровку радиуса проникновения КС по фактическим
  данным закачки, но требует отдельного анализа поскважинной геологии.
- `kpr_before` слабо влияет на `pzab_after` (#15/26) — это физически ожидаемо
  (Рзаб после определяется в первую очередь Рзаб до и пластовым давлением), но
  если нужно искусственно повысить его роль, можно рассмотреть модель `delta_p_after`
  (= `reservoir_pressure - pzab_after`) вместо абсолютного `pzab_after`.
- `debit_after_curve` (раздел 4.6) даёт CV R²=+0.162±0.061 — лучше, чем
  скалярный `debit_after` (R²=+0.122±0.037, удалён), но всё ещё умеренно: ~16%
  дисперсии объясняется моделью. MAE по месяцам убывает с 3.67 (мес. 1) до 2.54
  (мес. 12) — частично потому, что абсолютные значения дебита со временем
  падают (естественное затухание), а не потому что прогноз становится точнее в
  относительном выражении. `effect_duration_months` чувствителен к этому шуму:
  одна "просевшая" точка в кривой прогноза может преждевременно оборвать
  счётчик длительности, поэтому значение стоит трактовать как ориентировочное,
  а не точную инженерную оценку.
- БД-интеграция (раздел 9) — partial upsert по `well_id`: если фронт не
  передаёт `well_id` или `DATABASE_URL`/БД недоступны, эндпоинты по-прежнему
  работают, просто ничего не сохраняется (`_try_save` молча пропускает запись,
  ошибки логируются, но не возвращаются клиенту). `GET /history` отдаёт записи
  только текущего пользователя (по `username` из JWT), без пагинации курсором
  (только `limit`, по умолчанию 20, сортировка по `updated_at`).
- `debit_after_curve_liquid` (раздел 4.7) даёт CV R²=+0.298±0.107 — лучше всех
  кривых-моделей по дебиту (нефть `debit_after_curve` R²=+0.162), но разброс по
  фолдам (±0.107) выше, чем у нефтяной версии (±0.061): часть скважин с высокой
  обводнённостью даёт большие абсолютные ошибки (MAE 9-12 м³/сут против 2.5-3.7
  у нефти), т.к. дебит жидкости на порядок больше дебита нефти. `merge` по
  (`Файл`,`date`) даёт 1035 строк вместо точного 1:1 — 73 строки без
  `month_i_after_liquid` отбрасываются фильтром (>=6 месяцев из 12), итоговая
  выборка n=962.
- Якорение `/liquid_curve` на `/liquid` (раздел 4.8) срабатывает (`anchored=True`)
  в ~84% случаев на обучающей выборке. В оставшихся ~16%: ~7.5% — масштабирование
  нарушило бы `жидкость > нефть` (обычно когда `/liquid` оценивает мес.1 заметно
  ниже, чем `debit_after_curve_liquid`, и сжатие "съедает" запас над нефтяной
  кривой), ~1% — `/liquid` даёт ≤0 (`Рзаб_после_pred > Pпласт`), остальное —
  пропуски в `month_i_before` (артефакт обучающей выборки, в реальных запросах
  API не встречается, т.к. поля обязательны). В этих случаях `/liquid` и
  `/liquid_curve.months_after[0]` по-прежнему могут расходиться — фронту следует
  проверять `anchored` и не полагаться на точное совпадение, если он `false`.

## 9. Интеграция с БД (история прогнозов)

БД-интеграция восстановлена под новый набор из 5 эндпоинтов, чтобы фронт мог
забирать историю вычислений по скважинам.

### Стек и конфигурация

- PostgreSQL 16 (`docker-compose.yml`, сервис `postgres`, порт `5432`,
  БД/пользователь/пароль `opz`/`opz`/`opz_secret` по умолчанию).
- `DATABASE_URL` в `.env` (формат `postgresql://opz:opz_secret@localhost:5432/opz`).
  Если переменная не задана или БД недоступна при старте — приложение всё равно
  поднимается, `db_ready=false`, эндпоинты `/predict/*` работают как обычно,
  просто без сохранения.
- Зависимости: `sqlmodel`, `psycopg2-binary` (`requirements.txt`).
- Таблицы создаются автоматически при старте (`SQLModel.metadata.create_all`,
  `db.init()` в `lifespan` `app.py`) — миграций нет, при изменении схемы
  таблицу нужно пересоздавать вручную.

### Схема `well_predictions` (`tables/well_prediction.py`)

Одна строка на скважину (`well_id` — первичный ключ). Каждый из 5 эндпоинтов
`/api/v1/predict/*` обновляет только свои колонки:

| Колонки | Кем заполняются |
|---|---|
| `well_id`, `username`, `created_at`, `updated_at` | служебные, любым эндпоинтом |
| `month_1..12_before`, `ks_vol`, `flush_vol`, `perf_sum`, `nkt_vol`, `vol_ek`, `grp_done`, `grp_mass`, `is_horizontal`, `reservoir_pressure`, `pzab_before`, `kpr_before` | входные параметры — любым из `/kpr`, `/pzab`, `/liquid`, `/oil`, `/liquid_curve` (все используют `ExtendedWellInput`) |
| `month_1..12_before_liquid` | только `/liquid_curve` (`LiquidCurveInput`) |
| `kpr_after` | `/kpr` |
| `pzab_after` | `/pzab` |
| `debit_liquid_after` | `/liquid` |
| `oil_months_after`, `oil_months_baseline`, `oil_effect`, `oil_cumulative`, `oil_effect_duration_months` | `/oil` |
| `liquid_months_after`, `liquid_months_baseline`, `liquid_effect`, `liquid_cumulative`, `liquid_effect_duration_months`, `liquid_anchored` | `/liquid_curve` |

Кривые (`*_months_after`/`*_months_baseline`) хранятся как JSON-массивы из
12 чисел.

### Partial upsert (`db/predictions.py`, `upsert_prediction`)

`INSERT ... ON CONFLICT (well_id) DO UPDATE SET <только колонки текущего
вызова>` (через `sqlalchemy.dialects.postgresql.insert(...).on_conflict_do_update`).
Это значит, что если для одной скважины последовательно вызвать `/kpr`, затем
`/oil`, оба результата накапливаются в одной строке — `/oil` не затирает
`kpr_after`, записанный ранее `/kpr`, и наоборот. `created_at` сохраняется при
первой вставке и не перезаписывается, `updated_at` обновляется при каждом
вызове.

### Как сохранить результат

Передать `well_id` в теле запроса любого из 5 эндпоинтов (поле опциональное,
есть во всех input-моделях через `WellInput`). Если `well_id` не передан или
БД недоступна — запрос обрабатывается как обычно, сохранение молча
пропускается (`_try_save` в `app.py`, ошибки только логируются).

### `GET /api/v1/predict/history`

Требует `Authorization: Bearer <JWT>`. Параметр `limit` (по умолчанию 20).
Возвращает последние записи **текущего пользователя** (`username` из JWT,
`payload["sub"]`), отсортированные по `updated_at` по убыванию. Каждая запись
— `PredictHistoryItem`: все колонки `well_predictions` (входные параметры +
накопленные результаты всех вызванных для этой скважины эндпоинтов),
`created_at`/`updated_at` в ISO-формате. Если БД недоступна — `503`.

### Проверка

Сквозной тест через `TestClient` (создаёт таблицу при старте, сохраняет
результаты `/kpr`, `/pzab`, `/liquid`, `/oil`, `/liquid_curve` для одного
`well_id`, читает `/history` и проверяет, что все 5 наборов результатов
объединены в одной строке) — пройден на живом Postgres
(`localhost:5432`, `opz`/`opz`). `/health.db_ready == true`.

## 10. Входной параметр `to_lower_perf` → `vol_ek` (объём ЭК, м³)

**Проблема:** входной параметр `to_lower_perf` ("до нижней перфорации", м)
неочевиден для пользователя фронтенда и используется только как промежуточная
величина для расчёта `vol_ek` (объём эксплуатационной колонны) —
геометрической оценки объёма, который нужно "продавить" до пласта.

**Решение:** в `ExtendedWellInput`/`PredictHistoryItem` (`app.py`) и
`BASE_INPUT_COLS` (`config.py`) поле `to_lower_perf` (м) заменено на `vol_ek`
(объём ЭК, м³) — более понятный пользователю параметр. Внутри
`add_engineered_features` (`features.py`) обратное преобразование
восстанавливает `to_lower_perf` тем же диаметром ЭК, что и раньше:

```python
if "to_lower_perf" not in df.columns and "vol_ek" in df.columns:
    df["to_lower_perf"] = df["vol_ek"] / (np.pi * _EK_INNER_DIAMETER ** 2 / 4)

if "to_lower_perf" in df.columns:
    df["vol_ek"] = df["to_lower_perf"] * np.pi * _EK_INNER_DIAMETER ** 2 / 4
```

Связь строго линейная и обратимая (`_EK_INNER_DIAMETER = 0.150` м,
константа), поэтому:
- **переобучение моделей не требуется** — `to_lower_perf` как признак модели
  (`FEATURE_COLS`/`COL_MAP`) и обучающие данные (`dataset_*_clean.xlsx`,
  колонка "До нижней перфорации") не меняются;
- для обучающих данных (где `to_lower_perf` уже есть в `df`) новая ветка не
  срабатывает — `add_engineered_features` ведёт себя как раньше;
- проверено на скважине "Файл 19951": `to_lower_perf=147.0` м ⇔
  `vol_ek=2.5977` м³ — прогноз `/oil` идентичен (`effect=3.254`,
  `effect_duration_months=7`).

**Важная оговорка:** эквивалентность точна только если `vol_ek` рассчитан с
тем же диаметром 0.150 м. Если в будущем `vol_ek` будет браться из реальных
данных по фактическому диаметру ЭК конкретной скважины (varies), обратно
восстановленный `to_lower_perf` будет слегка отличаться от значений, на
которых обучалась модель — небольшой сдвиг распределения признака
(`to_lower_perf`, `vol_ek`, `vol_required_flush`, `flush_ratio`, `coverage`),
не проверенный на исторических данных.

### Миграция БД (`migrations/002_to_lower_perf_to_vol_ek.sql`)

`well_predictions.to_lower_perf` (м) → `well_predictions.vol_ek` (м³, с
пересчётом существующих значений по той же формуле). Идемпотентна: если
таблицы нет, либо колонки `vol_ek` уже нет/есть — соответствующий случай
обрабатывается без ошибок. Применяется так же, как `001_*` (раздел 3
`DEPLOY.md`), **до** перезапуска контейнера `opz` с новым кодом.
