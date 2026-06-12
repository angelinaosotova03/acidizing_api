# Руководство по деплою обновления (v2.0)

Деплой переводит прод с предыдущей версии (эндпоинты `/predict`,
`/predict/batch`, `/predict/baseline`, `/predict/history`, модели
`months_delta`/`effect`/`cumulative`/`relative_effect`/`months_after`/
скалярный `debit_after`, старая таблица `well_predictions`) на новую версию
(5 эндпоинтов `/api/v1/predict/{kpr,pzab,liquid,oil,liquid_curve}`, 4 модели
`kpr`/`pzab_after`/`debit_after_curve`/`debit_after_curve_liquid`, новая
таблица `well_predictions`, `GET /api/v1/predict/history`). Подробное
описание API — `REPORT.md`.

## 1. Breaking changes — сообщить фронтенду заранее

- Удалены: `POST /api/v1/predict`, `/predict/batch`, `/predict/baseline`,
  `GET /api/v1/predict/history` (старая) — теперь вернут `404`.
- Новые: `POST /api/v1/predict/{kpr,pzab,liquid,oil,liquid_curve}`,
  `GET /api/v1/predict/history` (новая, другой формат ответа).
- `/health` — новые поля `oil_model_loaded`, `kpr_model_loaded`,
  `pzab_model_loaded`, `liquid_curve_model_loaded`, `db_ready`; старых полей
  для удалённых моделей больше нет.
- Формат запроса изменился: вместо одной модели входа теперь
  `ExtendedWellInput`/`LiquidCurveInput` (добавлены `reservoir_pressure`,
  `pzab_before`, `kpr_before`, опционально `month_N_before_liquid`,
  опционально `well_id`).
- Поле `to_lower_perf` (м, "до нижней перфорации") переименовано в `vol_ek`
  (м³, "объём эксплуатационной колонны") во всех 5 эндпоинтах и в
  `GET /api/v1/predict/history` (см. REPORT.md, раздел 10).

## 2. Артефакты для деплоя

Код — обновить рабочую копию на проде (`git pull`), затем пересобрать образ
API:
`app.py`, `auth.py`, `config.py`, `data.py`, `features.py`, `models.py`,
`predict.py`, `train.py`, `db/`, `tables/`, `requirements.txt`, `Dockerfile`,
`migrations/001_v1_to_v2_well_predictions.sql`.

```bash
docker compose build api
```
(имя сервиса API в `docker-compose.yml` — `api`; поменять команды ниже на
актуальное имя, если на проде используется другое, например `opz_api`).

`requirements.txt` уже содержит всё необходимое (`psycopg2-binary`,
`sqlmodel`, `python-dotenv`) — никаких новых пакетов добавлять не нужно,
они подтянутся при `docker compose build`.

Модели (`models/`) — должны присутствовать на хосте и быть видны контейнеру
через bind mount (секция `volumes` сервиса `api` в `docker-compose.yml`,
напр. `./models:/app/models`, см. также комментарий в `Dockerfile`):
- `model_kpr_latest.pkl`
- `model_pzab_after_latest.pkl`
- `model_debit_after_curve_latest.pkl`
- `model_debit_after_curve_liquid_latest.pkl`

(плюс версионные файлы `model_*_<timestamp>.pkl`, если используются для
отката). Старые `.pkl` для удалённых моделей можно не копировать — они
больше не загружаются, но и не мешают, если случайно остались. Поскольку
`models/` — это bind mount, пересборка образа для новых `.pkl` не нужна:
достаточно положить файлы на хост и перезапустить контейнер (раздел 4).

Конфигурация на сервере (не в git, `.gitignore`):
- `.env` — должен содержать `DATABASE_URL` и `JWT_SECRET` (см. `.env.example`).
  **Не выводить и не логировать значения** — особенно `JWT_SECRET`. Если
  Postgres работает в соседнем контейнере той же compose-сети, host в
  `DATABASE_URL` должен быть именем сервиса (`postgres`), а не `localhost`.
- `docker-compose.yml` — сервисы `postgres` и `api`.

## 3. Миграция БД — `well_predictions`

`SQLModel.metadata.create_all()` (вызывается при старте в `lifespan`)
**создаёт таблицу, только если её ещё нет** — он не меняет схему уже
существующей таблицы. Поэтому если на проде уже есть `well_predictions` со
**старой** схемой, новый код упадёт при первой записи (`UndefinedColumn`,
как было воспроизведено локально). Порядок действий — **до** запуска новой
версии приложения.

### 3.1 Применить скрипты миграции

Все скрипты в `migrations/` идемпотентны — безопасно запускать перед каждым
деплоем по очереди (по номеру), повторный запуск ничего не ломает:

- **`001_v1_to_v2_well_predictions.sql`**:
  - если таблицы `well_predictions` нет — ничего не делает (новая версия
    создаст её сама при старте с правильной схемой);
  - если уже новая схема (есть колонка `kpr_after`) — ничего не делает;
  - если старая схема (есть `effect`/`cumulative`, нет `kpr_after`) —
    переименовывает `well_predictions` → `well_predictions_legacy_<YYYYMMDD>`
    (данные не удаляются, новая версия создаст свежую `well_predictions` при
    старте).
- **`002_to_lower_perf_to_vol_ek.sql`**: переименовывает
  `well_predictions.to_lower_perf` (м) → `vol_ek` (м³) и пересчитывает уже
  сохранённые значения (раздел 10 `REPORT.md`). Если колонки `to_lower_perf`
  нет (новая таблица создана `create_all()` уже с `vol_ek`, либо миграция уже
  выполнена) — ничего не делает.

Если Postgres поднят как сервис `postgres` в `docker-compose.yml`:
```bash
docker compose exec -T postgres psql -U opz -d opz < migrations/001_v1_to_v2_well_predictions.sql
docker compose exec -T postgres psql -U opz -d opz < migrations/002_to_lower_perf_to_vol_ek.sql
```

Если используется внешний managed Postgres (не в docker-compose):
```bash
psql "$DATABASE_URL" -f migrations/001_v1_to_v2_well_predictions.sql
psql "$DATABASE_URL" -f migrations/002_to_lower_perf_to_vol_ek.sql
```

В выводе будет `NOTICE` с описанием того, что сделал каждый скрипт (или что
миграция не требовалась).

### 3.2 Сверка новой схемы (для справки)

Полный список колонок — `tables/well_prediction.py`. Ключевые отличия от
старой схемы: PK `well_id` (было и раньше), `username`, входные параметры
(`month_1..12_before`, `ks_vol`, ..., `reservoir_pressure`, `pzab_before`,
`kpr_before`, опционально `month_1..12_before_liquid`), и результаты
`kpr_after`, `pzab_after`, `debit_liquid_after`, `oil_months_after` (JSON),
`oil_months_baseline` (JSON), `oil_effect`, `oil_cumulative`,
`oil_effect_duration_months`, `liquid_months_after`/`liquid_months_baseline`
(JSON), `liquid_effect`, `liquid_cumulative`,
`liquid_effect_duration_months`, `liquid_anchored`. Все output-колонки
nullable — partial upsert (раздел 9 `REPORT.md`).

## 4. Порядок деплоя

1. **Бэкап БД** (на всякий случай, даже если миграция — просто переименование):
   ```bash
   docker compose exec -T postgres pg_dump -U opz -d opz > backup_pre_v2_$(date +%Y%m%d).sql
   ```
   (для внешнего managed Postgres: `pg_dump "$DATABASE_URL" -f backup_pre_v2_$(date +%Y%m%d).sql`).
2. Обновить код: `git pull` в рабочей директории на проде.
3. Проверить `.env` — есть `DATABASE_URL`, `JWT_SECRET` (создать/обновить из
   `.env.example`, если файла ещё нет).
4. Убедиться, что Postgres поднят: `docker compose up -d postgres`. Если
   используется внешний managed Postgres — убедиться, что он доступен по
   `DATABASE_URL` (`psql "$DATABASE_URL" -c '\conninfo'`).
5. **Выполнить раздел 3** (миграция схемы `well_predictions`) — до
   пересборки/перезапуска контейнера API.
6. Скопировать обновлённые `.pkl`-модели (раздел 2) в `models/` на хосте —
   эта папка смонтирована в контейнер API.
7. Пересобрать образ и перезапустить контейнер API:
   ```bash
   docker compose build api
   docker compose up -d api
   ```
8. Проверить, что контейнер поднялся и не падает в restart-loop:
   ```bash
   docker compose ps
   docker compose logs -f api
   ```

## 5. Проверка после деплоя

```bash
curl -s http://localhost:8000/health | python3 -m json.tool
```
Ожидается:
```json
{
  "status": "ok",
  "oil_model_loaded": true,
  "kpr_model_loaded": true,
  "pzab_model_loaded": true,
  "liquid_curve_model_loaded": true,
  "db_ready": true
}
```
Если `db_ready: false` — проверить логи (`docker compose logs -f api`) на
ошибку подключения к БД (`ошибка подключения к БД: ...`); приложение при этом
продолжает работать, но без истории.

Smoke-test (с валидным JWT, не печатать сам токен/`JWT_SECRET` в общий лог):
```bash
curl -s -X POST http://localhost:8000/api/v1/predict/kpr \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"well_id":"SMOKE-TEST", "month_1_before":4.03, ..., "kpr_before":0.23}'

curl -s "http://localhost:8000/api/v1/predict/history?limit=1" \
  -H "Authorization: Bearer $TOKEN" | python3 -m json.tool
```
Убедиться, что запись `SMOKE-TEST` появилась в истории с полем `kpr_after`.
После проверки можно удалить тестовую строку:
```bash
docker compose exec -T postgres psql -U opz -d opz -c "DELETE FROM well_predictions WHERE well_id='SMOKE-TEST';"
```

Также проверить старые эндпоинты действительно убраны:
```bash
curl -s -o /dev/null -w "%{http_code}\n" -X POST http://localhost:8000/api/v1/predict
# ожидается 404
```

## 6. Откат (rollback)

1. Откатить код на предыдущую версию: `git checkout <previous-ref>`.
2. Пересобрать образ и перезапустить контейнер со старой версией:
   ```bash
   docker compose build api
   docker compose up -d api
   ```
3. Если в разделе 3 таблица была переименована
   (`well_predictions_legacy_<дата>`) и новая `well_predictions` уже была
   создана и используется — переименовать обратно через контейнер Postgres:
   ```bash
   docker compose exec -T postgres psql -U opz -d opz -c "ALTER TABLE well_predictions RENAME TO well_predictions_v2_$(date +%Y%m%d);"
   docker compose exec -T postgres psql -U opz -d opz -c "ALTER TABLE well_predictions_legacy_<дата> RENAME TO well_predictions;"
   ```
4. Сообщить фронтенду об откате (старые эндпоинты снова доступны, новые —
   нет).
