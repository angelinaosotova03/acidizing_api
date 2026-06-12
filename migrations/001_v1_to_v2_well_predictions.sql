-- Переход со старой схемы well_predictions (v1) на новую (v2).
--
-- v1 (tables/well_prediction.py до этой итерации): month_1_after..month_12_after,
-- effect, cumulative — NOT NULL скаляры; нет kpr_after/pzab_after/oil_*/liquid_*,
-- нет reservoir_pressure/pzab_before/kpr_before/month_*_before_liquid.
--
-- v2 (tables/well_prediction.py): partial upsert по well_id, все output-колонки
-- nullable, прогнозы кривых (oil_months_after, liquid_months_after и т.д.) —
-- JSON-массивы.
--
-- Действие: если найдена СТАРАЯ схема — переименовать таблицу в архив
-- (well_predictions_legacy_<YYYYMMDD>), данные не удаляются. Новую таблицу с
-- правильной схемой создаст приложение само при старте
-- (SQLModel.metadata.create_all() в app.py:lifespan).
--
-- Идемпотентность: если таблицы нет или она уже в новой схеме (есть kpr_after)
-- — скрипт ничего не делает. Можно запускать перед каждым деплоем.
--
-- Запуск: psql "$DATABASE_URL" -f migrations/001_v1_to_v2_well_predictions.sql

DO $$
DECLARE
    has_old_schema boolean;
    legacy_name    text;
BEGIN
    IF to_regclass('public.well_predictions') IS NULL THEN
        RAISE NOTICE 'well_predictions не существует — миграция не требуется, таблицу создаст приложение при старте';
        RETURN;
    END IF;

    -- признак старой (v1) схемы: есть NOT NULL "effect"/"cumulative", но нет "kpr_after"
    SELECT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = 'well_predictions' AND column_name = 'effect'
    ) AND NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = 'well_predictions' AND column_name = 'kpr_after'
    ) INTO has_old_schema;

    IF NOT has_old_schema THEN
        RAISE NOTICE 'well_predictions уже в новой схеме (v2) — миграция не требуется';
        RETURN;
    END IF;

    legacy_name := 'well_predictions_legacy_' || to_char(now(), 'YYYYMMDD');

    EXECUTE format('ALTER TABLE well_predictions RENAME TO %I', legacy_name);

    -- ALTER TABLE RENAME не переименовывает индексы/constraint'ы — без этого
    -- имена "well_predictions_pkey" и "ix_well_predictions_username" остаются
    -- занятыми архивной таблицей, и create_all() для новой well_predictions
    -- падает с DuplicateTable. Архивной таблице PK/индекс для чтения не нужны.
    EXECUTE format('ALTER TABLE %I DROP CONSTRAINT IF EXISTS well_predictions_pkey', legacy_name);
    EXECUTE 'DROP INDEX IF EXISTS ix_well_predictions_username';

    RAISE NOTICE 'well_predictions (v1) переименована в % — новую таблицу создаст приложение при старте', legacy_name;
END $$;
