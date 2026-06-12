-- Переименование well_predictions.to_lower_perf (м) -> vol_ek (объём ЭК, м³).
--
-- Вход API сменился с "до нижней перфорации" (м) на "объём эксплуатационной
-- колонны" (м³) — см. REPORT.md, раздел 10. Связь линейная и обратимая:
-- vol_ek = to_lower_perf * pi() * 0.150^2 / 4 (диаметр ЭК — константа).
--
-- Действие: переименовать колонку и пересчитать уже сохранённые значения
-- в новые единицы (м³).
--
-- Идемпотентность: если таблицы нет, колонки to_lower_perf нет, либо vol_ek
-- уже существует — скрипт ничего не делает. Можно запускать перед каждым
-- деплоем.
--
-- Запуск: psql "$DATABASE_URL" -f migrations/002_to_lower_perf_to_vol_ek.sql

DO $$
BEGIN
    IF to_regclass('public.well_predictions') IS NULL THEN
        RAISE NOTICE 'well_predictions не существует — миграция не требуется';
        RETURN;
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = 'well_predictions' AND column_name = 'to_lower_perf'
    ) THEN
        RAISE NOTICE 'well_predictions.to_lower_perf отсутствует — миграция не требуется (либо уже выполнена, либо таблица создана с новой схемой)';
        RETURN;
    END IF;

    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = 'well_predictions' AND column_name = 'vol_ek'
    ) THEN
        RAISE NOTICE 'well_predictions.vol_ek уже существует — миграция не требуется';
        RETURN;
    END IF;

    ALTER TABLE well_predictions RENAME COLUMN to_lower_perf TO vol_ek;
    UPDATE well_predictions SET vol_ek = vol_ek * pi() * 0.150^2 / 4 WHERE vol_ek IS NOT NULL;

    RAISE NOTICE 'well_predictions.to_lower_perf переименована в vol_ek, значения пересчитаны в м³';
END $$;
