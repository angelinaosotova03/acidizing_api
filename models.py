from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


# при ~900 строках / ~33 признаках более глубокие/гибкие деревья (depth=6,
# leaf=5, iter=300 без early stopping) переобучаются: train R²~0.97-0.99,
# но честный GroupKFold R² уходил в минус. Эта конфигурация подобрана по
# GroupKFold-CV (depth=3, leaf=20, l2=1, early stopping) и даёт устойчивый
# положительный CV R² на всех целевых переменных.
_HGBR_PARAMS = dict(
    max_iter=500, learning_rate=0.05, max_depth=3,
    min_samples_leaf=20, l2_regularization=1.0,
    early_stopping=True, n_iter_no_change=20, validation_fraction=0.15,
    random_state=42,
)


def monotonic_constraints(feature_cols: list[str], increasing: set[str]) -> list[int]:
    """Строит `monotonic_cst` для HistGradientBoostingRegressor: +1 для признаков
    из `increasing` (предсказание не должно убывать при росте признака), 0 —
    для остальных (без ограничения)."""
    return [1 if f in increasing else 0 for f in feature_cols]


def build_multioutput_pipeline(monotonic_cst: list[int] | None = None) -> Pipeline:
    params = dict(_HGBR_PARAMS)
    if monotonic_cst is not None:
        params["monotonic_cst"] = monotonic_cst
    est = HistGradientBoostingRegressor(**params)
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  RobustScaler()),
        ("model",   MultiOutputRegressor(est, n_jobs=-1)),
    ])


def build_single_output_pipeline(monotonic_cst: list[int] | None = None) -> Pipeline:
    """Пайплайн для одномерного таргета (например, Кпр_после)."""
    params = dict(_HGBR_PARAMS)
    if monotonic_cst is not None:
        params["monotonic_cst"] = monotonic_cst
    est = HistGradientBoostingRegressor(**params)
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  RobustScaler()),
        ("model",   est),
    ])
