"""Обучение и сравнение моделей на одинаковых выборках."""

from dataclasses import dataclass
from hashlib import sha256

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier, GradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, make_scorer,
    mean_absolute_error, r2_score, root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from labs import neighbors_linear, trees
from labs.data import ROOT, SEED


ALGORITHMS = {
    1: "KNN",
    2: "Логистическая / линейная регрессия",
    3: "Решающее дерево",
    4: "Случайный лес",
    5: "Градиентный бустинг",
}
BASELINE = "sklearn: бейзлайн"
IMPROVED = "sklearn: улучшенный"
OWN = "NumPy: бейзлайн"
OWN_IMPROVED = "NumPy: улучшенный"
VARIANTS = [BASELINE, IMPROVED, OWN, OWN_IMPROVED]
RESULTS = ROOT / "results"


@dataclass(frozen=True)
class Experiment:
    baseline: Pipeline
    own: Pipeline
    grid: list[dict]


def _features(columns):
    return ColumnTransformer([("numeric", "passthrough", columns)])


def _config(dataset, lab):
    """Задаёт одинаковые начальные параметры для библиотечной и своей модели."""
    classification = dataset.task == "classification"
    scale = "passthrough"
    if lab == 1:
        library_type = KNeighborsClassifier if classification else KNeighborsRegressor
        own_type = neighbors_linear.KNNClassifier if classification else neighbors_linear.KNNRegressor
        params = {}
    elif lab == 2:
        library_type = LogisticRegression if classification else LinearRegression
        own_type = neighbors_linear.LogisticClassifier if classification else neighbors_linear.LinearRegressor
        params = {"max_iter": 30000} if classification else {}
        scale = StandardScaler() if classification else "passthrough"
    elif lab == 3:
        library_type = DecisionTreeClassifier if classification else DecisionTreeRegressor
        own_type = trees.DecisionTreeClassifier if classification else trees.DecisionTreeRegressor
        params = {"random_state": SEED}
    elif lab == 4:
        library_type = RandomForestClassifier if classification else RandomForestRegressor
        own_type = trees.RandomForestClassifier if classification else trees.RandomForestRegressor
        params = {"n_estimators": 40, "max_features": "sqrt" if classification else 1.0, "random_state": SEED}
    elif lab == 5:
        library_type = GradientBoostingClassifier if classification else GradientBoostingRegressor
        own_type = trees.GradientBoostingClassifier if classification else trees.GradientBoostingRegressor
        params = {"n_estimators": 50, "random_state": SEED}
    else:
        raise ValueError(f"Неизвестный номер лабораторной работы: {lab}")
    return library_type(**params), own_type(**params), scale


def make_experiment(dataset, lab):
    model, own_model, scale = _config(dataset, lab)
    baseline = Pipeline([
        ("features", _features(dataset.basic_features)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", scale),
        ("polynomial", "passthrough"),
        ("model", model),
    ])
    known_features = {"features": [_features(dataset.extended_features)]}
    grid = [{}, known_features]
    if lab == 1:
        scaled = {"scale": [StandardScaler(), RobustScaler()]}
        neighbors = {"model__n_neighbors": [5, 15, 31], "model__weights": ["uniform", "distance"]}
        grid.extend([{**scaled, **neighbors}, {**known_features, **scaled, **neighbors}])
        grid.append({**known_features, "scale": [StandardScaler()], "model__n_neighbors": [15], "model__p": [1]})
    elif lab == 2:
        if dataset.task == "classification":
            regularization = {"model__C": [0.1, 10.0]}
            grid.extend([regularization, {**known_features, **regularization}])
        else:
            interactions = {"polynomial": [PolynomialFeatures(degree=2, include_bias=False)]}
            grid.extend([interactions, {**known_features, **interactions}])
    elif lab == 3:
        constrained = {"model__max_depth": [4, 8, 12], "model__min_samples_leaf": [4, 12]}
        grid.extend([constrained, {**known_features, **constrained}])
    elif lab == 4:
        constrained = {"model__n_estimators": [40, 70], "model__max_depth": [10], "model__min_samples_leaf": [2, 6]}
        grid.extend([constrained, {**known_features, **constrained}])
    else:
        for n_trees, step, depth, min_leaf in ((40, 0.1, 2, 6), (75, 0.05, 2, 6), (65, 0.1, 4, 8)):
            adjusted = {
                "model__n_estimators": [n_trees], "model__learning_rate": [step],
                "model__max_depth": [depth], "model__min_samples_leaf": [min_leaf],
            }
            grid.extend([adjusted, {**known_features, **adjusted}])
    return Experiment(baseline, Pipeline(baseline.steps[:-1] + [("model", own_model)]), grid)


def fit_model(pipeline, dataset):
    with threadpool_limits(limits=1):
        return pipeline.fit(dataset.X_train, dataset.y_train)


def tune(experiment, dataset):
    scorer = (
        make_scorer(f1_score, average="macro", zero_division=0)
        if dataset.task == "classification" else "neg_mean_absolute_error"
    )
    search = GridSearchCV(
        experiment.baseline, experiment.grid, scoring=scorer, cv=dataset.folds, error_score="raise",
    )
    with threadpool_limits(limits=1):
        return search.fit(dataset.X_train, dataset.y_train)


def _configuration(params, dataset):
    parts = []
    for key, value in params.items():
        if key == "features":
            parts.append("логарифмы четырёх признаков" if dataset.task == "classification" else "расходы за прошлые шаги")
        elif key.startswith("model__"):
            parts.append(f"{key.removeprefix('model__')}={value}")
        else:
            parts.append(type(value).__name__)
    return ", ".join(parts) or "базовые настройки"


def validation_table(search, dataset):
    results = search.cv_results_
    classification = dataset.task == "classification"
    metric, sign = ("F1 macro", 1) if classification else ("MAE", -1)
    return pd.DataFrame({
        "Место": results["rank_test_score"],
        "Настройки": [_configuration(params, dataset) for params in results["params"]],
        metric: sign * results["mean_test_score"],
        "Стандартное отклонение": results["std_test_score"],
    }).sort_values("Место", kind="stable", ignore_index=True)


def evaluate(dataset, models):
    """Считает метрики на тесте и возвращает прогнозы для графиков."""
    rows = []
    predictions = {}
    for variant, model in models.items():
        with threadpool_limits(limits=1):
            estimate = model.predict(dataset.X_test)
        target = dataset.y_test
        predictions[variant] = estimate
        if dataset.task == "classification":
            metrics = {
                "F1 macro": f1_score(target, estimate, average="macro", zero_division=0),
                "Balanced accuracy": balanced_accuracy_score(target, estimate),
                "Accuracy": accuracy_score(target, estimate),
            }
        else:
            metrics = {
                "MAE": mean_absolute_error(target, estimate),
                "RMSE": root_mean_squared_error(target, estimate),
                "R²": r2_score(target, estimate),
            }
        rows.append({"Вариант": variant, **metrics})
    return pd.DataFrame(rows).set_index("Вариант"), predictions


def _holdout_signature(dataset):
    columns = dataset.basic_features
    frame = dataset.X_test[columns].assign(target=dataset.y_test)
    fingerprints = pd.util.hash_pandas_object(frame).to_numpy()
    return sha256(fingerprints.tobytes()).hexdigest()


def save_results(lab, datasets, tables):
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for dataset in datasets:
        rows.append(tables[dataset.name].reset_index().assign(
            Датасет=dataset.name, Лабораторная=lab, Алгоритм=ALGORITHMS[lab],
            test_rows=len(dataset.y_test), test_signature=_holdout_signature(dataset),
        ))
    pd.concat(rows, ignore_index=True).to_csv(RESULTS / f"lab_{lab:02d}.csv", index=False)


def load_results():
    paths = [RESULTS / f"lab_{lab:02d}.csv" for lab in ALGORITHMS]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Сначала выполните лабораторные 1–5. Нет результатов: " + ", ".join(missing))
    summary = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    expected = {(lab, variant) for lab in ALGORITHMS for variant in VARIANTS}
    for dataset in ("Kepler", "Sulfur"):
        subset = summary.loc[summary["Датасет"] == dataset]
        labels = subset.set_index(["Лабораторная", "Вариант"]).index
        if subset["test_signature"].nunique() != 1 or labels.has_duplicates or set(labels) != expected:
            raise ValueError(f"Для {dataset} нужны результаты всех пяти работ на одном разбиении.")
    return summary
