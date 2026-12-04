"""Дерево решений, случайный лес и градиентный бустинг на NumPy."""

from dataclasses import dataclass
from math import sqrt

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from labs.neighbors_linear import sigmoid


@dataclass
class _Node:
    value: np.ndarray | float
    feature: int = -1
    threshold: float = 0.0
    left: int = -1
    right: int = -1


class _CART(BaseEstimator):
    def __init__(self, max_depth=None, min_samples_leaf=1, max_features=None, random_state=42):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def _fit(self, X, targets, classification):
        self.nodes_ = []
        self._grow(X, targets, np.arange(len(X)), 0, classification, np.random.default_rng(self.random_state))
        return self

    def _grow(self, X, targets, rows, depth, classification, rng):
        local_y = targets[rows]
        value = local_y.mean(axis=0)
        node_index = len(self.nodes_)
        node = _Node(value=value)
        self.nodes_.append(node)
        if self.max_depth is not None and depth >= self.max_depth:
            return node_index
        if len(rows) < 2 * self.min_samples_leaf or np.all(local_y == local_y[0]):
            return node_index
        split = self._find_split(X, rows, local_y, classification, rng)
        if split is None:
            return node_index
        node.feature, node.threshold = split
        goes_left = X[rows, node.feature] <= node.threshold
        node.left = self._grow(X, targets, rows[goes_left], depth + 1, classification, rng)
        node.right = self._grow(X, targets, rows[~goes_left], depth + 1, classification, rng)
        return node_index

    def _find_split(self, X, rows, local_y, classification, rng):
        n_rows, n_features = len(rows), X.shape[1]
        n_sampled = n_features
        if self.max_features == "sqrt":
            n_sampled = max(1, int(sqrt(n_features)))
        elif isinstance(self.max_features, float):
            n_sampled = max(1, int(self.max_features * n_features))
        features = range(n_features)
        if n_sampled < n_features:
            features = rng.choice(n_features, n_sampled, replace=False)
        centered = local_y if classification else local_y - local_y.mean()
        totals = centered.sum(axis=0)
        parent_score = np.sum(totals**2) / n_rows
        best_gain, best_split = 1e-14, None

        for feature in features:
            values = X[rows, feature]
            order = np.argsort(values, kind="stable")
            ordered = values[order]
            # Порог можно поставить только между разными значениями признака.
            cuts = np.flatnonzero(ordered[:-1] < ordered[1:]) + 1
            cuts = cuts[(cuts >= self.min_samples_leaf) & (cuts <= n_rows - self.min_samples_leaf)]
            if not len(cuts):
                continue
            left = np.cumsum(centered[order], axis=0)[cuts - 1]
            right = totals - left
            left_squared = np.sum(left**2, axis=1) if classification else left**2
            right_squared = np.sum(right**2, axis=1) if classification else right**2
            # Чем больше выигрыш, тем сильнее разбиение уменьшает неоднородность в узле.
            gains = left_squared / cuts + right_squared / (n_rows - cuts) - parent_score
            best = int(gains.argmax())
            if gains[best] > best_gain:
                cut = cuts[best]
                lower, upper = ordered[cut - 1], ordered[cut]
                threshold = lower / 2 + upper / 2
                best_gain = gains[best]
                best_split = (feature, threshold if threshold < upper else lower)
        return best_split

    def apply(self, X):
        check_is_fitted(self, "nodes_")
        X = validate_data(self, X, reset=False, dtype=float)
        leaves = np.empty(len(X), dtype=int)
        pending = [(0, np.arange(len(X)))]
        while pending:
            index, rows = pending.pop()
            if not len(rows):
                continue
            node = self.nodes_[index]
            if node.feature == -1:
                leaves[rows] = index
                continue
            goes_left = X[rows, node.feature] <= node.threshold
            pending.extend(((node.left, rows[goes_left]), (node.right, rows[~goes_left])))
        return leaves

    def _values(self, X):
        leaves = self.apply(X)
        return np.asarray([node.value for node in self.nodes_])[leaves]


class DecisionTreeClassifier(ClassifierMixin, _CART):
    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=float)
        self.classes_, labels = np.unique(y, return_inverse=True)
        return self._fit(X, np.eye(len(self.classes_))[labels], classification=True)

    def predict_proba(self, X):
        return self._values(X)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class DecisionTreeRegressor(RegressorMixin, _CART):
    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=float, y_numeric=True)
        return self._fit(X, y, classification=False)

    def predict(self, X):
        return self._values(X)


class _Forest(BaseEstimator):
    def __init__(
        self, n_estimators=40, max_depth=None, min_samples_leaf=1,
        max_features="sqrt", random_state=42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def _fit(self, X, y, tree_type):
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        for _ in range(self.n_estimators):
            rows = rng.integers(len(X), size=len(X))
            tree = tree_type(
                max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features, random_state=int(rng.integers(2**32)),
            )
            self.trees_.append(tree.fit(X[rows], y[rows]))
        return self


class RandomForestClassifier(ClassifierMixin, _Forest):
    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=float)
        self.classes_ = np.unique(y)
        return self._fit(X, y, DecisionTreeClassifier)

    def predict_proba(self, X):
        check_is_fitted(self, "trees_")
        X = validate_data(self, X, reset=False, dtype=float)
        probabilities = np.zeros((len(X), len(self.classes_)))
        for tree in self.trees_:
            columns = np.searchsorted(self.classes_, tree.classes_)
            probabilities[:, columns] += tree.predict_proba(X)
        return probabilities / len(self.trees_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class RandomForestRegressor(RegressorMixin, _Forest):
    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=float, y_numeric=True)
        return self._fit(X, y, DecisionTreeRegressor)

    def predict(self, X):
        check_is_fitted(self, "trees_")
        X = validate_data(self, X, reset=False, dtype=float)
        return np.mean([tree.predict(X) for tree in self.trees_], axis=0)


class _Boosting(BaseEstimator):
    def __init__(
        self, n_estimators=50, learning_rate=0.1, max_depth=3,
        min_samples_leaf=1, random_state=42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def _fit(self, X, y, classification):
        prior = y.mean()
        self.initial_ = np.log(prior / (1 - prior)) if classification else prior
        scores = np.full(len(X), self.initial_)
        self.trees_ = []
        for _ in range(self.n_estimators):
            fitted = sigmoid(scores) if classification else scores
            residuals = y - fitted
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                random_state=self.random_state,
            ).fit(X, residuals)
            if classification:
                # Уточняем поправку в каждом листе по ошибкам и вероятностям объектов.
                leaves = tree.apply(X)
                size = len(tree.nodes_)
                sums = np.bincount(leaves, weights=residuals, minlength=size)
                curvature = np.bincount(leaves, weights=fitted * (1 - fitted), minlength=size)
                for leaf in np.unique(leaves):
                    tree.nodes_[leaf].value = sums[leaf] / max(curvature[leaf], 1e-12)
            scores += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
        return self

    def _scores(self, X):
        check_is_fitted(self, "trees_")
        X = validate_data(self, X, reset=False, dtype=float)
        scores = np.full(len(X), self.initial_)
        for tree in self.trees_:
            scores += self.learning_rate * tree.predict(X)
        return scores


class GradientBoostingClassifier(ClassifierMixin, _Boosting):
    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=float)
        self.classes_, labels = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("Для этой модели нужны два класса.")
        return self._fit(X, labels, classification=True)

    def predict_proba(self, X):
        prob = sigmoid(self._scores(X))
        return np.column_stack((1 - prob, prob))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class GradientBoostingRegressor(RegressorMixin, _Boosting):
    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=float, y_numeric=True)
        return self._fit(X, y, classification=False)

    def predict(self, X):
        return self._scores(X)
