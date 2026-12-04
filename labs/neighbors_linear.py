"""Ближайшие соседи, логистическая и линейная регрессии на NumPy."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data


class _KNN(BaseEstimator):
    def __init__(self, n_neighbors=5, weights="uniform", p=2):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.p = p

    def fit(self, X, y):
        self.X_, self.y_ = validate_data(self, X, y, dtype=float)
        if not 1 <= self.n_neighbors <= len(self.y_):
            raise ValueError("Число соседей должно быть от одного до размера обучающей выборки.")
        if self.p not in (1, 2) or self.weights not in ("uniform", "distance"):
            raise ValueError("Допустимы p=1 или p=2 и веса uniform или distance.")
        return self

    def _neighbors(self, X):
        check_is_fitted(self, "X_")
        X = validate_data(self, X, reset=False, dtype=float)
        for start in range(0, len(X), 96):
            batch = X[start:start + 96]
            distances = np.zeros((len(batch), len(self.X_)))
            for feature in range(self.n_features_in_):
                delta = batch[:, feature, None] - self.X_[None, :, feature]
                distances += np.abs(delta) if self.p == 1 else delta ** 2
            indices = np.argpartition(distances, self.n_neighbors - 1, axis=1)
            indices = indices[:, :self.n_neighbors]
            if self.weights == "uniform":
                yield indices, np.ones(indices.shape)
                continue
            distances = np.take_along_axis(distances, indices, axis=1)
            if self.p == 2:
                distances = np.sqrt(distances)
            zero = distances == 0
            weights = np.divide(1, distances, out=np.zeros_like(distances), where=~zero)
            # При точном совпадении учитываем только соседей на нулевом расстоянии.
            weights = np.where(zero.any(axis=1, keepdims=True), zero, weights)
            yield indices, weights


class KNNClassifier(ClassifierMixin, _KNN):
    def fit(self, X, y):
        super().fit(X, y)
        self.classes_, self.encoded_ = np.unique(self.y_, return_inverse=True)
        return self

    def predict_proba(self, X):
        batches = []
        for indices, weights in self._neighbors(X):
            neighbors = self.encoded_[indices]
            probabilities = np.empty((len(indices), len(self.classes_)))
            for label in range(len(self.classes_)):
                votes = neighbors == label
                probabilities[:, label] = np.average(votes, axis=1, weights=weights)
            batches.append(probabilities)
        return np.concatenate(batches)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]


class KNNRegressor(RegressorMixin, _KNN):
    def predict(self, X):
        batches = []
        for indices, weights in self._neighbors(X):
            batches.append(np.average(self.y_[indices], axis=1, weights=weights))
        return np.concatenate(batches)


def sigmoid(scores):
    return np.exp(-np.logaddexp(0, -scores))


class LogisticClassifier(ClassifierMixin, BaseEstimator):
    """Логистическая регрессия для двух классов с L2-регуляризацией."""

    def __init__(self, C=1.0, max_iter=30000, tol=1e-6):
        self.C = C
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=float)
        self.classes_, target = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2 or self.C <= 0:
            raise ValueError("Нужны два класса и положительное значение C.")
        # Столбец единиц нужен для свободного члена модели.
        n = len(X)
        design = np.column_stack((np.ones(n), X))
        coefficients = np.zeros(design.shape[1])
        penalty = 1 / (self.C * n)
        # У сигмоиды максимальная производная равна 1/4. Это даёт шаг для спуска.
        step = 1 / (np.linalg.norm(design, ord=2)**2 / (4 * n) + penalty)
        for _ in range(self.max_iter):
            probabilities = sigmoid(design @ coefficients)
            gradient = design.T @ (probabilities - target) / n
            gradient[1:] += penalty * coefficients[1:]
            if np.max(np.abs(gradient)) <= self.tol:
                break
            coefficients -= step * gradient
        self.intercept_, self.coef_ = coefficients[0], coefficients[1:]
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "coef_")
        X = validate_data(self, X, reset=False, dtype=float)
        prob = sigmoid(X @ self.coef_ + self.intercept_)
        return np.column_stack((1 - prob, prob))

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]


class LinearRegressor(RegressorMixin, BaseEstimator):
    """Линейная регрессия методом наименьших квадратов."""

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=float, y_numeric=True)
        X_mean = X.mean(axis=0)
        y_mean = y.mean()
        centered = X - X_mean
        # В формуле МНК делим только на достаточно большие сингулярные числа.
        left, singular, right = np.linalg.svd(centered, full_matrices=False)
        keep = singular > np.finfo(float).eps * max(centered.shape) * singular[0]
        self.coef_ = right[keep].T @ ((left[:, keep].T @ (y - y_mean)) / singular[keep])
        self.intercept_ = y_mean - X_mean @ self.coef_
        return self

    def predict(self, X):
        check_is_fitted(self, "coef_")
        X = validate_data(self, X, reset=False, dtype=float)
        return X @ self.coef_ + self.intercept_
