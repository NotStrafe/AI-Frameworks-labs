"""Загрузка данных и разбиение на обучение и тест."""

from dataclasses import dataclass
from hashlib import md5
from io import BytesIO
from pathlib import Path
import ssl
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import certifi
import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.model_selection import StratifiedGroupKFold, TimeSeriesSplit


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEED = 42
KEPLER_URL = "https://www.kaggle.com/api/v1/datasets/download/nasa/kepler-exoplanet-search-results"
SULFUR_URL = "https://zenodo.org/records/8322236/files/sulfur.arff"
SULFUR_MD5 = "2dcfef1ab9993feda26039590ada2bec"
KEPLER_FEATURES = [
    "koi_period", "koi_duration", "koi_depth", "koi_impact", "koi_model_snr",
    "koi_steff", "koi_slogg", "koi_srad", "koi_kepmag",
]
LABELS = {"FALSE POSITIVE": 0, "CONFIRMED": 1}
SULFUR_FEATURES = ["a1", "a2", "a3", "a4", "a5"]
SULFUR_LAGS = (1, 3)


@dataclass(frozen=True)
class Dataset:
    name: str
    task: str
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    basic_features: list[str]
    extended_features: list[str]
    folds: tuple
    split_description: str


def _download(url):
    context = ssl.create_default_context(cafile=certifi.where())
    with urlopen(url, timeout=30, context=context) as response:
        return response.read()


def _write_atomically(path, content):
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def download_data():
    """Скачивает таблицу Kepler и копию файла Sulfur с Zenodo."""
    DATA.mkdir(exist_ok=True)
    kepler = DATA / "cumulative.csv"
    if not kepler.exists():
        with ZipFile(BytesIO(_download(KEPLER_URL))) as archive:
            _write_atomically(kepler, archive.read("cumulative.csv"))
    sulfur = DATA / "sulfur.arff"
    if not sulfur.exists():
        content = _download(SULFUR_URL)
        if md5(content, usedforsecurity=False).hexdigest() != SULFUR_MD5:
            raise ValueError("Контрольная сумма sulfur.arff отличается от опубликованной OpenML.")
        _write_atomically(sulfur, content)
    return kepler, sulfur


def load_kepler():
    columns = ["kepid", "koi_disposition", *KEPLER_FEATURES]
    frame = pd.read_csv(DATA / "cumulative.csv", usecols=columns)
    frame = frame.loc[frame["koi_disposition"].isin(LABELS)].copy()
    y = frame["koi_disposition"].map(LABELS).astype(int).rename("koi_disposition")
    groups = frame["kepid"]
    # Логарифм сжимает большие значения. Пропуски заполняем при обучении модели.
    log_columns = ["koi_period", "koi_duration", "koi_depth", "koi_model_snr"]
    extended = [f"log_{column}" if column in log_columns else column for column in KEPLER_FEATURES]
    X = frame[KEPLER_FEATURES].copy()
    for column in log_columns:
        X[f"log_{column}"] = np.log1p(X[column].where(X[column] >= 0))

    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train, test = next(outer.split(X, y, groups))
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    folds = tuple(inner.split(X.iloc[train], y.iloc[train], groups.iloc[train]))
    return Dataset(
        "Kepler", "classification", X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test],
        KEPLER_FEATURES, extended, folds,
        "Стратифицированное разбиение по звёздам (kepid), около 80/20",
    )


def load_sulfur():
    records, _ = arff.loadarff(DATA / "sulfur.arff")
    frame = pd.DataFrame(records)
    X = frame[SULFUR_FEATURES].copy()
    for lag in SULFUR_LAGS:
        for column in SULFUR_FEATURES:
            X[f"{column}_lag{lag}"] = X[column].shift(lag)
    y = frame["y1"]
    # Первые три строки пропускаем, потому что для них ещё нет полной истории.
    gap = max(SULFUR_LAGS)
    split = int(len(X) * 0.8)
    X_train, X_test = X.iloc[gap:split - gap], X.iloc[split:]
    y_train, y_test = y.iloc[gap:split - gap], y.iloc[split:]
    folds = tuple(TimeSeriesSplit(n_splits=3, gap=gap).split(X_train))
    return Dataset(
        "Sulfur", "regression", X_train, X_test, y_train, y_test, SULFUR_FEATURES,
        X.columns.tolist(), folds, "Хронологическое разбиение 80/20, зазор 3 строки",
    )


if __name__ == "__main__":
    for path in download_data():
        print(path.relative_to(ROOT))
