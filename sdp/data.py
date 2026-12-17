"""Завантаження та очищення NASA-датасетів (PROMISE), рівень модулів."""
import os
import urllib.request
import numpy as np
import pandas as pd

BASE_URL = ("https://raw.githubusercontent.com/ApoorvaKrisna/"
            "NASA-promise-dataset-repository/master/{}.csv")
DATASETS = ["kc1", "cm1", "kc2", "pc1", "jm1"]
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def download(force=False):
    os.makedirs(DATA_DIR, exist_ok=True)
    for name in DATASETS:
        path = os.path.join(DATA_DIR, f"{name}.csv")
        if force or not os.path.exists(path):
            urllib.request.urlretrieve(BASE_URL.format(name), path)


def load_one(name, log=None):
    """Повертає (X: DataFrame, y: ndarray). Очищення задокументоване у log."""
    d = pd.read_csv(os.path.join(DATA_DIR, f"{name}.csv"), na_values=["?"])
    d.columns = [c.strip().lower().replace("locodeandcomment", "loccodeandcomment")
                 for c in d.columns]
    label = d.columns[-1]                       # kc2/pc1/jm1 мають різні назви мітки
    y = d[label].astype(str).str.lower().isin(["true", "yes", "1", "y"]).astype(int)
    X = d.drop(columns=[label]).apply(pd.to_numeric, errors="coerce")
    X = X[sorted(X.columns)]                     # однаковий порядок ознак у всіх датасетах
    n0 = len(X)

    # 1) технічний рядок-заглушка (значення 1.1, 1.4, ... у перших стовпцях)
    placeholder = (X["loc"] == 1.1) & (X["v(g)"] == 1.4)
    # 2) пропуски -> медіана стовпця
    n_na = int(X.isna().any(axis=1).sum())
    X = X.fillna(X.median())
    # 3) повні дублікати (ознаки + мітка) — інакше витік між train/test
    full = X.copy()
    full["_y"] = y.values
    dup = full.duplicated().values
    keep = ~(placeholder.values | dup)
    X, y = X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)

    if log is not None:
        log.append({"dataset": name, "rows_raw": n0, "placeholder_rows": int(placeholder.sum()),
                    "rows_with_na_filled": n_na, "duplicates_removed": int(dup.sum()),
                    "rows_clean": len(X), "defect_rate": round(float(y.mean()), 3)})
    return X, y.values


def load_all():
    download()
    log, out = [], {}
    for name in DATASETS:
        out[name] = load_one(name, log)
    cols = [list(v[0].columns) for v in out.values()]
    assert all(c == cols[0] for c in cols), "Набори ознак датасетів не збігаються"
    return out, pd.DataFrame(log)
