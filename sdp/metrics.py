"""Метрики класифікації та effort-aware метрики."""
import numpy as np
from sklearn.metrics import (f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)


def g_mean(y, pred):
    tp = ((y == 1) & (pred == 1)).sum()
    fn = ((y == 1) & (pred == 0)).sum()
    tn = ((y == 0) & (pred == 0)).sum()
    fp = ((y == 0) & (pred == 1)).sum()
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    return float(np.sqrt(tpr * tnr))


def recall_top_modules(y, score, frac=0.2):
    """Частка дефектних модулів серед 20 % модулів з найвищим ризиком."""
    k = max(1, int(round(frac * len(y))))
    idx = np.argsort(-score, kind="stable")[:k]
    return float(y[idx].sum() / max(y.sum(), 1))


def recall_at_effort(y, score, loc, frac=0.2):
    """Effort-aware: частка дефектів, знайдених при перевірці 20 % рядків коду.
    Модулі ранжуються за щільністю ризику score/loc (дешевші спочатку)."""
    loc = np.maximum(np.asarray(loc, dtype=float), 1.0)
    order = np.argsort(-(score / loc), kind="stable")
    cum = np.cumsum(loc[order])
    n = int(np.searchsorted(cum, frac * loc.sum(), side="right"))
    n = max(n, 1)
    return float(y[order[:n]].sum() / max(y.sum(), 1))


def all_metrics(y, proba, loc, thr=0.5):
    pred = (proba >= thr).astype(int)
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "AUC": roc_auc_score(y, proba) if len(np.unique(y)) > 1 else np.nan,
        "MCC": matthews_corrcoef(y, pred),
        "G-mean": g_mean(y, pred),
        "top20_modules": recall_top_modules(y, proba),
        "top20_effort": recall_at_effort(y, proba, loc),
    }


def recall_at_effort_by_key(y, score, loc, frac=0.2):
    """Effort-aware: модулі впорядковано за score (більше = раніше) БЕЗ ділення на loc;
    перевіряємо модулі, доки не вичерпано 20 % рядків коду."""
    loc = np.maximum(np.asarray(loc, dtype=float), 1.0)
    order = np.argsort(-np.asarray(score), kind="stable")
    cum = np.cumsum(loc[order])
    n = max(int(np.searchsorted(cum, frac * loc.sum(), side="right")), 1)
    return float(y[order[:n]].sum() / max(y.sum(), 1))


def baseline_all_defective(y, loc, rng):
    """B0: усі модулі дефектні; ранжування для top-20 справді випадкове."""
    proba = np.ones(len(y))
    m = all_metrics(y, proba, loc)
    m["AUC"] = 0.5
    rand = rng.random(len(y))
    m["top20_modules"] = recall_top_modules(y, rand)
    m["top20_effort"] = recall_at_effort_by_key(y, rand, loc)
    return m


def heuristic_metrics(y, score, loc):
    """Альтернативні підходи без навчання: лише ранжувальні метрики."""
    return {"AUC": roc_auc_score(y, score) if len(np.unique(y)) > 1 else np.nan,
            "top20_modules": recall_top_modules(y, score),
            "top20_effort": recall_at_effort_by_key(y, score, loc)}
