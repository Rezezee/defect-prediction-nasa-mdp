"""Запуск: python run_experiments.py [--repeats 3] [--seeds 3]

Сценарії:
  within  — повторна стратифікована 5-кратна крос-валідація всередині датасету;
  cross   — leave-one-dataset-out: навчання на чотирьох NASA-датасетах, тест на п'ятому.
Результати: results/within_folds.csv, results/cross_runs.csv, results/data_cleaning.csv
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from sdp.data import DATASETS, load_all
from sdp.metrics import all_metrics, baseline_all_defective, heuristic_metrics
from sdp.models import build_models

warnings.filterwarnings("ignore")
OUT = os.path.join(os.path.dirname(__file__), "results")


def heuristics(X, rng):
    """H1: випадковий порядок; H2: малі модулі першими (ManualUp); H3: за цикломатичною складністю."""
    loc = X["loc"].values
    return {"H1_random": rng.random(len(X)),
            "H2_small_first": -loc.astype(float),
            "H3_complexity": X["v(g)"].values.astype(float)}


def run_within(data, repeats):
    rows = []
    for name, (X, y) in data.items():
        Xv = X.values
        loc = X["loc"].values
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=42)
        for i, (tr, te) in enumerate(cv.split(Xv, y)):
            rng = np.random.default_rng(i)
            rows.append({"scenario": "within", "dataset": name, "fold": i,
                         "model": "B0_all_defective",
                         **baseline_all_defective(y[te], loc[te], rng)})
            for hname, sc in heuristics(X.iloc[te], rng).items():
                rows.append({"scenario": "within", "dataset": name, "fold": i,
                             "model": hname, **heuristic_metrics(y[te], sc, loc[te])})
            for mname, model in build_models(seed=i).items():
                model.fit(Xv[tr], y[tr])
                proba = model.predict_proba(Xv[te])[:, 1]
                rows.append({"scenario": "within", "dataset": name, "fold": i,
                             "model": mname, **all_metrics(y[te], proba, loc[te])})
        print(f"within {name} done", flush=True)
    return pd.DataFrame(rows)


def run_cross(data, seeds):
    rows = []
    for target in DATASETS:
        sources = [d for d in DATASETS if d != target]
        Xtr = pd.concat([data[s][0] for s in sources]).values
        ytr = np.concatenate([data[s][1] for s in sources])
        Xte, yte = data[target][0].values, data[target][1]
        loc = data[target][0]["loc"].values
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            rows.append({"scenario": "cross", "dataset": target, "fold": seed,
                         "model": "B0_all_defective",
                         **baseline_all_defective(yte, loc, rng)})
            for hname, sc in heuristics(data[target][0], rng).items():
                rows.append({"scenario": "cross", "dataset": target, "fold": seed,
                             "model": hname, **heuristic_metrics(yte, sc, loc)})
            for mname, model in build_models(seed=seed).items():
                model.fit(Xtr, ytr)
                proba = model.predict_proba(Xte)[:, 1]
                rows.append({"scenario": "cross", "dataset": target, "fold": seed,
                             "model": mname, **all_metrics(yte, proba, loc)})
        print(f"cross target={target} done", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    data, log = load_all()
    log.to_csv(os.path.join(OUT, "data_cleaning.csv"), index=False)
    print(log.to_string(index=False), flush=True)
    run_within(data, a.repeats).to_csv(os.path.join(OUT, "within_folds.csv"), index=False)
    run_cross(data, a.seeds).to_csv(os.path.join(OUT, "cross_runs.csv"), index=False)
    print(f"Готово за {time.time() - t0:.0f} с")
