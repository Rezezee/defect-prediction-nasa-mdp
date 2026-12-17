"""Підрозділ 2.3: моделювання сценаріїв тестування за бюджетом та економічна модель.

Для кожного датасету (5×3 повторна крос-валідація) порівнюємо стратегії вибору модулів
при бюджеті перевірки b = 5…50 % рядків коду:
  S0_random      — випадковий порядок;
  S1_small_first — ManualUp (малі модулі першими);
  S2_complexity  — за цикломатичною складністю v(g);
  S3_model_risk  — методика: Voting за ймовірністю дефекту;
  S4_model_density — методика: Voting за щільністю ризику (ймовірність / loc).
Результат: results/budget_curves.csv, results/economics.csv, results/breakeven.csv, budget_curves.png
Запуск: python3 simulate_budget.py
"""
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import RepeatedStratifiedKFold

from sdp.data import DATASETS, load_all
from sdp.metrics import recall_at_effort, recall_at_effort_by_key
from sdp.models import build_models

warnings.filterwarnings("ignore")
OUT = os.path.join(os.path.dirname(__file__), "results")
BUDGETS = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
STRATS = ["S0_random", "S1_small_first", "S2_complexity", "S3_model_risk", "S4_model_density"]


def run():
    data, _ = load_all()
    rows = []
    for name in DATASETS:
        X, y = data[name]
        Xv, loc = X.values, X["loc"].values
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
        for i, (tr, te) in enumerate(cv.split(Xv, y)):
            rng = np.random.default_rng(i)
            model = build_models(seed=i)["B2_Voting"]
            model.fit(Xv[tr], y[tr])
            p = model.predict_proba(Xv[te])[:, 1]
            yt, lt, Xt = y[te], loc[te], X.iloc[te]
            keys = {"S0_random": rng.random(len(yt)),
                    "S1_small_first": -lt.astype(float),
                    "S2_complexity": Xt["v(g)"].values.astype(float),
                    "S3_model_risk": p}
            for b in BUDGETS:
                for s, k in keys.items():
                    rows.append(dict(dataset=name, fold=i, budget=b, strategy=s,
                                     found=recall_at_effort_by_key(yt, k, lt, b)))
                rows.append(dict(dataset=name, fold=i, budget=b, strategy="S4_model_density",
                                 found=recall_at_effort(yt, p, lt, b)))
        print("done", name, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/budget_curves_raw.csv", index=False)
    return df


def economics(df, D=200, overhead_units=(10, 40, 80), ks=(2, 5, 10, 30, 100)):
    """Параметрична модель у «одиницях вартості виправлення дефекту на етапі тестування» (c_f = 1).
    Проєкт містить D дефектів. Дефект, знайдений у тестуванні, коштує 1; той, що дійшов до
    експлуатації, — k. Вартість самої перевірки однакова для всіх стратегій (однаковий бюджет b),
    тому різниця витрат = (F_s - F_ref)·(k-1)·D. Накладні витрати методики (збір даних, навчання,
    супровід моделі) — O одиниць. Чистий ефект = ΔF·D·(k-1) - O; ROI = чистий ефект / O."""
    mean = (df.groupby(["budget", "strategy", "dataset"]).found.mean()
              .groupby(["budget", "strategy"]).mean().unstack())
    mean.to_csv(f"{OUT}/budget_curves.csv")
    rows, be = [], []
    for b in BUDGETS:
        for ref in ["S0_random", "S1_small_first"]:
            for s in ["S3_model_risk", "S4_model_density"]:
                dF = mean.loc[b, s] - mean.loc[b, ref]
                for O in overhead_units:
                    for k in ks:
                        gain = dF * D * (k - 1)
                        rows.append(dict(budget=b, ref=ref, strategy=s, dF=dF, overhead=O, k=k,
                                         net=gain - O, ROI=(gain - O) / O))
                    kstar = 1 + O / (dF * D) if dF > 0 else np.inf
                    be.append(dict(budget=b, ref=ref, strategy=s, dF=dF, overhead=O, k_breakeven=kstar))
    pd.DataFrame(rows).to_csv(f"{OUT}/economics.csv", index=False)
    pd.DataFrame(be).to_csv(f"{OUT}/breakeven.csv", index=False)
    return mean


def plot(mean):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    lab = {"S0_random": "випадковий порядок", "S1_small_first": "малі модулі першими",
           "S2_complexity": "за складністю v(g)", "S3_model_risk": "модель: ризик",
           "S4_model_density": "модель: щільність ризику"}
    for s in STRATS:
        ax.plot([b * 100 for b in BUDGETS], mean[s].loc[BUDGETS] * 100, marker="o", label=lab[s])
    ax.set_xlabel("Бюджет перевірки, % рядків коду")
    ax.set_ylabel("Знайдено дефектів, %")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/budget_curves.png", dpi=200)


if __name__ == "__main__":
    df = run()
    m = economics(df)
    plot(m)
    pd.set_option("display.width", 200)
    print((m * 100).round(1))
