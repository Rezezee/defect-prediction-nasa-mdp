"""Статистика для бюджету перевірки 20 % рядків коду (підрозділ 2.3): python budget_stats.py

Читає results/budget_curves_raw.csv (його створює simulate_budget.py) і записує results/stats_budget.txt:
  - тест Фрідмана за п'ятьма стратегіями S0–S4 на п'яти наборах (блок — набір, значення — середнє за повторами);
  - середні ранги стратегій;
  - допоміжний парний тест Вілкоксона (методика S4 проти кожної з інших стратегій) на всіх повторах
    із поправкою Холма; повтори залежні, тому p-значення оптимістичні.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

OUT = os.path.join(os.path.dirname(__file__), "results")
BUDGET = 0.20
METHOD = "S4_model_density"


def holm(pvals):
    idx = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(idx):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    raw = pd.read_csv(os.path.join(OUT, "budget_curves_raw.csv"))
    x = raw[np.isclose(raw["budget"], BUDGET)]
    piv = x.groupby(["dataset", "strategy"])["found"].mean().unstack()
    stat, p = friedmanchisquare(*[piv[c] for c in piv.columns])
    lines = [f"Бюджет перевірки {BUDGET:.0%} рядків коду",
             f"Friedman по датасетах (n={len(piv)}, стратегій={piv.shape[1]}): "
             f"chi2={stat:.2f}, df={piv.shape[1] - 1}, p={p:.4f}",
             "середні ранги (1 = найкращий): " +
             ", ".join(f"{k}={v:.2f}" for k, v in piv.rank(axis=1, ascending=False).mean().sort_values().items()),
             "різниця S4 - S1_small_first за наборами: " +
             ", ".join(f"{k}={v:+.3f}" for k, v in (piv[METHOD] - piv["S1_small_first"]).items())]
    wide = x.pivot_table(index=["dataset", "fold"], columns="strategy", values="found")
    others = [c for c in wide.columns if c != METHOD]
    pv = np.array([wilcoxon((wide[METHOD] - wide[o]).dropna()).pvalue for o in others])
    adj = holm(pv)
    for o, a, b in zip(others, pv, adj):
        d = (wide[METHOD] - wide[o]).dropna()
        lines.append(f"{METHOD} vs {o}: середня різниця={d.mean():+.3f}, Wilcoxon p={a:.2e}, Holm p={b:.2e}")
    text = "\n".join(lines)
    with open(os.path.join(OUT, "stats_budget.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
