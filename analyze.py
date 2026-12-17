"""Підсумкові таблиці, статистичні тести та графіки: python analyze.py"""
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

OUT = os.path.join(os.path.dirname(__file__), "results")
METRICS = ["precision", "recall", "F1", "AUC", "MCC", "G-mean", "top20_modules", "top20_effort"]
KEY = ["F1", "AUC", "MCC", "top20_effort"]
ORDER = ["B0_all_defective", "B1_LR", "B1_RF", "B2_Voting", "B2_Stacking", "B3_MLP"]
HEUR = ["H1_random", "H2_small_first", "H3_complexity"]
ALL = ORDER + HEUR


def holm(pvals):
    idx = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(idx):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def stats_block(df, scenario, lines):
    lines.append(f"\n===== {scenario.upper()} =====")
    for metric in KEY:
        # усереднення по прогонах всередині датасету -> матриця датасети x моделі
        piv = df.groupby(["dataset", "model"])[metric].mean().unstack()[ORDER[1:]]
        stat, p = friedmanchisquare(*[piv[c] for c in piv.columns])
        lines.append(f"\n[{metric}] Friedman по датасетах (n={len(piv)}): chi2={stat:.2f}, p={p:.4f}")
        ranks = piv.rank(axis=1, ascending=False).mean().sort_values()
        lines.append("  середні ранги (1 = найкращий): " +
                     ", ".join(f"{k}={v:.2f}" for k, v in ranks.items()))
        # парні Вілкоксона на всіх прогонах: найкраща за рангом модель проти решти, Holm
        best = ranks.index[0]
        wide = df.pivot_table(index=["dataset", "fold"], columns="model", values=metric)
        pv, names = [], []
        for other in ORDER[1:]:
            if other == best:
                continue
            d = (wide[best] - wide[other]).dropna()
            try:
                p2 = wilcoxon(d).pvalue if (d != 0).any() else 1.0
            except ValueError:
                p2 = 1.0
            pv.append(p2); names.append(other)
        adj = holm(np.array(pv))
        for n, p2, pa in zip(names, pv, adj):
            lines.append(f"  {best} vs {n}: Wilcoxon p={p2:.4f}, Holm p={pa:.4f}")


def effort_block(df, scenario, lines):
    """Порівняння моделей з евристиками за top20_effort (частка дефектів при 20 % LOC)."""
    lines.append(f"\n===== {scenario.upper()}: моделі проти евристик (top20_effort) =====")
    piv = df.groupby(["dataset", "model"])["top20_effort"].mean().unstack()
    lines.append(piv[ORDER[1:] + HEUR].round(3).to_string())
    wide = df.pivot_table(index=["dataset", "fold"], columns="model", values="top20_effort")
    for best in ["B2_Voting", "B1_LR"]:
        for h in HEUR[1:]:
            d = (wide[best] - wide[h]).dropna()
            p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
            lines.append(f"{best} - {h}: середня різниця={d.mean():+.3f}, "
                         f"частка прогонів із виграшем={(d>0).mean():.2f}, Wilcoxon p={p:.4f} (залежні прогони)")


def main():
    w = pd.read_csv(os.path.join(OUT, "within_folds.csv"))
    c = pd.read_csv(os.path.join(OUT, "cross_runs.csv"))
    lines = ["Статистичний аналіз результатів"]
    for df, nm in [(w, "within"), (c, "cross")]:
        summ = (df.groupby("model")[METRICS].agg(["mean", "std"]).reindex(ALL).round(3))
        summ.to_csv(os.path.join(OUT, f"summary_{nm}.csv"))
        per = df.groupby(["dataset", "model"])[METRICS].mean().round(3)
        per.to_csv(os.path.join(OUT, f"per_dataset_{nm}.csv"))
        stats_block(df.drop(df[df.model.isin(HEUR)].index), nm, lines)
        effort_block(df, nm, lines)
    with open(os.path.join(OUT, "stats.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))

    # графіки
    for df, nm, title in [(w, "within", "Within-project (5-fold CV, повтори)"),
                          (c, "cross", "Cross-project (leave-one-dataset-out)")]:
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
        for ax, m in zip(axes, KEY):
            mean = df.groupby("model")[m].mean().reindex(ALL)
            err = df.groupby("model")[m].std().reindex(ALL)
            ax.bar(range(len(ALL)), mean, yerr=err, color="#4C78A8", capsize=3)
            ax.set_xticks(range(len(ALL)))
            ax.set_xticklabels([o.replace("_", "\n", 1) for o in ALL], fontsize=6)
            ax.set_title(m)
            ax.set_ylim(0, 1)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"bars_{nm}.png"), dpi=150)
        plt.close(fig)

        piv = df.pivot_table(index=["dataset", "fold"], columns="model", values="AUC")[ORDER[1:]]
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.boxplot([piv[m].dropna() for m in piv.columns], tick_labels=list(piv.columns))
        ax.set_ylabel("AUC")
        ax.set_title(f"Розподіл AUC за прогонами: {title}")
        plt.xticks(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"auc_box_{nm}.png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
