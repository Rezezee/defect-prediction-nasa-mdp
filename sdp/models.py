"""Конфігурації моделей B0–B3 (scikit-learn + imbalanced-learn)."""
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import (RandomForestClassifier, StackingClassifier,
                              VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

MODEL_NAMES = ["B0_all_defective", "B1_LR", "B1_RF",
               "B2_Voting", "B2_Stacking", "B3_MLP"]


def _pipe(clf, seed):
    # SMOTE застосовується лише до навчальної частини (всередині пайплайна)
    return Pipeline([("scale", StandardScaler()),
                     ("smote", SMOTE(random_state=seed)),
                     ("clf", clf)])


def build_models(seed=0):
    lr = lambda: LogisticRegression(max_iter=1000)
    rf = lambda: RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=2)
    return {
        "B1_LR": _pipe(lr(), seed),
        "B1_RF": _pipe(rf(), seed),
        "B2_Voting": _pipe(VotingClassifier([("lr", lr()), ("rf", rf())], voting="soft"), seed),
        "B2_Stacking": _pipe(StackingClassifier([("lr", lr()), ("rf", rf())],
                                                final_estimator=LogisticRegression(),
                                                cv=3), seed),
        "B3_MLP": _pipe(MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300,
                                      random_state=seed), seed),
    }
