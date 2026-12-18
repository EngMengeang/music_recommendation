"""Rankers: Logistic Regression, Random Forest and Gradient Boosting.

A ranker looks at what KNN and K-means think of an artist, plus the listening history,
and predicts: will this user play this artist next?
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import methods as m
from common import best_settings

PARTS = ["user_knn", "item_knn", "kmeans_groups"]
RANKERS = {
    "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "random_forest": lambda: RandomForestClassifier(n_estimators=100, min_samples_leaf=50, max_samples=0.3,
                                                    n_jobs=1, random_state=42),
    "gradient_boosting": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                                                random_state=42),
}


def part_scores(data, task):
    """Rank scores from the two KNN models and K-means."""
    ranks = {}
    for name in PARTS:
        scores = getattr(m, name)(data, **best_settings(name, task))
        if task == "new":
            scores[data.R.nonzero()] = m.LOW  # rank only artists the user never played
        ranks[name] = m.rank_score(scores)
    return ranks


def make_pairs(data, ranks, task):
    """One row per (user, artist) candidate, with its features and the answer (label)."""
    listeners = np.bincount(data.R.indices, minlength=data.shape[1]) / data.shape[0]
    pool = sum((ranks[n] > 1 / 110).astype("int8") for n in PARTS) > 0      # in a model's top 100
    pool[:, np.argsort(-listeners)[:100]] = True                            # or very popular
    if task == "all":
        pool |= m.dense(data.R) > 0                                         # or already played
    else:
        pool &= m.dense(data.R) == 0
    users, artists = np.nonzero(pool)

    table = pd.DataFrame({"user": users, "artist": artists})
    for n in PARTS:
        table[n] = ranks[n][users, artists]
    table["popularity"] = listeners[artists]
    if task == "all":  # history features only make sense for artists already played
        p = data.plays
        by_user = p.groupby("user")
        newest = p[by_user.cumcount(ascending=False) < by_user["user"].transform("size") // 9]
        age = (by_user["time"].transform("max") - p["time"]) / 86400
        seen = p.assign(age=age).groupby(["user", "artist"])["age"].min()
        table["plays"] = np.log1p(m.dense(data.R)[users, artists])
        table["recent_plays"] = np.log1p(m.dense(data.matrix(newest))[users, artists])
        table["days_since"] = np.log1p(seen.reindex(pd.MultiIndex.from_arrays([users, artists])).fillna(10000).values)
    table["label"] = m.dense(data.future)[users, artists]
    return table


def features(table):
    return [c for c in table.columns if c not in ("user", "artist", "label")]


def to_matrix(shape, table, predictions):
    scores = np.full(shape, m.LOW, dtype="float32")
    scores[table["user"], table["artist"]] = predictions
    return scores
