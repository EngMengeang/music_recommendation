"""Train and compare: most popular, own favourites, ALS.  Run:  python src/train.py"""
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # the implicit library asks for this

import numpy as np
import pandas as pd
from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix

from data_loader import load_plays
from metrics import score
from split import split_by_time

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def make_matrix(plays, shape):
    """Rows = users, columns = artists, value = log(1 + number of plays)."""
    counts = plays.groupby(["user", "artist"]).size()
    values = np.log1p(counts.values).astype("float32")
    users = counts.index.get_level_values("user")
    artists = counts.index.get_level_values("artist")
    return csr_matrix((values, (users, artists)), shape=shape)


def popular(history, new_only):
    """Recommend the artists with the most listeners (the same list for everyone)."""
    listeners = np.asarray((history > 0).sum(axis=0)).ravel()
    ranked = np.argsort(-listeners)
    result = []
    for user in range(history.shape[0]):
        if new_only:
            seen = set(history[user].indices)
            result.append([a for a in ranked[: len(seen) + 10] if a not in seen][:10])
        else:
            result.append(ranked[:10])
    return result


def favourites(history):
    """Recommend what the user already played the most."""
    result = []
    for user in range(history.shape[0]):
        row = history[user]
        result.append(row.indices[np.argsort(-row.data)][:10])
    return result


def train_als(history, factors, alpha):
    model = AlternatingLeastSquares(factors=factors, regularization=0.1, iterations=15, random_state=42)
    model.fit(history * alpha, show_progress=False)
    return model


def recommend_als(model, history, new_only):
    users = np.arange(history.shape[0])
    ids, _ = model.recommend(users, history, N=10, filter_already_liked_items=new_only)
    return ids


def answers(history, future):
    """What each user played later: (all artists, only artists that are new to them)."""
    everything, new = [], []
    for user in range(history.shape[0]):
        later = set(future[user].indices)
        everything.append(later)
        new.append(later - set(history[user].indices))
    return everything, new


def main():
    plays = load_plays()
    shape = (plays["user"].max() + 1, plays["artist"].max() + 1)
    print(f"{len(plays):,} plays, {shape[0]} users, {shape[1]:,} artists")
    train, valid, test = split_by_time(plays)

    # Step 1: choose the ALS settings on the VALID part (never on test)
    history = make_matrix(train, shape)
    truth, _ = answers(history, make_matrix(valid, shape))
    best = None
    for factors in [8, 16, 32, 64]:
        for alpha in [0.1, 0.3, 1, 3]:
            model = train_als(history, factors, alpha)
            p = score(recommend_als(model, history, False), truth)["precision@10"]
            print(f"  factors={factors:<4} alpha={alpha:<3} valid precision@10={p}")
            if best is None or p > best[0]:
                best = (p, factors, alpha)
    _, factors, alpha = best
    print("best:", f"factors={factors}, alpha={alpha}")

    # Step 2: train again on train + valid, then score once on TEST
    history = make_matrix(pd.concat([train, valid]), shape)
    truth_all, truth_new = answers(history, make_matrix(test, shape))
    model = train_als(history, factors, alpha)

    rows = [
        ("most popular", "all artists", score(popular(history, False), truth_all)),
        ("own favourites", "all artists", score(favourites(history), truth_all)),
        ("ALS", "all artists", score(recommend_als(model, history, False), truth_all)),
        ("most popular", "new artists only", score(popular(history, True), truth_new)),
        ("ALS", "new artists only", score(recommend_als(model, history, True), truth_new)),
    ]
    table = pd.DataFrame([{"model": m, "test": t, **s} for m, t, s in rows])
    print()
    print(table.to_string(index=False))

    REPORTS.mkdir(exist_ok=True)
    table.to_csv(REPORTS / "model_comparison.csv", index=False)
    settings = {"factors": factors, "alpha": alpha}
    (REPORTS / "metrics.json").write_text(json.dumps({"als_settings": settings, "results": table.to_dict("records")}, indent=2))

    # A quick look at real recommendations for one user
    pairs = plays.drop_duplicates("artist")
    names = dict(zip(pairs["artist"], pairs["artist_name"]))
    top = favourites(history)[0][:5]
    new = recommend_als(model, history, True)[0][:5]
    print("\nExample user, favourites:", ", ".join(names[a] for a in top))
    print("ALS suggests new artists:", ", ".join(names[a] for a in new))


if __name__ == "__main__":
    main()
