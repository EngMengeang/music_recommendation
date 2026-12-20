import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import normalize

from . import config
from .config import BASELINES, SEED
from .data_loader import Lastfm
from .features import SongSpace

METHODS = ["kmeans_groups", "gmm_groups", "gmm_soft", "popularity", "logistic", "random_forest", "own_history"]


def leaderboard(results):
    """Test scores, sorted by the valid score (the winner is chosen on valid, never on test)."""
    valid = results[results["split"] == "valid"].set_index(["task", "method"])["precision@10"].rename("valid precision@10")
    test = results[results["split"] == "test"].set_index(["task", "method"])[["precision@10", "hit@10", "ndcg@10"]]
    return test.join(valid).sort_values(["task", "valid precision@10"], ascending=[True, False]).round(3)


def pick_winners(results):
    """Best method per task on the (unrounded) valid precision, baselines excluded."""
    valid = results[results["split"] == "valid"].set_index(["task", "method"])["precision@10"]
    return {task: valid.loc[task].drop(index=BASELINES, errors="ignore").idxmax() for task in ["all", "new"]}


def compare(per_user, task, method_a, method_b, repeats=10000, seed=SEED):
    """Bootstrap the per-user difference. If the 95 % range contains 0 the gap may be luck."""
    a, b = per_user[(method_a, task)], per_user[(method_b, task)]
    diff = (a - b)[~np.isnan(a) & ~np.isnan(b)]
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (repeats, len(diff)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"task": task, "A": method_a, "B": method_b, "A - B": diff.mean(), "95% low": low, "95% high": high,
            "real difference?": "yes" if low > 0 or high < 0 else "NO (range contains 0)"}


def significance_table(per_user, winners):
    pairs = []
    for task in ["all", "new"]:
        pairs += [(task, winners[task], m) for m in METHODS if m != winners[task] and (m, task) in per_user]
    return pd.DataFrame([compare(per_user, *p) for p in pairs])


def by_history_length(lib, per_user, winners):
    quartile = pd.qcut(lib.users["n_plays"], 4, labels=["lightest 25%", "light-mid", "mid-heavy", "heaviest 25%"])
    rows = []
    for task in ["all", "new"]:
        for method in dict.fromkeys([winners[task], "kmeans_groups", "popularity"]):
            precision = pd.Series(per_user[(method, task)], index=lib.users.index)
            rows.append({"task": task, "method": method + (" (winner)" if method == winners[task] else ""),
                         **precision.groupby(quartile).mean().round(3).to_dict()})
    return pd.DataFrame(rows)


def shuffled_groups_check(lib, results):
    """If we shuffle who is in which group, the group signal should vanish (down to the popularity level)."""
    stage = lib.stage("test")
    real = np.load(config.MODELS / "user_groups_test.npy")

    def precision(groups, new_only):
        return lib.evaluate(lib.group_share(stage.H, groups)[groups], stage.H, stage.F, new_only)[0]["precision@10"]

    rows = []
    for task, new_only in [("all", False), ("new", True)]:
        shuffled = [precision(np.random.default_rng(seed).permutation(real), new_only) for seed in range(5)]
        popularity = results[(results["method"] == "popularity") & (results["task"] == task) & (results["split"] == "test")]["precision@10"].iloc[0]
        rows.append({"task": task, "real groups": precision(real, new_only),
                     "shuffled groups (mean of 5)": np.mean(shuffled), "popularity baseline": popularity})
    return pd.DataFrame(rows).round(3)


def evaluate_songs(n_queries=300):
    """Test songs ask for 10 similar songs among train+valid songs. Compare random, exact nearest and cluster-based picks."""
    space = SongSpace()
    chosen = json.load(open(config.MODELS / "chosen.json"))
    songs = space.songs.merge(pd.read_parquet(config.MODELS / "song_clusters.parquet"), on="track_id")
    vectors = space.vectors(chosen["genre_weight"])
    catalogue = np.where(songs["part"].isin(["train", "valid"]))[0]
    queries = np.random.default_rng(SEED).choice(np.where(songs["part"] == "test")[0], n_queries, replace=False)
    distance = pairwise_distances(vectors[queries], vectors[catalogue])

    def judge(picked_per_query, exact_per_query):
        return {"same genre": np.mean([np.mean([bool(space.genre_sets[q] & space.genre_sets[p]) for p in picked])
                                       for q, picked in zip(queries, picked_per_query)]),
                "sound distance": np.mean([np.linalg.norm(space.sound[picked] - space.sound[q], axis=1).mean()
                                           for q, picked in zip(queries, picked_per_query)]),
                "neighbour recall": np.mean([len(set(p) & set(e)) / 10 for p, e in zip(picked_per_query, exact_per_query)])}

    def inside_cluster(labels):
        picked = []
        for i, q in enumerate(queries):
            inside = np.where(labels[catalogue] == labels[q])[0]
            picked.append(catalogue[inside[np.argsort(distance[i, inside])[:10]]])
        return picked

    exact = [catalogue[np.argsort(distance[i])[:10]] for i in range(len(queries))]
    random_picks = [np.random.default_rng(i).choice(catalogue, 10, replace=False) for i in range(len(queries))]
    return pd.DataFrame({"random": judge(random_picks, exact), "exact nearest": judge(exact, exact),
                         "K-means cluster + distance": judge(inside_cluster(songs["cluster"].values), exact),
                         "GMM cluster + distance": judge(inside_cluster(songs["gmm_cluster"].values), exact)}).T.round(3)


def more_data_experiment(lib, k):
    """Does the K-means group recommender improve with more real users? with synthetic users?"""
    stage = lib.stage("test")
    H, F, n = stage.H, stage.F, lib.n_users

    def precision_pair(learners):
        svd = TruncatedSVD(n_components=20, random_state=SEED).fit(normalize(learners))
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(normalize(svd.transform(normalize(learners))))
        mine = model.predict(normalize(svd.transform(normalize(H))))
        played = (learners > 0).astype("float32").tocsr()
        share = np.vstack([np.asarray(played[model.labels_ == g].mean(axis=0)).ravel() for g in range(k)])
        return {"all artists": lib.evaluate(share[mine], H, F, False)[0]["precision@10"],
                "new artists": lib.evaluate(share[mine], H, F, True)[0]["precision@10"]}

    order = np.random.default_rng(SEED).permutation(n)
    real = pd.DataFrame([{"real users": int(n * f), **precision_pair(H[np.sort(order[: int(n * f)])])}
                         for f in [0.25, 0.5, 0.75, 1.0]]).round(3)

    similarity = (normalize(H) @ normalize(H).T).toarray()
    np.fill_diagonal(similarity, -1)
    nearest = np.argsort(-similarity, axis=1)[:, :10]

    def synthetic_batch(seed):
        """One invented user per real user: half of their artists + half of a similar user's."""
        rng = np.random.default_rng(seed)
        invented = np.zeros((n, lib.n_artists), dtype="float32")
        for user in range(n):
            for parent in (user, rng.choice(nearest[user])):
                artists = H[parent].indices
                keep = rng.choice(artists, max(1, len(artists) // 2), replace=False)
                invented[user, keep] = H[parent].toarray().ravel()[keep]
        return csr_matrix(invented)

    batches = [synthetic_batch(seed) for seed in [1, 2, 3, 4]]
    synthetic = pd.DataFrame([{"synthetic users added": c * n, **precision_pair(vstack([H] + batches[:c]).tocsr())}
                              for c in [0, 1, 2, 4]]).round(3)
    return real, synthetic


def run(more_data=False, **_):
    reports = config.REPORTS
    results = pd.read_csv(reports / "recommendation_artists.csv")
    per_user = {tuple(p.stem.split("__")): np.load(p) for p in (reports / "per_user").glob("*.npy")}
    lib = Lastfm()
    chosen = json.load(open(config.MODELS / "chosen.json"))

    board = leaderboard(results)
    board.to_csv(reports / "leaderboard.csv")
    winners = pick_winners(results)
    for task, winner in winners.items():
        print(f"\n{task.upper()} artists -> winner (best on valid): {winner}\n{board.loc[task]}")

    significance_table(per_user, winners).round(3).to_csv(reports / "significance.csv", index=False)
    by_history_length(lib, per_user, winners).to_csv(reports / "by_history_length.csv", index=False)
    shuffled_groups_check(lib, results).to_csv(reports / "shuffled_groups.csv", index=False)
    songs = evaluate_songs()
    songs.to_csv(reports / "evaluation_songs.csv")
    print("\nsongs:\n", songs)
    if more_data:
        real, synthetic = more_data_experiment(lib, chosen["k_users"])
        real.to_csv(reports / "more_data_real.csv", index=False)
        synthetic.to_csv(reports / "more_data_synthetic.csv", index=False)
    (reports / "winners.json").write_text(json.dumps(winners, indent=2))
    print("evaluation done")


if __name__ == "__main__":
    run()
