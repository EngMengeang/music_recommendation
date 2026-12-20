import json

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, pairwise_distances, silhouette_score
from sklearn.mixture import GaussianMixture

from . import config
from .config import SEED
from .data_loader import Lastfm
from .features import SongSpace, artist_vectors, user_space

CFG = config.CLUSTERING
USER_KS, GMM_USER_KS = CFG["user_ks"], CFG["gmm_user_ks"]
ARTIST_KS, SONG_KS, GENRE_WEIGHTS = CFG["artist_ks"], CFG["song_ks"], CFG["genre_weights"]
TOLERANCE = CFG["precision_tolerance"]


# ---------------------------------------------------------------- listeners
def fit_gmm(vectors, k, covariance, n_init=3, seed=SEED):
    return GaussianMixture(n_components=k, covariance_type=covariance, n_init=n_init,
                           reg_covar=1e-4, random_state=seed).fit(vectors)


def group_scores(lib, H, groups):
    """Score of every artist for every user = share of the user's group who played it."""
    return lib.group_share(H, groups)[groups]


def soft_group_scores(lib, H, groups, responsibilities):
    """Blend each group's favourites, weighted by how strongly the user belongs to that group."""
    share = lib.group_share(H, groups, n_groups=responsibilities.shape[1])
    return (responsibilities @ share).astype("float32")


def sweep_users_kmeans(lib, stage, vectors, ks=USER_KS):
    rows = []
    for k in ks:
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(vectors)
        scores = group_scores(lib, stage.H, model.labels_)
        rows.append({"k": k, "inertia": model.inertia_, "silhouette": silhouette_score(vectors, model.labels_),
                     "precision@10 (all)": lib.evaluate(scores, stage.H, stage.F, False)[0]["precision@10"],
                     "precision@10 (new)": lib.evaluate(scores, stage.H, stage.F, True)[0]["precision@10"]})
    return pd.DataFrame(rows)


def sweep_users_gmm(lib, stage, vectors, ks=GMM_USER_KS):
    rows = []
    for covariance in ["diag", "spherical"]:
        for k in ks:
            gmm = fit_gmm(vectors, k, covariance)
            hard = gmm.predict(vectors)
            hard_scores = lib.group_share(stage.H, hard, n_groups=k)[hard]
            soft_scores = soft_group_scores(lib, stage.H, hard, gmm.predict_proba(vectors))
            rows.append({"covariance": covariance, "k": k, "groups used": len(set(hard)), "bic": gmm.bic(vectors),
                         "silhouette": silhouette_score(vectors, hard) if len(set(hard)) > 1 else np.nan,
                         "precision@10 (all)": lib.evaluate(hard_scores, stage.H, stage.F, False)[0]["precision@10"],
                         "precision@10 (new)": lib.evaluate(hard_scores, stage.H, stage.F, True)[0]["precision@10"],
                         "soft (all)": lib.evaluate(soft_scores, stage.H, stage.F, False)[0]["precision@10"],
                         "soft (new)": lib.evaluate(soft_scores, stage.H, stage.F, True)[0]["precision@10"]})
    return pd.DataFrame(rows)


def choose_user_k(sweep):
    """Smallest k whose valid precision (all artists) is within 3 % of the best one."""
    best = sweep["precision@10 (all)"].max()
    return int(sweep[sweep["precision@10 (all)"] >= TOLERANCE * best]["k"].min())


def choose_gmm(sweep):
    """The same rule for the GMM; it also picks the covariance shape (ties: the higher precision)."""
    best = sweep["precision@10 (all)"].max()
    candidates = sweep[sweep["precision@10 (all)"] >= TOLERANCE * best].sort_values(["k", "precision@10 (all)"], ascending=[True, False])
    return candidates.iloc[0]["covariance"], int(candidates.iloc[0]["k"])


def stability(make_labels, labels_valid, labels_test):
    """ARI across random starts, and between train-only and train+valid groups (1 = identical, 0 = unrelated)."""
    runs = [make_labels(seed) for seed in range(6)]
    seeds = np.mean([adjusted_rand_score(runs[0], other) for other in runs[1:]])
    return seeds, adjusted_rand_score(labels_valid, labels_test)


# ---------------------------------------------------------------- artists
def sweep_artists(vectors, ks=ARTIST_KS):
    rows_kmeans, rows_gmm = [], []
    for k in ks:
        model = KMeans(n_clusters=k, n_init=3, random_state=SEED).fit(vectors)
        rows_kmeans.append({"k": k, "inertia": model.inertia_,
                            "silhouette": silhouette_score(vectors, model.labels_, sample_size=5000, random_state=SEED)})
        gmm = GaussianMixture(n_components=k, covariance_type="diag", reg_covar=1e-4, n_init=2, random_state=SEED).fit(vectors)
        hard = gmm.predict(vectors)
        rows_gmm.append({"k": k, "bic": gmm.bic(vectors), "groups used": len(set(hard)),
                         "silhouette": silhouette_score(vectors, hard, sample_size=5000, random_state=SEED)})
    return pd.DataFrame(rows_kmeans), pd.DataFrame(rows_gmm)


# ---------------------------------------------------------------- songs
# ---------------------------------------------------------------- songs
def fit_song_model(space, vectors, k, model_type, n_init=3):
    """Fit K-means or a diagonal GMM on the train songs. Returns model, train clusters, inertia."""
    train = vectors[space.train_rows]
    if model_type == "kmeans":
        model = KMeans(n_clusters=k, n_init=n_init, random_state=SEED).fit(train)
        return model, model.labels_, model.inertia_
    # reg_covar is larger because the genre columns are almost constant inside a cluster
    model = GaussianMixture(n_components=k, covariance_type="diag", reg_covar=1e-3, max_iter=100,
                            random_state=SEED).fit(train)
    return model, model.predict(train), np.nan


def check_songs(space, genre_weight, k, model_type="kmeans", n_queries=300):
    """Judge a clustering on valid songs: each recommends its 10 closest train songs inside its own cluster."""
    queries = np.random.default_rng(SEED).choice(space.valid_rows, n_queries, replace=False)
    vectors = space.vectors(genre_weight)
    model, train_labels, inertia = fit_song_model(space, vectors, k, model_type)
    query_cluster = model.predict(vectors[queries])
    distance = pairwise_distances(vectors[queries], vectors[space.train_rows])

    same_genre, sound_gap, recall = [], [], []
    for i, song in enumerate(queries):
        inside = np.where(train_labels == query_cluster[i])[0]
        picked = inside[np.argsort(distance[i, inside])[:10]]
        same_genre.append(np.mean([bool(space.genre_sets[song] & space.genre_sets[space.train_rows[p]]) for p in picked]))
        sound_gap.append(np.linalg.norm(space.sound[space.train_rows[picked]] - space.sound[song], axis=1).mean())
        recall.append(len(set(np.argsort(distance[i])[:10]) & set(picked)) / 10)
    return {"model": model_type, "genre_weight": genre_weight, "k": k, "inertia": inertia,
            "silhouette": silhouette_score(vectors[space.train_rows], train_labels, sample_size=5000, random_state=SEED),
            "same genre": np.mean(same_genre), "sound distance": np.mean(sound_gap), "neighbour recall": np.mean(recall)}


# ---------------------------------------------------------------- the whole step
def run(reuse=False, **_):
    config.MODELS.mkdir(parents=True, exist_ok=True)
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    lib = Lastfm()
    valid, test = lib.stage("valid"), lib.stage("test")
    vectors_valid, _ = user_space(valid.H)
    vectors_test, vt_test = user_space(test.H)

    chosen_file = config.MODELS / "chosen.json"
    if reuse and chosen_file.exists():
        chosen = json.load(open(chosen_file))
        print("reusing", chosen)
    else:
        chosen = select_settings(lib, valid, vectors_valid)

    # ---- final listener groups (valid stage: train history, test stage: train + valid history) ----
    k, kg, cov = chosen["k_users"], chosen["k_gmm_users"], chosen["gmm_covariance"]
    kmeans_valid = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(vectors_valid)
    kmeans_test = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(vectors_test)
    gmm_valid = fit_gmm(vectors_valid, kg, cov, n_init=5)
    gmm_test = fit_gmm(vectors_test, kg, cov, n_init=5)

    np.save(config.MODELS / "user_groups_valid.npy", kmeans_valid.labels_)
    np.save(config.MODELS / "user_groups_test.npy", kmeans_test.labels_)
    np.save(config.MODELS / "gmm_groups_valid.npy", gmm_valid.predict(vectors_valid))
    np.save(config.MODELS / "gmm_groups_test.npy", gmm_test.predict(vectors_test))
    np.save(config.MODELS / "gmm_resp_valid.npy", gmm_valid.predict_proba(vectors_valid))
    np.save(config.MODELS / "gmm_resp_test.npy", gmm_test.predict_proba(vectors_test))
    np.save(config.MODELS / "user_vectors_test.npy", vectors_test)
    # what the app needs to place a brand-new listener into a group
    np.savez(config.MODELS / "projection_test.npz", vt=vt_test)
    joblib.dump(kmeans_test, config.MODELS / "kmeans_users_test.joblib")
    joblib.dump(gmm_test, config.MODELS / "gmm_users_test.joblib")

    stable = pd.DataFrame(
        [stability(lambda seed: KMeans(n_clusters=k, n_init=1, random_state=seed).fit_predict(vectors_test),
                   kmeans_valid.labels_, kmeans_test.labels_),
         stability(lambda seed: fit_gmm(vectors_test, kg, cov, n_init=1, seed=seed).predict(vectors_test),
                   gmm_valid.predict(vectors_valid), gmm_test.predict(vectors_test))],
        columns=["different random starts", "train-only vs train+valid history"], index=["K-means", "GMM"])
    stable.to_csv(config.REPORTS / "clustering_stability.csv")

    # ---- final artist groups ----
    vectors = artist_vectors(valid.H)
    np.save(config.MODELS / "artist_groups.npy",
            KMeans(n_clusters=chosen["k_artists"], n_init=10, random_state=SEED).fit_predict(vectors))

    # ---- final song clusters (fitted on train songs, valid/test songs are assigned) ----
    space = SongSpace()
    final = space.vectors(chosen["genre_weight"])
    kmeans_songs, _, _ = fit_song_model(space, final, chosen["k_songs"], "kmeans", n_init=10)
    space_gmm, _, _ = fit_song_model(space, final, chosen["k_gmm_songs"], "gmm")
    pd.DataFrame({"track_id": space.songs["track_id"], "cluster": kmeans_songs.predict(final),
                  "gmm_cluster": space_gmm.predict(final)}).to_parquet(config.MODELS / "song_clusters.parquet", index=False)
    print("clustering done:", chosen)


def select_settings(lib, valid, vectors_valid):
    """Choose every k on the valid part and save the search tables."""
    reports = config.REPORTS
    user_sweep = sweep_users_kmeans(lib, valid, vectors_valid)
    gmm_sweep = sweep_users_gmm(lib, valid, vectors_valid)
    k_users = choose_user_k(user_sweep)
    covariance, k_gmm_users = choose_gmm(gmm_sweep)

    artist_sweep, artist_gmm_sweep = sweep_artists(artist_vectors(valid.H))
    k_artists = int(artist_sweep.loc[artist_sweep["silhouette"].idxmax(), "k"])
    k_gmm_artists = int(artist_gmm_sweep.loc[artist_gmm_sweep["silhouette"].idxmax(), "k"])

    space = SongSpace()
    weight_table = pd.DataFrame([check_songs(space, w, 100) for w in GENRE_WEIGHTS]).drop(columns=["model", "inertia"])
    genre_weight = float(weight_table.loc[weight_table["same genre"] >= 0.95, "genre_weight"].min())
    k_table = pd.DataFrame([check_songs(space, genre_weight, k, "kmeans") for k in SONG_KS])
    gmm_k_table = pd.DataFrame([check_songs(space, genre_weight, k, "gmm") for k in SONG_KS])

    chosen = {"k_users": k_users, "k_artists": k_artists, "k_songs": int(k_table.loc[k_table["silhouette"].idxmax(), "k"]),
              "genre_weight": genre_weight, "gmm_covariance": covariance, "k_gmm_users": k_gmm_users,
              "k_gmm_artists": k_gmm_artists, "k_gmm_songs": int(gmm_k_table.loc[gmm_k_table["silhouette"].idxmax(), "k"])}
    json.dump(chosen, open(config.MODELS / "chosen.json", "w"), indent=2)
    user_sweep.to_csv(reports / "clustering_users_k.csv", index=False)
    gmm_sweep.to_csv(reports / "clustering_users_gmm.csv", index=False)
    artist_sweep.to_csv(reports / "clustering_artists_k.csv", index=False)
    artist_gmm_sweep.to_csv(reports / "clustering_artists_gmm.csv", index=False)
    weight_table.to_csv(reports / "clustering_songs_genre_weight.csv", index=False)
    k_table.to_csv(reports / "clustering_songs_k.csv", index=False)
    gmm_k_table.to_csv(reports / "clustering_songs_gmm.csv", index=False)
    return chosen


if __name__ == "__main__":
    run()
