import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .features import SongSpace, feature_names, make_pairs, to_score_matrix
from .config import SEED, TASKS
from .data_loader import Lastfm

RANKERS = {
    "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "random_forest": lambda: RandomForestClassifier(n_estimators=100, min_samples_leaf=50, max_samples=0.3,
                                                    n_jobs=4, random_state=SEED),
}


# ---------------------------------------------------------------- artists: scores
def popularity_scores(lib, H):
    listeners = np.asarray((H > 0).mean(axis=0)).ravel()
    return np.tile(listeners, (lib.n_users, 1)).astype("float32")


def own_history_scores(H):
    return H.toarray()


def kmeans_scores(lib, H, groups):
    return lib.group_share(H, groups)[groups].astype("float32")


def gmm_scores(lib, H, labels, responsibilities, soft):
    share = lib.group_share(H, labels, n_groups=responsibilities.shape[1])
    return (responsibilities @ share if soft else share[labels]).astype("float32")


# ---------------------------------------------------------------- artists: rankers
class ArtistModels:
    """Everything needed to score artists in the valid and the test stage."""

    def __init__(self, lib=None):
        self.lib = lib or Lastfm()
        self.chosen = json.load(open(config.MODELS / "chosen.json"))
        self.stages = {}
        for name in ["valid", "test"]:
            stage = self.lib.stage(name)
            stage.groups = np.load(config.MODELS / f"user_groups_{name}.npy")
            stage.gmm_groups = np.load(config.MODELS / f"gmm_groups_{name}.npy")
            stage.gmm_resp = np.load(config.MODELS / f"gmm_resp_{name}.npy")
            self.stages[name] = stage
        self._pairs, self._rankers = {}, {}

    def pairs(self, stage, task):
        if (stage, task) not in self._pairs:
            self._pairs[(stage, task)] = make_pairs(self.lib, self.stages[stage], self.stages[stage].groups, task)
        return self._pairs[(stage, task)]

    def simple_scores(self, method, stage):
        s = self.stages[stage]
        if method == "popularity":
            return popularity_scores(self.lib, s.H)
        if method == "own_history":
            return own_history_scores(s.H)
        if method == "kmeans_groups":
            return kmeans_scores(self.lib, s.H, s.groups)
        if method in ("gmm_groups", "gmm_soft"):
            return gmm_scores(self.lib, s.H, s.gmm_groups, s.gmm_resp, soft=(method == "gmm_soft"))
        raise ValueError(method)

    def ranker_scores(self, method, task, stage="test"):
        """Test scores of a ranker. It is fitted on the valid stage and applied to the test stage."""
        key = (method, task, stage)
        if key not in self._rankers:
            learn, final = self.pairs("valid", task), self.pairs(stage, task)
            columns = feature_names(learn)
            model = RANKERS[method]().fit(learn[columns], learn["label"])
            self._rankers[key] = to_score_matrix(self.lib, final, model.predict_proba(final[columns])[:, 1])
        return self._rankers[key]

    def scores(self, method, task="all", stage="test"):
        return self.ranker_scores(method, task, stage) if method in RANKERS else self.simple_scores(method, stage)


def run_artists(models):
    lib, chosen = models.lib, models.chosen
    rows, per_user = [], {}
    gmm_setting = f"{chosen['gmm_covariance']} k={chosen['k_gmm_users']}"

    def record(method, task, stage, scores, settings=""):
        s = models.stages[stage]
        metrics, precision = lib.evaluate(scores, s.H, s.F, TASKS[task])
        rows.append({"method": method, "task": task, "split": stage, "settings": settings, **metrics})
        if stage == "test":
            per_user[(method, task)] = precision
        return metrics

    for stage in ["valid", "test"]:
        for task in TASKS:
            record("popularity", task, stage, models.simple_scores("popularity", stage))
            record("kmeans_groups", task, stage, models.simple_scores("kmeans_groups", stage), f"k={chosen['k_users']}")
            record("gmm_groups", task, stage, models.simple_scores("gmm_groups", stage), gmm_setting)
            record("gmm_soft", task, stage, models.simple_scores("gmm_soft", stage), gmm_setting)
        record("own_history", "all", stage, models.simple_scores("own_history", stage))

    for task in TASKS:
        learn = models.pairs("valid", task)
        columns = feature_names(learn)
        for name, make_model in RANKERS.items():
            out_of_fold = np.zeros(len(learn))                  # valid score: every user is scored by a model that never saw them
            for fit_rows, check_rows in GroupKFold(5).split(learn, groups=learn["user"]):
                model = make_model().fit(learn.iloc[fit_rows][columns], learn.iloc[fit_rows]["label"])
                out_of_fold[check_rows] = model.predict_proba(learn.iloc[check_rows][columns])[:, 1]
            valid = record(name, task, "valid", to_score_matrix(lib, learn, out_of_fold), "5-fold cross-validation")
            test = record(name, task, "test", models.ranker_scores(name, task), "fit on valid stage")
            print(f"{task:3s} {name:14s} valid {valid['precision@10']:.3f} | test {test['precision@10']:.3f}", flush=True)

    folder = config.REPORTS / "per_user"
    folder.mkdir(parents=True, exist_ok=True)
    for (method, task), precision in per_user.items():
        np.save(folder / f"{method}__{task}.npy", precision)
    pd.DataFrame(rows).to_csv(config.REPORTS / "recommendation_artists.csv", index=False)


# ---------------------------------------------------------------- songs
def title_of(name):
    """'Song - Remastered' and 'Song (feat. X)' count as the same song."""
    return name.lower().split(" - ")[0].split(" (")[0].strip()


FAVOURITE_GENRES = ["pop", "rock", "hip-hop", "k-pop", "edm", "acoustic"]


class SongRecommender:
    def __init__(self, cluster_model="kmeans"):
        space = SongSpace()
        chosen = json.load(open(config.MODELS / "chosen.json"))
        clusters = pd.read_parquet(config.MODELS / "song_clusters.parquet")
        self.songs = space.songs.merge(clusters, on="track_id")
        self.vectors = space.vectors(chosen["genre_weight"])
        self.cluster_column = "cluster" if cluster_model == "kmeans" else "gmm_cluster"
        self.titles = self.songs["track_name"].map(title_of)
        self._synthetic = None

    def search(self, text, limit=8):
        found = self.songs[self.songs["track_name"].str.lower().str.contains(text.lower(), regex=False)]
        return found.sort_values("popularity", ascending=False).drop_duplicates(["track_name", "artists"]).head(limit)

    def similar(self, song, n=10):
        """The n songs closest to row `song` among songs of the same cluster (other versions of it are skipped)."""
        members = np.where(self.songs[self.cluster_column].values == self.songs[self.cluster_column].iloc[song])[0]
        distance = np.linalg.norm(self.vectors[members] - self.vectors[song], axis=1)
        seen, picked = {self.titles.iloc[song]}, []
        for i in np.argsort(distance, kind="stable"):
            title = self.titles.iloc[members[i]]
            if members[i] == song or title in seen:
                continue
            seen.add(title)
            picked.append((members[i], distance[i]))
            if len(picked) == n:
                break
        result = self.songs.iloc[[p[0] for p in picked]][["track_name", "artists", "genres", "popularity"]].copy()
        result["distance"] = [round(float(p[1]), 2) for p in picked]
        result["cluster size"] = len(members)
        return result

    # ---- history KNN on a synthetic crowd ----
    def synthetic_history(self, n_users=15, seed=SEED):
        """Invented listeners with two favourite genres each. There is no real song listening data."""
        rng = np.random.default_rng(seed)
        pools = {}
        for genre in FAVOURITE_GENRES:
            in_genre = self.songs[self.songs["genres"].apply(lambda g: genre in g)].sort_values("popularity", ascending=False)
            pools[genre] = in_genre[~in_genre["track_name"].str.lower().duplicated()].head(30).index.to_numpy()
        everything = np.unique(np.concatenate(list(pools.values())))
        rows = []
        for u in range(n_users):
            first, second = FAVOURITE_GENRES[u % 6], FAVOURITE_GENRES[(u + 1 + u // 6) % 6]
            liked = np.concatenate([rng.choice(pools[first], 18, replace=False), rng.choice(pools[second], 10, replace=False),
                                    rng.choice(everything, 2, replace=False)])
            for song_row in dict.fromkeys(liked.tolist()):
                rows.append({"user": f"User {u + 1:02d}", "likes": f"{first}, {second}", "song": song_row,
                             "plays": int(rng.integers(1, 30))})
        return pd.DataFrame(rows)

    @property
    def history(self):
        if self._synthetic is None:
            self._synthetic = self.synthetic_history()
            self.plays_table = self._synthetic.pivot_table(index="user", columns="song", values="plays", fill_value=0)
            self.listened = (self.plays_table > 0).astype(float)
        return self._synthetic

    def from_history(self, my_songs, k=3, n=10, skip_user=None):
        """1. find the k listeners most like you (cosine)   2. recommend what they play, weighted by similarity."""
        _ = self.history
        me = np.isin(self.listened.columns, my_songs).astype(float)
        others = self.listened.drop(index=skip_user) if skip_user else self.listened
        knn = NearestNeighbors(n_neighbors=min(k, len(others)), metric="cosine").fit(others.values)
        distance, index = knn.kneighbors([me])
        similarity = pd.Series(1 - distance[0], index=others.index[index[0]])
        similarity = similarity[similarity > 0]
        if similarity.empty:
            return similarity, []
        near = np.log1p(self.plays_table.loc[similarity.index])
        score = near.mul(similarity, axis=0).sum() / similarity.sum()
        score = score[~score.index.isin(my_songs) & (score > 0)].sort_values(ascending=False)
        titles = self.titles.loc[score.index.astype(int)]
        mine = set(self.titles.loc[list(my_songs)])
        score = score[(~titles.isin(mine) & ~titles.duplicated()).values]
        return similarity, score.head(n).index.astype(int).tolist()

    def check_history_knn(self):
        """Hide 5 songs of every synthetic user, recommend from the rest, and see if we find the hidden ones."""
        rng = np.random.default_rng(SEED)
        catalogue = np.array(self.listened.columns) if self.history is not None else None
        rows = []
        for user in self.listened.index:
            liked = self.listened.columns[self.listened.loc[user].values > 0].to_numpy()
            hidden = rng.choice(liked, 5, replace=False)
            shown = [s for s in liked if s not in hidden]
            favourite = set(self.history.loc[self.history["user"] == user, "likes"].iloc[0].split(", "))
            _, picks = self.from_history(shown, skip_user=user)
            random_picks = rng.choice(catalogue, 10, replace=False)
            for name, chosen_songs in [("history_knn", picks), ("random", random_picks)]:
                if len(chosen_songs) == 0:
                    continue
                rows.append({"method": name, "user": user,
                             "favourite genre match": np.mean([bool(favourite & set(self.songs.loc[s, "genres"])) for s in chosen_songs]),
                             "hidden song found": len(set(chosen_songs) & set(hidden)) > 0})
        return pd.DataFrame(rows).groupby("method")[["favourite genre match", "hidden song found"]].mean().round(2)


def run(**_):
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    run_artists(ArtistModels())
    songs = SongRecommender()
    songs.history.to_csv(config.REPORTS / "synthetic_listen_history.csv", index=False)
    songs.check_history_knn().to_csv(config.REPORTS / "recommendation_songs_history_knn.csv")
    print("recommendation done")


if __name__ == "__main__":
    run()
