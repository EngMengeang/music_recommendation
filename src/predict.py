import json

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from . import config
from .recommender import RANKERS, ArtistModels, SongRecommender

# name shown to people -> (name in the results, one-line explanation)
METHODS = {
    "Logistic Regression": ("logistic", "Learns which clues predict a replay: your own history plus your group."),
    "Random Forest": ("random_forest", "Same clues as Logistic Regression, with a tree-based model."),
    "K-means group": ("kmeans_groups", "What listeners in your K-means group play."),
    "GMM group (hard)": ("gmm_groups", "What listeners in your most likely GMM group play."),
    "GMM group (soft)": ("gmm_soft", "A blend of the GMM groups, weighted by how much you belong to each."),
    "Most played by you": ("own_history", "Baseline: your own most played artists."),
    "Most popular": ("popularity", "Baseline: the same artists for everyone."),
}
GROUP_METHODS = {"kmeans_groups", "gmm_groups", "gmm_soft"}


def models_ready():
    """True when `python -m src.train cluster` has been run."""
    return (config.MODELS / "chosen.json").exists() and (config.MODELS / "song_clusters.parquet").exists()


class ArtistService:
    """Artist recommendations from the test stage (the model has seen each user's train + valid history)."""

    def __init__(self):
        self.models = ArtistModels()
        self.lib = self.models.lib
        self.stage = self.models.stages["test"]
        self.chosen = self.models.chosen
        self.kmeans = joblib.load(config.MODELS / "kmeans_users_test.joblib")
        self.gmm = joblib.load(config.MODELS / "gmm_users_test.joblib")
        self.vt = np.load(config.MODELS / "projection_test.npz")["vt"]
        self.share = self.lib.group_share(self.stage.H, self.stage.groups)                      # K-means groups x artists
        self.gmm_share = self.lib.group_share(self.stage.H, self.stage.gmm_groups, self.gmm.n_components)
        self.names = np.array(self.lib.column_names)

    # ---- listeners ----
    @property
    def listeners(self):
        """Listeners that can be chosen (the ones with enough history to be scored)."""
        users = self.lib.users
        return users[users["enough_history"]].assign(group=self.stage.groups[users["enough_history"].values])

    def top_played(self, user, n=8):
        row = self.stage.H.getrow(user)
        order = np.argsort(-row.data)[:n]
        return pd.DataFrame({"artist": self.names[row.indices[order]], "plays (log)": row.data[order].round(2)})

    def group_label(self, group, n=3):
        """A group has no name, so call it by its three most typical artists."""
        return ", ".join(self.names[np.argsort(-self.share[group])[:n]])

    def group_size(self, group):
        return int((self.stage.groups == group).sum())

    def group_top(self, group, n=10):
        top = np.argsort(-self.share[group])[:n]
        return pd.DataFrame({"artist": self.names[top], "share of group": self.share[group][top].round(3)})

    def listener_map(self):
        """Every listener as a point on a 2-D map (PCA of the listener vectors), with K-means group and GMM group."""
        if not hasattr(self, "_map"):
            from sklearn.decomposition import PCA
            xy = PCA(n_components=2, random_state=config.SEED).fit_transform(np.load(config.MODELS / "user_vectors_test.npy"))
            self._map = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "kmeans_group": self.stage.groups,
                                      "gmm_group": self.stage.gmm_groups}, index=self.lib.users.index)
        return self._map

    def group_sizes(self, model="kmeans"):
        groups = self.stage.groups if model == "kmeans" else self.stage.gmm_groups
        return pd.Series(groups).value_counts().sort_index()

    # ---- recommendations ----
    def _scores(self, method, new_only):
        task = "new" if new_only else "all"
        return self.models.scores(method, task, "test")

    def recommend(self, user, method="logistic", new_only=False, n=10):
        """Top n artists for a listener. Artists they already play are removed when new_only."""
        scores = self._scores(method, new_only)[user].astype(float).copy()
        played = self.stage.H.getrow(user).indices
        if new_only:
            scores[played] = -np.inf
        top = np.argsort(-scores)[:n]
        known = np.zeros(len(scores), dtype=bool)
        known[played] = True
        return pd.DataFrame({"rank": np.arange(1, len(top) + 1), "artist": self.names[top], "score": scores[top],
                             "already played": known[top]})

    def actually_played_next(self, user):
        """What the listener really played in the test period (the answer key), as a set of artist names."""
        return set(self.names[self.stage.F.getrow(user).indices])

    # ---- brand-new listener ----
    def find_artists(self, text, limit=8):
        """Artist names containing the text, most popular first (only artists the models know)."""
        popularity = np.asarray((self.stage.H > 0).sum(axis=0)).ravel()
        hits = np.where(pd.Series(self.names).str.lower().str.contains(text.lower(), regex=False).values)[0]
        ordered = self.names[hits[np.argsort(-popularity[hits], kind="stable")]]
        return list(dict.fromkeys(ordered))[:limit]               # two artists can share a name: show it once

    def place_new_listener(self, artist_names):
        """Put someone who is not in the data into the same space as everybody else.

        Returns the K-means group and the GMM probability of every group.
        """
        row = np.zeros(self.lib.n_artists)
        columns = np.where(np.isin(self.names, list(artist_names)))[0]
        row[columns] = np.log(2)                                   # one play = log(1 + 1)
        vector = normalize((row @ self.vt.T).reshape(1, -1))
        group = self.kmeans.predict(vector.astype(self.kmeans.cluster_centers_.dtype))[0]    # same precision as the fitted model
        return int(group), self.gmm.predict_proba(vector.astype(self.gmm.means_.dtype))[0], columns

    def recommend_new_listener(self, artist_names, method="kmeans_groups", n=10):
        """Group-based recommendations for a typed-in taste. Only the group methods can work without a history."""
        group, probabilities, columns = self.place_new_listener(artist_names)
        if method == "gmm_soft":
            scores = probabilities @ self.gmm_share
        elif method == "gmm_groups":
            scores = self.gmm_share[int(probabilities.argmax())]
        else:
            scores = self.share[group]
        scores = scores.astype(float).copy()
        scores[columns] = -np.inf                                  # do not recommend what they just told us
        top = np.argsort(-scores)[:n]
        return group, probabilities, pd.DataFrame({"rank": np.arange(1, len(top) + 1), "artist": self.names[top],
                                                   "score": scores[top]})


class SongService(SongRecommender):
    """Song recommendations. cluster_model: 'kmeans' or 'gmm'."""

    def cluster_ids(self):
        return sorted(self.songs[self.cluster_column].unique())

    def cluster_summary(self, cluster, examples=8):
        """Size, most common genres and the most popular songs of one song cluster."""
        members = self.songs[self.songs[self.cluster_column] == cluster]
        genres = members["genres"].explode().value_counts().head(5)
        top = members.sort_values("popularity", ascending=False).drop_duplicates(["track_name", "artists"]).head(examples)
        return {"size": len(members), "genres": (genres / len(members)).round(2), "examples": top[["track_name", "artists", "genres"]]}

    def describe(self, song):
        row = self.songs.iloc[song]
        return {"track": row["track_name"], "artists": row["artists"], "genres": ", ".join(row["genres"][:4]),
                "cluster": int(row[self.cluster_column])}


def read_report(name):
    """A table written by `train recommend` / `train evaluate`, or None when it is not there yet."""
    path = config.REPORTS / name
    return pd.read_csv(path) if path.exists() else None


def chosen_settings():
    return json.load(open(config.MODELS / "chosen.json"))
