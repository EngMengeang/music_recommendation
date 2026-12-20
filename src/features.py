import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds
from sklearn.preprocessing import MultiLabelBinarizer, normalize

from . import config
from .config import SEED


def user_space(H, n_components=config.N_COMPONENTS):
    """Squeeze the users x artists matrix into a few numbers per user.

    Returns the user vectors (each scaled to length 1) and `vt`, the directions they were projected on.
    A brand-new listener is placed in the same space with:  normalize(row @ vt.T)
    """
    u, s, vt = svds(H, k=n_components, random_state=SEED)
    return normalize(u * s), vt



def artist_vectors(H):
    """Each artist = who listens to it (its column of the matrix), compressed to a few numbers."""
    u, s, _ = svds(normalize(H.T.tocsr()), k=config.N_COMPONENTS, random_state=SEED)
    return normalize(u * s)


class SongSpace:
    """Songs as vectors: 9 standardised audio features + genre columns times a genre weight."""

    def __init__(self):
        self.songs = pd.read_parquet(config.SPOTIFY / "songs.parquet")
        self.sound = self.songs[[c for c in self.songs.columns if c.startswith("z_")]].values.astype("float32")
        genres = MultiLabelBinarizer().fit_transform(self.songs["genres"]).astype("float32")
        self.genre_table = genres / np.sqrt(genres.sum(axis=1, keepdims=True))     # many genres should not count more
        self.genre_sets = self.songs["genres"].apply(set).values
        self.train_rows = np.where(self.songs["part"] == "train")[0]
        self.valid_rows = np.where(self.songs["part"] == "valid")[0]

    def vectors(self, genre_weight):
        return np.hstack([self.sound, self.genre_table * genre_weight])


# ---------------------------------------------------------------- ranker candidates
def make_pairs(lib, stage, groups, task):
    """One row per (user, artist) candidate with its clues and the true answer (did the user play it next?)."""
    H, F, history = stage.H, stage.F, stage.plays
    share = lib.group_share(H, groups)
    popularity = np.asarray((H > 0).mean(axis=0)).ravel()
    known = (H > 0).toarray()

    candidate = np.zeros((lib.n_users, lib.n_artists), dtype=bool)
    candidate[:, np.argsort(-popularity)[:100]] = True                         # the most popular artists
    best_for_group = np.argsort(-share, axis=1)[:, :100]
    candidate[np.arange(lib.n_users)[:, None], best_for_group[groups]] = True  # the user's group favourites
    candidate = (candidate | known) if task == "all" else (candidate & ~known)
    user, artist = np.nonzero(candidate)

    table = pd.DataFrame({"user": user, "artist": artist, "group_share": share[groups[user], artist],
                          "popularity": popularity[artist]})
    if task == "all":
        by_user = history.groupby("user")
        newest_ninth = history[by_user.cumcount(ascending=False) < by_user["user"].transform("size") // 9]
        last_play = history.groupby(["user", "col"])["timestamp"].max()
        end_of_history = by_user["timestamp"].max()
        days = (end_of_history.reindex(last_play.index.get_level_values("user")).values - last_play.values) / np.timedelta64(1, "D")
        days = pd.Series(days, index=last_play.index).reindex(pd.MultiIndex.from_arrays([user, artist])).fillna(10000).values
        table["plays"] = H.toarray()[user, artist]
        table["recent_plays"] = lib.log_counts(newest_ninth).toarray()[user, artist]
        table["days_since"] = np.log1p(days)
    table["label"] = F.toarray()[user, artist]
    return table


def feature_names(table):
    return [c for c in table.columns if c not in ("user", "artist", "label")]


def to_score_matrix(lib, table, predictions):
    scores = np.full((lib.n_users, lib.n_artists), -1e9, dtype="float32")      # non-candidates never win
    scores[table["user"], table["artist"]] = predictions
    return scores
