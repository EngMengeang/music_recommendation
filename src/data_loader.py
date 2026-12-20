import urllib.request

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from . import config


# ---------------------------------------------------------------- raw files
def download_raw():
    """Download any missing raw file once (about 470 MB in total)."""
    config.RAW.mkdir(parents=True, exist_ok=True)
    files = {config.RAW / f"{name}.parquet": config.LASTFM_URL.format(name) for name in ["train", "valid", "test"]}
    files[config.RAW / "spotify_tracks.csv"] = config.SPOTIFY_URL
    for path, url in files.items():
        if path.exists():
            continue
        print("downloading", path.name, "...")
        partial = path.with_suffix(path.suffix + ".part")     # a failed download leaves no broken file behind
        urllib.request.urlretrieve(url, partial)
        partial.rename(path)


# ---------------------------------------------------------------- preprocessed data
class Stage:
    """One evaluation stage.

    valid: learn from train, answers = valid.      test: learn from train + valid, answers = test.
    H = log(1 + plays) of what the user already played, F = 1 where the user played the artist next.
    """

    def __init__(self, name, plays, H, F):
        self.name, self.plays, self.H, self.F = name, plays, H, F


class Lastfm:
    """The preprocessed listening data, restricted to the artists the models may use."""

    def __init__(self):
        plays = pd.read_parquet(config.LASTFM / "plays.parquet")          # user, artist, timestamp, part
        self.users = pd.read_parquet(config.LASTFM / "users.parquet")     # one row per user (index = user id)
        self.artists = pd.read_parquet(config.LASTFM / "artists.parquet")
        self.kept = np.load(config.LASTFM / "kept_artist_ids.npy")        # artists with enough train listeners
        self.artist_name = self.artists.set_index("artist")["artist_name"]

        column_of = np.full(self.artists["artist"].max() + 1, -1)          # column number = position in `kept`
        column_of[self.kept] = np.arange(len(self.kept))
        plays["col"] = column_of[plays["artist"].values]
        self.plays = plays[plays["col"] >= 0].copy()

        self.n_users, self.n_artists = len(self.users), len(self.kept)
        self.judged = self.users["enough_history"].values                  # short histories are not scored

    # ---- names ----
    def name_of(self, column):
        """Artist name for a column number."""
        return self.artist_name[self.kept[column]]

    @property
    def column_names(self):
        return [self.name_of(c) for c in range(self.n_artists)]

    # ---- matrices ----
    def log_counts(self, df):
        """Users x artists matrix. Each cell is log(1 + number of plays)."""
        matrix = csr_matrix((np.ones(len(df), dtype="float32"), (df["user"].values, df["col"].values)),
                            shape=(self.n_users, self.n_artists))
        matrix.sum_duplicates()
        matrix.data = np.log1p(matrix.data)
        return matrix

    def played_matrix(self, df):
        """Same shape, 1 = the user played the artist at least once."""
        matrix = self.log_counts(df)
        matrix.data[:] = 1
        return matrix

    def stage(self, name):
        learn, answer = (["train"], "valid") if name == "valid" else (["train", "valid"], "test")
        history = self.plays[self.plays["part"].isin(learn)]
        return Stage(name, history, self.log_counts(history), self.played_matrix(self.plays[self.plays["part"] == answer]))

    # ---- groups ----
    def group_share(self, H, groups, n_groups=None):
        """For each group: the share of its users who played each artist (an empty group gets zeros)."""
        n_groups = n_groups or groups.max() + 1
        played = (H > 0).astype("float32").tocsr()
        rows = [np.asarray(played[groups == g].mean(axis=0)).ravel() if (groups == g).any()
                else np.zeros(self.n_artists, dtype="float32") for g in range(n_groups)]
        return np.vstack(rows)

    # ---- scoring ----
    def top10(self, scores, H, new_only):
        """The 10 best-scored artists per user (never an already played one when new_only)."""
        scores = scores.copy()
        if new_only:
            rows, cols = H.nonzero()
            scores[rows, cols] = -np.inf
        best = np.argpartition(-scores, 10, axis=1)[:, :10]
        order = np.argsort(-np.take_along_axis(scores, best, axis=1), axis=1, kind="stable")
        return np.take_along_axis(best, order, axis=1)

    def evaluate(self, scores, H, F, new_only):
        """precision@10, hit@10 and ndcg@10 for a users x artists score matrix, plus precision per user."""
        truth = F.astype("float32")
        if new_only:
            truth = truth - truth.multiply(H > 0)
        truth = truth.tocsr()
        truth.eliminate_zeros()

        best = self.top10(scores, H, new_only)
        rows = np.repeat(np.arange(self.n_users), 10)
        hits = np.asarray(truth[rows, best.ravel()]).reshape(-1, 10)

        answers = np.diff(truth.indptr)                       # how many right answers each user has
        judged = (answers > 0) & self.judged
        discount = 1 / np.log2(np.arange(10) + 2)             # a hit near the top is worth more
        ideal = np.cumsum(discount)[np.minimum(answers[judged], 10) - 1]

        precision = np.full(self.n_users, np.nan)
        precision[judged] = hits[judged].sum(axis=1) / 10
        metrics = {"precision@10": np.nanmean(precision),
                   "hit@10": (hits[judged].sum(axis=1) > 0).mean(),
                   "ndcg@10": ((hits[judged] * discount).sum(axis=1) / ideal).mean(),
                   "users": int(judged.sum())}
        return metrics, precision
