"""K-means. It returns a score for every (user, artist) pair."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

LOW = -1e9  # score for artists a method does not consider


def weigh(R, kind):
    """Different ways to turn play counts into numbers."""
    X = R.copy()
    if kind == "binary":
        X.data[:] = 1
    elif kind == "log":
        X.data = np.log1p(X.data)
    elif kind in ("tfidf", "bm25"):
        listeners = np.bincount(X.indices, minlength=X.shape[1])
        idf = np.log(1 + X.shape[0] / (1 + listeners)).astype("float32")
        if kind == "tfidf":
            X.data = np.log1p(X.data)
        else:  # BM25: repeated plays count less and less; heavy listeners are scaled down
            length = np.asarray(R.sum(axis=1)).ravel()
            norm = 0.25 + 0.75 * length / length.mean()
            per_play = np.repeat(norm, np.diff(X.indptr))
            X.data = X.data * 101 / (100 * per_play + X.data)
        X.data *= idf[X.indices]
    return X.astype("float32")


def dense(m):
    return np.asarray(m.todense() if hasattr(m, "todense") else m, dtype="float32")


def kmeans_groups(data, k):
    """Recommend what the user's K-means group plays."""
    X = normalize(weigh(data.R, "log"))
    vectors = normalize(TruncatedSVD(n_components=50, random_state=42).fit_transform(X))
    groups = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(vectors)
    played = (data.R > 0).astype("float32")
    share = np.vstack([np.asarray(played[groups == g].mean(axis=0)).ravel() for g in range(k)])
    return share[groups].astype("float32")


def rank_score(scores, depth=500):
    """Turn any score into 1/(rank+10) for each user's top artists, so methods can be added together."""
    best = np.argpartition(-scores, depth, axis=1)[:, :depth]
    order = np.argsort(-np.take_along_axis(scores, best, axis=1), axis=1, kind="stable")
    best = np.take_along_axis(best, order, axis=1)
    out = np.zeros_like(scores)
    np.put_along_axis(out, best, (1 / (np.arange(depth) + 10)).astype("float32")[None, :], axis=1)
    return out
