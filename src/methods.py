"""KNN and K-means. Each one returns a score for every (user, artist) pair."""
import numpy as np
from scipy.sparse import csr_matrix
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


def user_knn(data, k, weight):
    """Recommend what the k most similar users play."""
    X = weigh(data.R, weight)
    N = normalize(X)
    sim = dense(N @ N.T)
    np.fill_diagonal(sim, 0)
    cut = -np.partition(-sim, k - 1, axis=1)[:, k - 1]
    sim[sim < cut[:, None]] = 0
    return dense(N.T @ sim.T).T


def item_knn(data, k, weight, n_items=10000):
    """'People who play this also play that'. Uses the n_items most listened artists."""
    items = top_artists(data, n_items)
    X = weigh(data.R, weight)[:, items].tocsr()
    N = normalize(X, axis=0)
    S = dense(N.T @ N)
    np.fill_diagonal(S, 0)
    W = keep_best(S, k).T
    return spread(np.asarray(X @ W, dtype="float32"), items, data.shape)


def kmeans_groups(data, k):
    """Recommend what the user's K-means group plays."""
    X = normalize(weigh(data.R, "log"))
    vectors = normalize(TruncatedSVD(n_components=50, random_state=42).fit_transform(X))
    groups = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(vectors)
    played = (data.R > 0).astype("float32")
    share = np.vstack([np.asarray(played[groups == g].mean(axis=0)).ravel() for g in range(k)])
    return share[groups].astype("float32")


def top_artists(data, n):
    listeners = np.bincount(data.R.indices, minlength=data.shape[1])
    return np.argsort(-listeners, kind="stable")[:n]


def keep_best(S, k):
    """In every row keep only the k largest values."""
    cut = -np.partition(-S, k - 1, axis=1)[:, k - 1]
    S[S < cut[:, None]] = 0
    return S


def spread(part, items, shape):
    full = np.full(shape, LOW, dtype="float32")
    full[:, items] = part
    return full


def rank_score(scores, depth=500):
    """Turn any score into 1/(rank+10) for each user's top artists, so methods can be added together."""
    best = np.argpartition(-scores, depth, axis=1)[:, :depth]
    order = np.argsort(-np.take_along_axis(scores, best, axis=1), axis=1, kind="stable")
    best = np.take_along_axis(best, order, axis=1)
    out = np.zeros_like(scores)
    np.put_along_axis(out, best, (1 / (np.arange(depth) + 10)).astype("float32")[None, :], axis=1)
    return out
