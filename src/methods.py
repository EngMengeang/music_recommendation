"""Every recommendation method. Each one returns a score for every (user, artist) pair."""
import numpy as np
from scipy.sparse import csr_matrix, diags
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF, TruncatedSVD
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


# ---------- baselines ----------
def popular(data):
    listeners = np.bincount(data.R.indices, minlength=data.shape[1]).astype("float32")
    return np.tile(listeners, (data.shape[0], 1))


def favourites(data):
    return dense(data.R)


def recent_favourites(data, half_life):
    """Favourites, but a play counts half as much every `half_life` days."""
    p = data.plays
    last = p.groupby("user")["time"].transform("max")
    age = (last - p["time"]).values / 86400
    weights = (0.5 ** (age / half_life)).astype("float32")
    return dense(data.matrix(p, weights)) + 1e-6 * dense(data.R)


def last_plays_favourites(data, n):
    """The most played artists among the user's last n plays."""
    p = data.plays
    from_end = p.groupby("user").cumcount(ascending=False)
    return dense(data.matrix(p[from_end < n])) + 1e-6 * dense(data.R)


def next_artist(data, n):
    """Sequence model (Markov chain): which artist usually comes after the ones just played?"""
    p = data.plays
    artist, user = p["artist"].values, p["user"].values
    change = (user[1:] == user[:-1]) & (artist[1:] != artist[:-1])
    size = data.shape[1]
    steps = csr_matrix((np.ones(change.sum(), "float32"), (artist[:-1][change], artist[1:][change])), shape=(size, size))
    steps = normalize(steps, norm="l1")
    recent = data.matrix(p[p.groupby("user").cumcount(ascending=False) < n])
    return dense(normalize(recent, norm="l1") @ steps)


# ---------- neighbours ----------
def user_knn(data, k, weight):
    """Recommend what the k most similar users play."""
    X = weigh(data.R, weight)
    N = normalize(X)
    sim = dense(N @ N.T)
    np.fill_diagonal(sim, 0)
    cut = -np.partition(-sim, k - 1, axis=1)[:, k - 1]
    sim[sim < cut[:, None]] = 0
    return dense(N.T @ sim.T).T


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


def item_knn(data, k, weight, n_items=10000):
    """'People who play this also play that'. Uses the n_items most listened artists."""
    items = top_artists(data, n_items)
    X = weigh(data.R, weight)[:, items].tocsr()
    N = normalize(X, axis=0)
    S = dense(N.T @ N)
    np.fill_diagonal(S, 0)
    W = keep_best(S, k).T
    return spread(np.asarray(X @ W, dtype="float32"), items, data.shape)


def rp3beta(data, alpha, beta, k, n_items=10000):
    """Random walk user -> artist -> user -> artist, with a penalty for very popular artists."""
    items = top_artists(data, n_items)
    X = weigh(data.R, "log")[:, items].tocsr()
    to_item = normalize(X, norm="l1")
    to_user = normalize(X.T.tocsr(), norm="l1")
    to_item.data **= alpha
    to_user.data **= alpha
    W = dense(to_user @ to_item)
    np.fill_diagonal(W, 0)
    listeners = np.bincount(X.indices, minlength=len(items)).astype("float32")
    W /= np.maximum(listeners, 1) ** beta
    W = keep_best(W, k)
    return spread(np.asarray(X @ W, dtype="float32"), items, data.shape)


def ease(data, lam, weight):
    """EASE (a linear model over artists). Solved through the small user x user matrix, so it is fast."""
    X = weigh(data.R, weight).astype("float64")
    K = (X @ X.T).toarray() + lam * np.eye(data.shape[0])
    Xd = X.toarray()
    KX = np.linalg.solve(K, Xd)
    diagonal = (1 - np.einsum("ui,ui->i", Xd, KX)) / lam
    return (Xd - KX / diagonal).astype("float32")


# ---------- matrix factorisation ----------
def pure_svd(data, factors, weight):
    X = weigh(data.R, weight)
    svd = TruncatedSVD(n_components=factors, random_state=42)
    users = svd.fit_transform(X)
    return (users @ svd.components_).astype("float32")


def nmf(data, factors, weight):
    model = NMF(n_components=factors, init="nndsvda", max_iter=100, random_state=42)
    users = model.fit_transform(weigh(data.R, weight))
    return (users @ model.components_).astype("float32")


def factor_scores(model):
    return np.asarray(model.user_factors @ model.item_factors.T, dtype="float32")


def als(data, factors, alpha, reg=0.1, iterations=15, weight="log"):
    from implicit.als import AlternatingLeastSquares

    model = AlternatingLeastSquares(factors=factors, regularization=reg, iterations=iterations, random_state=42, num_threads=1)
    model.fit(weigh(data.R, weight) * alpha, show_progress=False)
    return factor_scores(model)


def bpr(data, factors, rate, reg, iterations):
    """Bayesian Personalised Ranking: learns 'played' should rank above 'not played'."""
    from implicit.cpu.bpr import BayesianPersonalizedRanking

    model = BayesianPersonalizedRanking(factors=factors, learning_rate=rate, regularization=reg,
                                        iterations=iterations, random_state=42, num_threads=1)
    model.fit(weigh(data.R, "binary"), show_progress=False)
    return factor_scores(model)


def logistic_mf(data, factors, alpha, iterations):
    from implicit.cpu.lmf import LogisticMatrixFactorization

    model = LogisticMatrixFactorization(factors=factors, iterations=iterations, random_state=42, num_threads=1)
    model.fit(weigh(data.R, "log") * alpha, show_progress=False)
    return factor_scores(model)


# ---------- neural network ----------
def autoencoder(data, hidden, latent, epochs, n_items=20000):
    """Mult-DAE: a neural net that rebuilds a user's artist list from a partly hidden copy."""
    import torch

    torch.manual_seed(42)
    torch.set_num_threads(1)
    items = top_artists(data, n_items)
    X = torch.tensor(dense(weigh(data.R, "log")[:, items]))
    x = torch.nn.functional.normalize(X)
    target = X / X.sum(1, keepdim=True).clamp(min=1e-9)
    net = torch.nn.Sequential(
        torch.nn.Dropout(0.5), torch.nn.Linear(len(items), hidden), torch.nn.Tanh(),
        torch.nn.Linear(hidden, latent), torch.nn.Tanh(),
        torch.nn.Linear(latent, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, len(items)))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    for _ in range(epochs):
        net.train()
        for batch in torch.randperm(len(x)).split(128):
            opt.zero_grad()
            loss = -(torch.log_softmax(net(x[batch]), 1) * target[batch]).sum(1).mean()
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return spread(net(x).numpy(), items, data.shape)


# ---------- combining ----------
def rank_score(scores, depth=500):
    """Turn any score into 1/(rank+10) for each user's top artists, so methods can be added together."""
    best = np.argpartition(-scores, depth, axis=1)[:, :depth]
    order = np.argsort(-np.take_along_axis(scores, best, axis=1), axis=1, kind="stable")
    best = np.take_along_axis(best, order, axis=1)
    out = np.zeros_like(scores)
    np.put_along_axis(out, best, (1 / (np.arange(depth) + 10)).astype("float32")[None, :], axis=1)
    return out
