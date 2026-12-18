"""Step 2: recommend from listening history with KNN and cosine similarity.

The history is SYNTHETIC (made up): 15 users, each liking two genres.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

import content_kmeans as ck

FILE = Path(__file__).resolve().parent.parent / "data" / "synthetic" / "listen_history.csv"
GENRES = ["pop", "rock", "hip-hop", "k-pop", "edm", "acoustic"]


def make_history(tracks, users=15, seed=42):
    """Invent a listening history: mostly the first favourite genre, some of the second."""
    rng = np.random.default_rng(seed)
    pools = {}
    for genre in GENRES:  # the 30 most popular songs of each genre
        songs = tracks[tracks["genres"].apply(lambda g: genre in g)].sort_values("popularity", ascending=False)
        pools[genre] = songs[~songs["track_name"].str.lower().duplicated()].head(30).index.to_numpy()
    everything = np.unique(np.concatenate(list(pools.values())))

    rows = []
    for u in range(users):
        first, second = GENRES[u % 6], GENRES[(u + 1 + u // 6) % 6]
        picks = np.concatenate([rng.choice(pools[first], 18, replace=False),
                                rng.choice(pools[second], 10, replace=False),
                                rng.choice(everything, 2, replace=False)])   # a bit of randomness
        for song in dict.fromkeys(picks.tolist()):
            s = tracks.loc[song]
            rows.append({"user": f"User {u + 1:02d}", "likes": f"{first}, {second}", "track_id": s["track_id"],
                         "track_name": s["track_name"], "artists": s["artists"], "plays": int(rng.integers(1, 30))})
    return pd.DataFrame(rows)


def load_history(tracks):
    """Read the CSV (create it the first time). Adds `song` = row number in `tracks`."""
    if not FILE.exists():
        FILE.parent.mkdir(parents=True, exist_ok=True)
        make_history(tracks).to_csv(FILE, index=False)
    history = pd.read_csv(FILE)
    number = pd.Series(tracks.index, index=tracks["track_id"])
    history["song"] = history["track_id"].map(number)
    return history


def match_songs(tracks, vectors, history, names):
    """Turn typed names into songs. If nobody listened to a song, use the closest-sounding one that someone did."""
    known = history["song"].unique()
    matched = []
    for text in names:
        found = ck.search(tracks, text, limit=50)
        if found.empty:
            matched.append({"typed": text, "song": None, "used": None})
            continue
        # prefer a version that is already in someone's history
        in_history = [i for i in found.index if i in known and (title(found.loc[i, "track_name"]) == title(text)
                                                                 or found.loc[i, "exact"] == found["exact"].iloc[0])]
        song = in_history[0] if in_history else found.index[0]
        used = song
        if song not in known:
            used = known[np.argmin(np.linalg.norm(vectors[known] - vectors[song], axis=1))]
        matched.append({"typed": text, "song": int(song), "used": int(used)})
    return matched


def title(name):
    """'Song - 2018 Remaster' and 'Song (feat. X)' count as the same as 'Song'."""
    return name.lower().split(" - ")[0].split(" (")[0].strip()


def recommend(tracks, history, songs, k=3, n=10):
    """1. find the k users most similar to you (cosine)  2. recommend what they listen to."""
    plays = history.pivot_table(index="user", columns="song", values="plays", fill_value=0)
    listened = (plays > 0).astype(float)
    me = np.isin(listened.columns, songs).astype(float)

    knn = NearestNeighbors(n_neighbors=min(k, len(listened)), metric="cosine").fit(listened.values)
    distance, index = knn.kneighbors([me])
    similarity = 1 - distance[0]
    keep = similarity > 0
    neighbours = pd.Series(similarity[keep], index=listened.index[index[0][keep]])
    if neighbours.empty:
        return neighbours, pd.DataFrame()

    # score = how much the neighbours play it, more weight for more similar neighbours
    near = plays.loc[neighbours.index]
    score = np.log1p(near).mul(neighbours, axis=0).sum() / neighbours.sum()
    score = score[~score.index.isin(songs) & (score > 0)].sort_values(ascending=False)

    # do not suggest another copy of a song you typed, or the same song twice
    titles = tracks.loc[score.index.astype(int), "track_name"].map(title)
    mine = set(tracks.loc[list(songs), "track_name"].map(title))
    score = score[(~titles.isin(mine) & ~titles.duplicated()).values].head(n)
    who = [", ".join(near.index[near[s] > 0]) for s in score.index]
    return neighbours, pd.DataFrame({"song": score.index.astype(int), "score": score.values.round(2), "listened_by": who})
