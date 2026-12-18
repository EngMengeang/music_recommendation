"""Content-based song recommendation: K-means clusters, then Euclidean distance inside the cluster."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

DATA = Path(__file__).resolve().parent.parent / "data" / "raw" / "clean_track.csv"

# what the song sounds like
FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness",
            "instrumentalness", "liveness", "valence", "tempo"]
GENRE_WEIGHT = 3   # makes genre about as important as the sound
K = 100            # number of clusters: silhouette stops rising around here (see the notebook)


def load_tracks():
    """One row per song. A song listed under several genres keeps all of them."""
    rows = pd.read_csv(DATA)
    genres = rows.groupby("track_id")["track_genre"].agg(lambda g: sorted(set(g)))
    tracks = rows.drop_duplicates("track_id").reset_index(drop=True)
    tracks["genres"] = tracks["track_id"].map(genres)
    return tracks


def make_vectors(tracks, genre_weight=GENRE_WEIGHT):
    """Turn every song into numbers: scaled audio features + genre columns."""
    audio = StandardScaler().fit_transform(tracks[FEATURES])
    genre = MultiLabelBinarizer().fit_transform(tracks["genres"]).astype("float32")
    genre /= np.sqrt(genre.sum(axis=1, keepdims=True))   # many genres should not count more
    return np.hstack([audio, genre * genre_weight]).astype("float32")


def cluster(vectors, k=K):
    return KMeans(n_clusters=k, n_init=4, random_state=42).fit(vectors)


def search(tracks, text, limit=30):
    """Songs whose name (or 'name artist') contains the text, most popular first."""
    text = text.strip().lower()
    if not text:
        return tracks.iloc[:0]
    name = tracks["track_name"].str.lower()
    found = name.str.contains(text, regex=False) | (name + " " + tracks["artists"].str.lower()).str.contains(text, regex=False)
    matches = tracks[found].assign(exact=name[found] == text)
    matches = matches.sort_values(["exact", "popularity"], ascending=False)
    return matches.drop_duplicates(["track_name", "artists"]).head(limit)


def recommend(tracks, vectors, labels, song, n=10):
    """The n songs closest to `song` (Euclidean distance) among songs in the same cluster."""
    members = np.flatnonzero(labels == labels[song])
    distance = np.linalg.norm(vectors[members] - vectors[song], axis=1)
    names, artists = tracks["track_name"].values, tracks["artists"].values

    used = {names[song].lower()}   # skip other copies of the same song
    picked = []
    for i in np.argsort(distance, kind="stable"):
        title = names[members[i]].lower()
        if members[i] == song or title in used:
            continue
        used.add(title)
        picked.append((members[i], distance[i]))
        if len(picked) == n:
            break

    result = tracks.iloc[[p[0] for p in picked]][["track_name", "artists", "genres", "popularity"]].copy()
    result["distance"] = [round(float(p[1]), 3) for p in picked]
    return result
