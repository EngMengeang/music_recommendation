"""Things the pages share: project paths, loading the models and small helpers."""
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # keeps the laptop cool
os.environ["OMP_NUM_THREADS"] = "1"

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
import streamlit as st

import content_kmeans as ck
import history_knn as hk
import methods as m
import ranker as rk
from common import CACHE, RESULTS, TASKS, Data, best_settings, top10

# name shown in the app -> name in the saved results
MODELS = {"Logistic Regression": "logistic", "Random Forest": "random_forest", "K-means": "kmeans_groups"}


# ---------- artists (Last.fm) ----------
@st.cache_data(show_spinner=False)
def artist_names():
    return pd.read_parquet(CACHE / "names.parquet")["artist_name"].tolist()


@st.cache_resource(show_spinner="Training this model (only the first time you choose it)...")
def artist_model(model_name):
    """The data and, for every user, the top 10 artists ('all' and 'new')."""
    data = Data("test")  # models learn from the older 90% of each user's history
    learn_data = Data("valid") if model_name != "kmeans_groups" else None
    top = {}
    for task, new_only in TASKS.items():
        if model_name == "kmeans_groups":  # recommend what the user's group plays
            scores = m.kmeans_groups(data, **best_settings(model_name, task))
        else:  # ranker: learn on the valid part, then score every candidate
            learn = rk.make_pairs(learn_data, rk.part_scores(learn_data, task), task)
            final = rk.make_pairs(data, rk.part_scores(data, task), task)
            columns = rk.features(learn)
            model = rk.RANKERS[model_name]().fit(learn[columns], learn["label"])
            scores = rk.to_matrix(data.shape, final, model.predict_proba(final[columns])[:, 1])
        top[task] = top10(scores, data.R, new_only)
    return data, top


def test_scores(model_name):
    """The saved test scores of one model."""
    table = pd.read_csv(RESULTS / "leaderboard.csv")
    return table[table["method"] == model_name].set_index("task")


# ---------- songs (Spotify) ----------
@st.cache_resource(show_spinner="Grouping 89,740 songs with K-means (only the first time)...")
def song_model():
    tracks = ck.load_tracks()
    vectors = ck.make_vectors(tracks)
    labels = ck.cluster(vectors).labels_
    return tracks, vectors, labels, hk.load_history(tracks)


def song_label(tracks, i):
    song = tracks.loc[i]
    return f"{song['track_name']}  —  {song['artists'].replace(';', ', ')}"


def fill(key, value):
    """Used by the example buttons."""
    st.session_state[key] = value
