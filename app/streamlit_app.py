"""Demo app.  Run:  streamlit run app/streamlit_app.py"""
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # keeps the laptop cool
os.environ["OMP_NUM_THREADS"] = "1"

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd
import streamlit as st

import methods as m
import ranker as rk
from common import CACHE, RESULTS, TASKS, Data, best_settings, top10


# name shown in the app -> name in the saved results
MODELS = {"Logistic Regression": "logistic", "Random Forest": "random_forest", "K-means": "kmeans_groups"}


@st.cache_data
def load_names():
    return pd.read_parquet(CACHE / "names.parquet")["artist_name"].tolist()


@st.cache_resource(show_spinner="Training this model (only the first time you choose it)...")
def load(model_name):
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


def show(artists, names, played_later=None):
    table = pd.DataFrame({"Artist": [names[a] for a in artists]}, index=range(1, len(artists) + 1))
    if played_later is not None:
        table["Played later?"] = ["✅" if a in played_later else "—" for a in artists]
    st.table(table)


st.set_page_config(page_title="Music Recommender", page_icon="🎵", layout="wide")
st.title("🎵 Music Recommender")
st.caption("Built on Last.fm 1K listening history: 992 users and 83,905 artists.")

choice = st.radio("Model", list(MODELS), horizontal=True)
data, top = load(MODELS[choice])
names = load_names()

scores = test_scores(MODELS[choice])
a, b, c, d = st.columns(4)
a.metric("Precision@10, any artist", f"{scores.loc['all', 'precision@10']:.3f}")
b.metric("Hit@10, any artist", f"{scores.loc['all', 'hit@10']:.3f}")
c.metric("Precision@10, new artists", f"{scores.loc['new', 'precision@10']:.3f}")
d.metric("Hit@10, new artists", f"{scores.loc['new', 'hit@10']:.3f}")

user = st.number_input("User number", min_value=0, max_value=data.shape[0] - 1, value=0, step=1)
history = data.R[user]
later = set(data.future[user].indices)

left, middle, right = st.columns(3)
with left:
    st.subheader("Listens to most")
    show(history.indices[np.argsort(-history.data)][:10], names)
with middle:
    st.subheader("Discover new artists")
    st.caption(f"{choice}. Never played before.")
    show(top["new"][user], names, later)
with right:
    st.subheader("Likely to play next")
    st.caption(f"{choice}.")
    show(top["all"][user], names, later)
st.info("✅ means the user really played that artist in the newest 10% of their history, "
        "which the models did not see.")
