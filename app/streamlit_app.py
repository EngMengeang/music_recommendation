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
from sklearn.preprocessing import normalize

import methods as m
import ranker as rk
from common import CACHE, RESULTS, TASKS, Data, top10


def best_ranker(task):
    """The ranker with the best valid score (see notebooks/02_rankers.ipynb)."""
    table = pd.read_csv(RESULTS / "02_rankers.csv")
    table = table[(table["task"] == task) & (table["split"] == "valid")]
    return table.loc[table["precision@10"].idxmax(), "method"]


@st.cache_resource(show_spinner="Training the models (a few minutes, only the first time)...")
def load():
    learn_data, data = Data("valid"), Data("test")
    top, used = {}, {}
    for task, new_only in TASKS.items():
        used[task] = best_ranker(task)
        learn = rk.make_pairs(learn_data, rk.part_scores(learn_data, task), task)
        final = rk.make_pairs(data, rk.part_scores(data, task), task)
        columns = rk.features(learn)
        model = rk.RANKERS[used[task]]().fit(learn[columns], learn["label"])
        predictions = model.predict_proba(final[columns])[:, 1]
        top[task] = top10(rk.to_matrix(data.shape, final, predictions), data.R, new_only)

    # similar artists, for someone who is not in the dataset (item-KNN with cosine similarity)
    popular = m.top_artists(data, 10000)
    similar = normalize(m.weigh(data.R, "log")[:, popular].tocsr(), axis=0).tocsc()

    names = pd.read_parquet(CACHE / "names.parquet")["artist_name"].tolist()
    return data, top, used, popular, similar, names


def show(artists, names, played_later=None):
    table = pd.DataFrame({"Artist": [names[a] for a in artists]}, index=range(1, len(artists) + 1))
    if played_later is not None:
        table["Played later?"] = ["✅" if a in played_later else "—" for a in artists]
    st.table(table)


st.set_page_config(page_title="Music Recommender", page_icon="🎵", layout="wide")
st.title("🎵 Music Recommender")
st.caption("Built on Last.fm 1K listening history: 992 users and 83,905 artists.")

data, top, used, popular, similar, names = load()
user_tab, pick_tab = st.tabs(["Recommend for a user", "Pick artists you like"])

with user_tab:
    user = st.number_input("User number", min_value=0, max_value=data.shape[0] - 1, value=0, step=1)
    history = data.R[user]
    later = set(data.future[user].indices)

    left, middle, right = st.columns(3)
    with left:
        st.subheader("Listens to most")
        show(history.indices[np.argsort(-history.data)][:10], names)
    with middle:
        st.subheader("Discover new artists")
        st.caption(f"{used['new'].replace('_', ' ').title()}. Never played before.")
        show(top["new"][user], names, later)
    with right:
        st.subheader("Likely to play next")
        st.caption(f"{used['all'].replace('_', ' ').title()}.")
        show(top["all"][user], names, later)
    st.info("✅ means the user really played that artist in the newest 10% of their history, "
            "which the models did not see.")

with pick_tab:
    st.write("Choose a few artists and get others that the same listeners play.")
    chosen = st.multiselect("Artists", options=range(len(popular)), format_func=lambda i: names[popular[i]],
                            placeholder="Type a name, for example Radiohead")
    if chosen:
        scores = np.asarray((similar.T @ similar[:, chosen]).sum(axis=1)).ravel()
        scores[chosen] = -1
        best = np.argsort(-scores)[:10]
        st.subheader("You may also like")
        show(popular[best[scores[best] > 0]], names)
