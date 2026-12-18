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
from common import CACHE, Data, best_settings, top10

# the blend that won for new artists (see notebooks/05_hybrid_ranker.ipynb)
BLEND = {"ease": 2, "pure_svd": 2, "als": 0.5}
NEXT_HALF_LIFE = 90  # days, chosen on the validation part (notebook 01)


@st.cache_resource(show_spinner="Training the models (about a minute, only the first time)...")
def load():
    data = Data("test")  # models learn from the older 90% of each user's history

    # new artists: blend of EASE, SVD and ALS
    total = 0
    for name, weight in BLEND.items():
        scores = getattr(m, name)(data, **best_settings(name, "new"))
        scores[data.R.nonzero()] = m.LOW
        total = total + weight * m.rank_score(scores)
    discover = top10(total, data.R, new_only=True)

    # likely to play next: recent favourites
    play_next = top10(m.recent_favourites(data, NEXT_HALF_LIFE), data.R, new_only=False)

    # similar artists, for someone who is not in the dataset
    popular = m.top_artists(data, 10000)
    similar = normalize(m.weigh(data.R, "log")[:, popular].tocsr(), axis=0).tocsc()

    names = pd.read_parquet(CACHE / "names.parquet")["artist_name"].tolist()
    return data, discover, play_next, popular, similar, names


def show(artists, names, played_later=None):
    table = pd.DataFrame({"Artist": [names[a] for a in artists]}, index=range(1, len(artists) + 1))
    if played_later is not None:
        table["Played later?"] = ["✅" if a in played_later else "—" for a in artists]
    st.table(table)


st.set_page_config(page_title="Music Recommender", page_icon="🎵", layout="wide")
st.title("🎵 Music Recommender")
st.caption("Built on Last.fm 1K listening history: 992 users and 83,905 artists.")

data, discover, play_next, popular, similar, names = load()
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
        st.caption("Blend of EASE, SVD and ALS. Never played before.")
        show(discover[user], names, later)
    with right:
        st.subheader("Likely to play next")
        st.caption("Recent favourites.")
        show(play_next[user], names, later)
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
