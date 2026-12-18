"""Music recommendation demo.  Run:  streamlit run app/song_app.py"""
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


@st.cache_resource(show_spinner="Grouping 89,740 songs with K-means (only the first time)...")
def load():
    tracks = ck.load_tracks()
    vectors = ck.make_vectors(tracks)
    labels = ck.cluster(vectors).labels_
    return tracks, vectors, labels, hk.load_history(tracks)


def label(i):
    song = tracks.loc[i]
    return f"{song['track_name']}  —  {song['artists'].replace(';', ', ')}"


def as_table(songs):
    table = songs.rename(columns={"track_name": "Song", "artists": "Artists", "genres": "Genre",
                                  "popularity": "Popularity", "distance": "Distance"})
    table["Artists"] = table["Artists"].str.replace(";", ", ")
    table["Genre"] = table["Genre"].str.join(", ")
    table.index = range(1, len(table) + 1)
    return table


st.set_page_config(page_title="Music Recommendation", page_icon="🎧", layout="wide")
st.title("🎧 Music Recommendation")
tracks, vectors, labels, history = load()
song_tab, history_tab = st.tabs(["1. Similar songs (content-based)", "2. From listening history (KNN)"])

# ---------- step 1 ----------
with song_tab:
    st.caption("K-means clusters, then the closest songs by Euclidean distance.")
    text = st.text_input("Search a song name", placeholder="for example: Shape of You")
    if text:
        matches = ck.search(tracks, text)
        if matches.empty:
            st.warning("No song found. Try fewer words.")
        else:
            song = st.selectbox("Choose the track", matches.index, format_func=label)
            chosen = tracks.loc[song]
            inside = labels == labels[song]

            a, b, c = st.columns(3)
            a.metric("Cluster", int(labels[song]))
            b.metric("Songs in this cluster", f"{inside.sum():,}")
            c.metric("Genre", ", ".join(chosen["genres"][:3]))

            number = st.slider("How many songs?", 5, 20, 10)
            st.subheader("Recommended songs")
            st.dataframe(as_table(ck.recommend(tracks, vectors, labels, song, number)), width="stretch")
            st.caption("A smaller distance means a more similar sound and genre.")

            with st.expander("Sound of the chosen song"):
                st.dataframe(chosen[ck.FEATURES].to_frame("value").astype(float).round(3))

# ---------- step 2 ----------
with history_tab:
    st.caption("KNN with cosine similarity: find listeners like you, then suggest what they play.")
    st.warning(f"The listening history here is made up: {history['user'].nunique()} invented users.")

    typed = st.text_area("Songs you listen to (one per line). Add the artist if the wrong song is found.",
                         placeholder="Blinding Lights\nAs It Was\nYellow Coldplay")
    k = st.slider("Number of nearest listeners (K)", 1, 7, 3)
    names = [line.strip() for line in typed.splitlines() if line.strip()]

    if names:
        matched = hk.match_songs(tracks, vectors, history, names)
        st.subheader("Your songs")
        for row in matched:
            if row["song"] is None:
                st.write(f"❌ **{row['typed']}**: not found")
            elif row["song"] == row["used"]:
                st.write(f"✅ {label(row['song'])}")
            else:
                st.write(f"🔁 {label(row['song'])}: nobody has listened to it, so we use the closest-sounding "
                         f"song that someone has: *{label(row['used'])}*")

        used = [row["used"] for row in matched if row["used"] is not None]
        if used:
            neighbours, result = hk.recommend(tracks, history, used + [row["song"] for row in matched if row["song"] is not None], k)
            if result.empty:
                st.info("No similar listener found. Add more songs.")
            else:
                likes = history.drop_duplicates("user").set_index("user")["likes"]
                st.subheader("Listeners most like you")
                st.dataframe(pd.DataFrame({"Listener": neighbours.index, "Likes": likes[neighbours.index].values,
                                           "Cosine similarity": neighbours.values.round(3)}), hide_index=True)

                st.subheader("Recommended for you")
                picks = tracks.loc[result["song"], ["track_name", "artists"]]
                st.dataframe(pd.DataFrame({"Song": picks["track_name"].values,
                                           "Artists": picks["artists"].str.replace(";", ", ").values,
                                           "Listened by": result["listened_by"].values,
                                           "Score": result["score"].values},
                                          index=range(1, len(result) + 1)), width="stretch")

    with st.expander("See the made-up listening history"):
        st.dataframe(history[["user", "likes", "track_name", "artists", "plays"]], hide_index=True, width="stretch")
