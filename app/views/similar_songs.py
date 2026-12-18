import streamlit as st

import content_kmeans as ck
import ui

st.title("🎵 Similar songs")
st.caption("Content-based: K-means finds the song's cluster, then Euclidean distance ranks the closest songs.")
tracks, vectors, labels, _ = ui.song_model()

text = st.text_input("Search a song name", placeholder="Type a song, then press Enter", key="song_text")
with st.container(horizontal=True):
    for example in ["Shape of You", "Blinding Lights", "Believer"]:
        st.button(example, on_click=ui.fill, args=("song_text", example))

if not text:
    st.info("Search for a song or click an example.")
    st.stop()

matches = ck.search(tracks, text)
if matches.empty:
    st.warning("No song found. Try fewer words.")
    st.stop()

song = st.selectbox("Choose the track", matches.index, format_func=lambda i: ui.song_label(tracks, i))
chosen = tracks.loc[song]

with st.container(border=True):
    st.subheader(chosen["track_name"])
    st.write(chosen["artists"].replace(";", ", "))
    a, b, c = st.columns(3)
    a.metric("Genre", ", ".join(chosen["genres"][:2]))
    b.metric("Cluster", int(labels[song]))
    c.metric("Songs in this cluster", f"{(labels == labels[song]).sum():,}")

number = st.slider("How many songs?", 5, 20, 10)
result = ck.recommend(tracks, vectors, labels, song, number)
result["artists"] = result["artists"].str.replace(";", ", ")
result["genres"] = result["genres"].str.join(", ")
result.index = range(1, len(result) + 1)

st.subheader("Recommended songs")
st.dataframe(result, width="stretch", column_order=["track_name", "artists", "distance", "genres", "popularity"], column_config={
    "track_name": st.column_config.TextColumn("Song", width="medium"),
    "artists": st.column_config.TextColumn("Artists", width="medium"), "genres": st.column_config.TextColumn("Genre", width="small"),
    "popularity": st.column_config.ProgressColumn("Popularity", min_value=0, max_value=100, format="%d"),
    "distance": st.column_config.NumberColumn("Distance", help="Smaller means more similar", format="%.2f", width="small")})

with st.expander("Sound of the chosen song"):
    sound = ["danceability", "energy", "speechiness", "acousticness", "instrumentalness", "liveness", "valence"]
    st.bar_chart(chosen[sound].astype(float), horizontal=True)
