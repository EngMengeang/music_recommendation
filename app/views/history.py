import pandas as pd
import streamlit as st

import history_knn as hk
import ui

st.title("🎧 From your listening history")
st.caption("KNN with cosine similarity: find listeners like you, then suggest what they play.")
tracks, vectors, _, history = ui.song_model()
st.warning(f"Demo data: the listening history is made up ({history['user'].nunique()} invented users).")

left, right = st.columns([2, 1])
typed = left.text_area("Songs you listen to, one per line", key="my_songs", height=150,
                       placeholder="Blinding Lights\nAs It Was\nYellow Coldplay")
k = right.slider("Number of nearest listeners (K)", 1, 7, 3)
right.button("Use an example", on_click=ui.fill, args=("my_songs", "Running Up That Hill\nBeliever\nTHE LONELIEST"))
right.caption("Press Cmd + Enter after typing. Add the artist if the wrong song is found.")

names = [line.strip() for line in typed.splitlines() if line.strip()]
if not names:
    st.info("Type some songs, or click 'Use an example'.")
else:
    matched = hk.match_songs(tracks, vectors, history, names)
    with st.container(border=True):
        st.markdown("**Your songs**")
        for row in matched:
            if row["song"] is None:
                st.write(f"❌ **{row['typed']}**: not found")
            elif row["song"] == row["used"]:
                st.write(f"✅ {ui.song_label(tracks, row['song'])}")
            else:
                st.write(f"🔁 {ui.song_label(tracks, row['song'])}: nobody has listened to it, so we use the "
                         f"closest-sounding song that someone has: *{ui.song_label(tracks, row['used'])}*")

    songs = [row[key] for row in matched for key in ("used", "song") if row[key] is not None]
    if songs:
        neighbours, result = hk.recommend(tracks, history, songs, k)
        if result.empty:
            st.info("No similar listener found. Add more songs.")
        else:
            likes = history.drop_duplicates("user").set_index("user")["likes"]
            st.subheader("Recommended for you")
            picks = tracks.loc[result["song"], ["track_name", "artists"]]
            st.dataframe(pd.DataFrame({"Song": picks["track_name"].values,
                                       "Artists": picks["artists"].str.replace(";", ", ").values,
                                       "Listened by": result["listened_by"].values,
                                       "Score": result["score"].values},
                                      index=range(1, len(result) + 1)), width="stretch")
            st.subheader("Listeners most like you")
            cards = st.columns(min(len(neighbours), 4))
            for i, (who, similarity) in enumerate(neighbours.items()):
                with cards[i % len(cards)].container(border=True):
                    st.metric(who, f"{similarity:.2f}", help="Cosine similarity: 1 means identical")
                    st.caption(f"Likes {likes[who]}")

with st.expander("See the made-up listening history"):
    st.dataframe(history[["user", "likes", "track_name", "artists", "plays"]], hide_index=True, width="stretch")
