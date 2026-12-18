"""One app, three pages.  Run:  streamlit run app/streamlit_app.py"""
import streamlit as st

import ui  # noqa: F401  (sets up the project paths first)

st.set_page_config(page_title="Music Recommender", page_icon="🎵", layout="wide")

page = st.navigation({
    "Artists": [st.Page("views/artists.py", title="Artists for a user", icon="🎤", default=True)],
    "Songs": [st.Page("views/similar_songs.py", title="Similar songs", icon="🎵"),
              st.Page("views/history.py", title="From your history", icon="🎧")],
})
page.run()
