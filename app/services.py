import streamlit as st

import theme
from src.predict import ArtistService, SongService, models_ready


def require_models():
    """Stop the page with a clear message when the models have not been trained yet."""
    if not models_ready():
        theme.header("Setup", "The models are not trained yet")
        st.code("python -m src.train all", language="bash")
        st.write("Run this once from the project folder (it downloads the data, trains everything and takes a few minutes), "
                 "then reload this page.")
        st.stop()


@st.cache_resource(show_spinner="Loading the listener models...")
def artists():
    return ArtistService()


@st.cache_resource(show_spinner="Loading the song catalogue...")
def songs(cluster_model):
    return SongService(cluster_model)
