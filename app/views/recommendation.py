import altair as alt
import pandas as pd
import streamlit as st

import services
import theme
from src.predict import METHODS

theme.setup()
services.require_models()

theme.header("Recommendation", "What to listen to next",
             "Choose artists for a listener, for yourself, or find songs that sound like one you know.")

tab_artists, tab_songs = st.tabs(["Artists", "Songs"])

# ------------------------------------------------------------------ artists
SIMPLE = {"Most accurate (Logistic Regression)": "Logistic Regression",
          "Taste group (K-means)": "K-means group",
          "Taste group, blended (GMM)": "GMM group (soft)"}

with tab_artists:
    svc = services.artists()
    who = st.radio("Recommend for", ["A listener in the data", "Me (I type artists I like)"], horizontal=True)
    model_label = st.selectbox("Method", list(SIMPLE))
    method = METHODS[SIMPLE[model_label]][0]
    new_only = st.toggle("Only artists not played before", value=True, help="Turn off to include artists already in the history.")

    if who.startswith("A listener"):
        listeners = svc.listeners
        user = st.selectbox("Listener", listeners.index, format_func=lambda u: f"Listener {u + 1:03d} · {listeners.loc[u, 'country']}")
        recs = svc.recommend(user, method, new_only, 10)
        recs["hit"] = recs["artist"].isin(svc.actually_played_next(user))
        group = int(svc.stage.groups[user])
        st.markdown(f"Group {group} · likes: " + ", ".join(svc.top_played(user, 5)["artist"]))
        theme.recommendation_list([{"name": r.artist, "score": max(r.score, 0), "hit": bool(r.hit), "known": bool(r["already played"])}
                                   for _, r in recs.iterrows()])
        st.caption(f"✓ = the listener really played it later ({int(recs['hit'].sum())} of {len(recs)}).")
    else:
        st.session_state.setdefault("liked", [])
        query = st.text_input("Search an artist", placeholder="for example: radiohead")
        for i, name in enumerate(a for a in svc.find_artists(query, limit=5) if a not in st.session_state.liked) if query else []:
            if st.button(f"＋ {name}", key=f"add_{i}"):
                st.session_state.liked.append(name)
                st.rerun()
        if st.session_state.liked:
            st.markdown("**You like** (click to remove)")
            for i, name in enumerate(list(st.session_state.liked)):
                if st.button(f"✕ {name}", key=f"del_{i}"):
                    st.session_state.liked.remove(name)
                    st.rerun()
            group_method = method if method in ("kmeans_groups", "gmm_soft") else "kmeans_groups"
            if group_method != method:
                st.info("A new listener has no history, so a taste-group method is used.")
            group, probabilities, recs = svc.recommend_new_listener(st.session_state.liked, group_method)
            st.markdown(f"You land in **group {group}** · typical artists: {svc.group_label(group, 3)}")
            theme.recommendation_list([{"name": r.artist, "score": max(r.score, 0)} for _, r in recs.iterrows()])
        else:
            theme.callout("Add a few artists you like to get recommendations.")

# ------------------------------------------------------------------ songs
with tab_songs:
    cluster_model = st.radio("Method", ["kmeans", "gmm"], horizontal=True, key="rec_song_method",
                             format_func=lambda m: "K-means clusters" if m == "kmeans" else "GMM clusters")
    songs = services.songs(cluster_model)
    query = st.text_input("Search a song", value="shape of you")
    found = songs.search(query)
    if found.empty:
        st.info("No song with that title.")
    else:
        labels = {i: f"{r.track_name} · {r.artists}" for i, r in found.iterrows()}
        song = st.selectbox("Pick the song", list(labels), format_func=labels.get)
        similar = songs.similar(song, 10)
        theme.recommendation_list([{"name": f"{r.track_name} · {r.artists}", "score": 1 / (1 + r.distance),
                                    "meta": ", ".join(r.genres[:3])} for _, r in similar.iterrows()])
        st.caption("Songs that sound closest, searched only inside the same cluster.")
