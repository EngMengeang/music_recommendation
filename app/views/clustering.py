import altair as alt
import pandas as pd
import streamlit as st

import services
import theme

theme.setup()
services.require_models()

theme.header("Clustering", "Groups of listeners and songs",
             "Listeners with similar taste are put in the same group. Songs that sound alike are put in the same cluster.")

tab_listeners, tab_songs = st.tabs(["Listeners", "Songs"])

# ------------------------------------------------------------------ listeners
with tab_listeners:
    svc = services.artists()
    model = st.radio("Method", ["kmeans", "gmm"], horizontal=True, format_func=lambda m: "K-means" if m == "kmeans" else "GMM")
    column = "kmeans_group" if model == "kmeans" else "gmm_group"
    points = svc.listener_map()
    sizes = svc.group_sizes(model)

    picked = st.selectbox("Pick a group", sizes.index, format_func=lambda g: f"Group {g} · {sizes[g]} listeners")
    members = points[points[column] == picked]
    if model == "kmeans":
        st.markdown(f"**Typical artists:** {svc.group_label(picked, 5)}")

    points = points.assign(selected=points[column] == picked)
    chart = (alt.Chart(points.reset_index(names="listener")).mark_circle(stroke=theme.SURFACE, strokeWidth=1)
             .encode(x=alt.X("x:Q", axis=None), y=alt.Y("y:Q", axis=None),
                     size=alt.condition("datum.selected", alt.value(110), alt.value(40)),
                     color=alt.condition("datum.selected", alt.value(theme.SERIES[0]), alt.value(theme.MUTED)),
                     opacity=alt.condition("datum.selected", alt.value(1), alt.value(0.55)),
                     tooltip=[alt.Tooltip("listener:Q", title="listener #"), alt.Tooltip(f"{column}:N", title="group")]))
    theme.show(chart, height=380)
    st.caption(f"Each dot is a listener; listeners with similar taste are close together. Blue: group {picked}.")

    left, right = st.columns(2)
    left.markdown("**Most played by the group**")
    if model == "kmeans":
        left.dataframe(svc.group_top(picked, 10), hide_index=True, width="stretch")
    else:
        share = svc.gmm_share[picked]
        top = share.argsort()[::-1][:10]
        left.dataframe(pd.DataFrame({"artist": svc.names[top], "share of group": share[top].round(3)}), hide_index=True, width="stretch")
    right.markdown("**Group facts**")
    right.markdown(f"- {len(members)} listeners ({len(members) / len(points):.0%} of all)\n"
                   f"- {len(sizes)} groups in total; smallest {sizes.min()}, largest {sizes.max()}")
    theme.callout("Taste is a continuum, so the groups touch and overlap. They are useful for recommending, not sharp categories.")

# ------------------------------------------------------------------ songs
with tab_songs:
    cluster_model = st.radio("Method", ["kmeans", "gmm"], horizontal=True, key="song_method",
                             format_func=lambda m: "K-means" if m == "kmeans" else "GMM")
    songs = services.songs(cluster_model)
    cluster = st.selectbox("Pick a song cluster", songs.cluster_ids(),
                           format_func=lambda c: f"Cluster {c}")
    info = songs.cluster_summary(cluster)
    st.markdown(f"**{info['size']:,} songs** · most common genres: " + ", ".join(f"{g} ({share:.0%})" for g, share in info["genres"].items()))
    example = info["examples"].assign(genres=info["examples"]["genres"].map(lambda g: ", ".join(g[:3])))
    st.dataframe(example.rename(columns={"track_name": "song", "artists": "artist"}), hide_index=True, width="stretch")
    st.caption("The most popular songs of this cluster. Clusters are built from nine audio features plus genre.")
