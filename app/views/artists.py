import numpy as np
import pandas as pd
import streamlit as st

import ui

st.title("🎤 Artists for a user")
st.caption("Choose a model and a user. Built on Last.fm listening history: 992 users and 83,905 artists.")


def random_user():
    st.session_state["user"] = int(np.random.randint(0, 992))


with st.container(border=True):
    choice = st.segmented_control("Model", list(ui.MODELS), default="Logistic Regression") or "Logistic Regression"
    with st.container(horizontal=True, vertical_alignment="bottom"):
        user = st.number_input("User number (0 to 991)", min_value=0, max_value=991, step=1, key="user", width=220)
        st.button("🎲 Random user", on_click=random_user)

data, top = ui.artist_model(ui.MODELS[choice])
names = ui.artist_names()

scores = ui.test_scores(ui.MODELS[choice])
st.markdown(f"**How good is {choice}?** Test scores for 10 suggestions. 'New' counts only artists never played.")
cards = st.columns(4)
for card, (title, task, metric) in zip(cards, [("Precision@10", "all", "precision@10"), ("Hit@10", "all", "hit@10"),
                                               ("New: precision", "new", "precision@10"),
                                               ("New: hit", "new", "hit@10")]):
    card.metric(title, f"{scores.loc[task, metric]:.1%}", border=True)


def artist_table(column, title, note, artists, later=()):
    table = pd.DataFrame({"Artist": [("✅ " if a in later else "") + names[a] for a in artists]},
                         index=range(1, len(artists) + 1))
    with column.container(border=True):
        st.markdown(f"##### {title}")
        st.caption(note)
        st.table(table, border="horizontal")


history = data.R[user]
later = set(data.future[user].indices)
left, middle, right = st.columns(3)
artist_table(left, "Listens to most", "From this user's history.", history.indices[np.argsort(-history.data)][:10])
artist_table(middle, "Discover new artists", "Never played before.", top["new"][user], later)
artist_table(right, "Likely to play next", "Can include favourites.", top["all"][user], later)
st.caption("✅ means the user really played that artist in the newest 10% of their history, which the model did not see.")
