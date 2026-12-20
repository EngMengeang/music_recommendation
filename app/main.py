import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]      # project (for `src`) and app (for `theme`)

import streamlit as st

st.set_page_config(page_title="Music taste groups and recommendations", page_icon="🎧", layout="wide")

st.navigation([st.Page("views/clustering.py", title="Clustering", default=True),
               st.Page("views/recommendation.py", title="Recommendation")]).run()
