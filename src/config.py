import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
_file = Path(os.environ.get("MUSICREC_CONFIG", ROOT / "configs" / "config.yaml"))
_cfg = yaml.safe_load(open(_file))


def _path(name):
    return ROOT / _cfg["paths"][name]


RAW = _path("raw")
PROCESSED = _path("processed")
MODELS = _path("models")
REPORTS = _path("reports")
LASTFM = PROCESSED / "lastfm"
SPOTIFY = PROCESSED / "spotify"

SEED = _cfg["seed"]

_pre = _cfg["preprocessing"]
TRAIN_SHARE, VALID_SHARE = _pre["train_share"], _pre["valid_share"]
MIN_TRAIN_LISTENERS = _pre["min_train_listeners"]
MIN_PLAYS_PER_USER = _pre["min_plays_per_user"]
AGE_RANGE = tuple(_pre["age_range"])
N_COMPONENTS = _pre["n_components"]

CLUSTERING = _cfg["clustering"]
LASTFM_URL = _cfg["data_urls"]["lastfm"]
SPOTIFY_URL = _cfg["data_urls"]["spotify"]

TASKS = {"all": False, "new": True}        # task name -> new_only
BASELINES = ["popularity", "own_history"]
