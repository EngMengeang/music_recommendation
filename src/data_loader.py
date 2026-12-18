"""Download (if needed) and load the Last.fm listening data."""
import urllib.request
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
URL = "https://huggingface.co/datasets/matthewfranglen/lastfm-1k/resolve/main/{}.gz.parquet"


def load_plays():
    """Return one table with every play: user, artist, artist name, time."""
    RAW.mkdir(parents=True, exist_ok=True)
    tables = []
    for name in ["train", "valid", "test"]:
        path = RAW / f"{name}.parquet"
        if not path.exists():
            print("downloading", name, "...")
            part = path.with_suffix(".part")
            urllib.request.urlretrieve(URL.format(name), part)
            part.rename(path)
        # The 3 files hold DIFFERENT users, so we put them back together
        # and make our own split by time later.
        tables.append(pd.read_parquet(path, columns=["user_index", "artist_index", "artist_name", "timestamp"],
                                      read_dictionary=["artist_name"]))
    plays = pd.concat(tables, ignore_index=True)
    # number users and artists 0, 1, 2, ... so they can be matrix rows and columns
    plays["user"] = pd.factorize(plays["user_index"])[0]
    plays["artist"] = pd.factorize(plays["artist_index"])[0]
    return plays[["user", "artist", "artist_name", "timestamp"]]
