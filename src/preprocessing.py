import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz
from scipy.sparse.linalg import svds
from sklearn.preprocessing import StandardScaler, normalize

from . import config
from .data_loader import download_raw

SOUND_FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness",
                  "instrumentalness", "liveness", "valence", "tempo"]
SKEWED_FEATURES = ["speechiness", "instrumentalness", "liveness", "acousticness"]


# ---------------------------------------------------------------- raw data
# ---------------------------------------------------------------- Last.fm
def split_by_time(plays):
    """For each user: oldest 80 % = train, next 10 % = valid, newest 10 % = test."""
    plays = plays.sort_values(["user", "timestamp"], kind="stable").reset_index(drop=True)
    history_length = plays.groupby("user")["user"].transform("size")
    position = plays.groupby("user").cumcount() / history_length          # 0.0 = oldest ... just under 1.0 = newest
    plays["part"] = np.select([position < config.TRAIN_SHARE, position < config.TRAIN_SHARE + config.VALID_SHARE],
                              ["train", "valid"], default="test")
    return plays


def check_no_time_leak(plays):
    """For every user, train must be older than valid, and valid older than test."""
    edges = plays.groupby(["user", "part"])["timestamp"].agg(["min", "max"]).unstack("part")
    for older, newer in [("train", "valid"), ("valid", "test")]:
        both = edges["max"][older].notna() & edges["min"][newer].notna()
        assert (edges["max"][older][both] <= edges["min"][newer][both]).all(), f"{older} overlaps {newer} in time"


def clean_users(plays):
    """One row per user with a cleaned profile. Impossible ages become unknown; missing values get their own label."""
    users = plays.groupby("user").agg(n_plays=("user", "size"), gender=("gender", "first"),
                                      age=("age", "first"), country=("country", "first"))
    users["enough_history"] = users["n_plays"] >= config.MIN_PLAYS_PER_USER
    users["age"] = users["age"].where(users["age"].between(*config.AGE_RANGE))
    users["age_group"] = pd.cut(users["age"], bins=[9, 17, 24, 34, 80],
                                labels=["10-17", "18-24", "25-34", "35+"]).astype("object").fillna("unknown")
    users["gender"] = users["gender"].astype("object").fillna("unknown")
    users["country"] = users["country"].astype("object").fillna("unknown")
    return users


def log_count_matrix(df, shape):
    matrix = csr_matrix((np.ones(len(df), dtype="float32"), (df["user"].values, df["artist"].values)), shape=shape)
    matrix.sum_duplicates()
    matrix.data = np.log1p(matrix.data)
    return matrix


def build_lastfm():
    columns = ["user_index", "artist_index", "artist_name", "timestamp", "gender", "age", "country"]
    plays = pd.concat([pd.read_parquet(config.RAW / f"{name}.parquet", columns=columns)
                       for name in ["train", "valid", "test"]], ignore_index=True)     # the 3 files hold different users
    plays = plays[plays["timestamp"].dt.year.between(2005, 2009)].copy()               # 2 impossible dates removed

    plays["user"], _ = pd.factorize(plays["user_index"], sort=True)
    plays["artist"], artist_lookup = pd.factorize(plays["artist_index"], sort=True)
    n_users, n_artists = plays["user"].nunique(), len(artist_lookup)
    artists = (plays.drop_duplicates("artist").sort_values("artist")[["artist", "artist_index", "artist_name"]]
                    .reset_index(drop=True))

    plays = split_by_time(plays)
    check_no_time_leak(plays)
    users = clean_users(plays)

    # artist filter: counted on TRAIN only, popularity = different listeners, not raw plays
    train = plays[plays["part"] == "train"]
    artist_stats = pd.DataFrame({"train_listeners": train.groupby("artist")["user"].nunique(),
                                 "train_plays": train.groupby("artist").size()}).reindex(range(n_artists), fill_value=0)
    artist_stats["kept"] = artist_stats["train_listeners"] >= config.MIN_TRAIN_LISTENERS
    kept_ids = np.where(artist_stats["kept"])[0]

    shape = (n_users, n_artists)
    train_matrix = log_count_matrix(train, shape)
    valid_future = log_count_matrix(plays[plays["part"] == "valid"], shape)
    test_future = log_count_matrix(plays[plays["part"] == "test"], shape)
    valid_future.data[:] = 1
    test_future.data[:] = 1

    # compact user vectors: SVD fitted on train and the kept artists only, each user scaled to length 1
    u, s, _ = svds(train_matrix[:, kept_ids], k=config.N_COMPONENTS, random_state=config.SEED)
    order = np.argsort(-s)
    user_vectors = normalize(u[:, order] * s[order])

    config.LASTFM.mkdir(parents=True, exist_ok=True)
    plays[["user", "artist", "timestamp", "part"]].to_parquet(config.LASTFM / "plays.parquet", index=False)
    users.to_parquet(config.LASTFM / "users.parquet")
    artists.merge(artist_stats, left_on="artist", right_index=True).to_parquet(config.LASTFM / "artists.parquet", index=False)
    save_npz(config.LASTFM / "train_matrix.npz", train_matrix)
    save_npz(config.LASTFM / "valid_future.npz", valid_future)
    save_npz(config.LASTFM / "test_future.npz", test_future)
    np.save(config.LASTFM / "user_vectors.npy", user_vectors)
    np.save(config.LASTFM / "kept_artist_ids.npy", kept_ids)
    print(f"Last.fm: {len(plays):,} plays, {n_users} users, {len(kept_ids):,} of {n_artists:,} artists kept")


# ---------------------------------------------------------------- Spotify
def build_spotify():
    tracks = pd.read_csv(config.RAW / "spotify_tracks.csv").drop(columns=["Unnamed: 0"])
    tracks = tracks.dropna(subset=["track_name", "artists"])                       # one completely empty row

    # one row per song; a song listed under several genres keeps all of them (popularity: keep the highest)
    genres_of_song = tracks.groupby("track_id")["track_genre"].agg(lambda g: sorted(set(g)))
    songs = (tracks.sort_values("popularity", ascending=False).drop_duplicates("track_id")
                   .drop(columns="track_genre").set_index("track_id"))
    songs["genres"] = genres_of_song
    songs = songs.reset_index()

    # tempo 0 and time_signature 0 mean the audio analysis failed: missing values in disguise
    songs = songs[~((songs["tempo"] == 0) | (songs["time_signature"] == 0))].reset_index(drop=True)
    songs["popularity_known"] = songs["popularity"] > 0
    songs["explicit"] = songs["explicit"].astype(int)

    # split by SONG (name + artist), so single and album copies of one recording stay on the same side
    songs["song_key"] = songs["track_name"].str.lower().str.strip() + " | " + songs["artists"].str.lower().str.strip()
    keys = songs["song_key"].unique().to_numpy()
    np.random.default_rng(config.SEED).shuffle(keys)
    cut_train = int(len(keys) * config.TRAIN_SHARE)
    cut_valid = int(len(keys) * (config.TRAIN_SHARE + config.VALID_SHARE))
    part_of_key = pd.Series("test", index=keys)
    part_of_key.iloc[:cut_train] = "train"
    part_of_key.iloc[cut_train:cut_valid] = "valid"
    songs["part"] = songs["song_key"].map(part_of_key)
    assert (songs.groupby("song_key")["part"].nunique() == 1).all(), "a song appears in more than one part"

    # skewed features: log1p; then standardise with the mean and spread of the TRAIN songs only
    transformed = songs[SOUND_FEATURES].copy()
    transformed[SKEWED_FEATURES] = np.log1p(transformed[SKEWED_FEATURES])
    scaler = StandardScaler().fit(transformed[(songs["part"] == "train").values])
    scaled = pd.DataFrame(scaler.transform(transformed), columns=[f"z_{c}" for c in SOUND_FEATURES])

    clean = pd.concat([songs, scaled], axis=1)
    config.SPOTIFY.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(config.SPOTIFY / "songs.parquet", index=False)
    rows = clean.explode("genres").rename(columns={"genres": "track_genre"})
    rows[["track_id", "artists", "album_name", "track_name", "popularity", "duration_ms", "explicit",
          *SOUND_FEATURES, "key", "mode", "time_signature", "track_genre"]].to_csv(config.SPOTIFY / "clean_track.csv", index=False)
    print(f"Spotify: {len(clean):,} songs")


def run(**_):
    download_raw()
    build_lastfm()
    build_spotify()


if __name__ == "__main__":
    run()
