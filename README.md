# Music Recommendation System

Music recommendations from listening history and song features, using **KNN, K-means, Logistic Regression, Random Forest and Gradient Boosting**.

## Artist recommendation (Last.fm 1K)

16.9 million plays from 992 users across 83,905 artists. Each user's plays are sorted by time: oldest 80% for training, next 10% for validation, newest 10% for testing. Settings and winners are chosen on validation.

### All artists (includes replays)

| Model | Precision@10 | Hit@10 | NDCG@10 |
|---|---:|---:|---:|
| **Logistic Regression ranker** | **0.778** | **0.978** | **0.801** |
| Gradient Boosting ranker | 0.774 | 0.976 | 0.799 |
| Random Forest ranker | 0.771 | 0.979 | 0.796 |
| Item-KNN | 0.565 | 0.930 | 0.572 |
| User-KNN | 0.530 | 0.939 | 0.559 |
| K-means groups | 0.457 | 0.908 | 0.478 |

### New artists only (discovery)

| Model | Precision@10 | Hit@10 | NDCG@10 |
|---|---:|---:|---:|
| **Logistic Regression ranker** | **0.083** | **0.469** | **0.092** |
| Gradient Boosting ranker | 0.081 | 0.457 | 0.089 |
| Item-KNN | 0.078 | 0.460 | 0.087 |
| Random Forest ranker | 0.078 | 0.448 | 0.088 |
| User-KNN | 0.077 | 0.442 | 0.082 |
| K-means groups | 0.069 | 0.405 | 0.075 |

- **Precision@10:** share of the 10 recommended artists that the user went on to play.
- **Hit@10:** share of users with at least one correct recommendation.
- **NDCG@10:** like precision, with more credit for correct artists near the top.

The rankers combine the KNN and K-means scores with play history. That history is why they do much better on all artists; for new artists the gain over KNN is small.

## Song recommendation (Spotify tracks)

`app/song_app.py` has two parts:

1. **Similar songs:** K-means on audio features and genre (K = 100), then Euclidean distance inside the cluster.
2. **From listening history:** KNN with cosine similarity on a **synthetic** history of 15 users.

It needs `clean_track.csv` in `data/raw/`.

## Getting started

Requires Python 3.11.

```bash
git clone https://github.com/EngMengeang/music_recommendation.git
cd music_recommendation
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the artist notebooks in order (the Last.fm data, about 470 MB, downloads on first use):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for n in notebooks/0*.ipynb; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$n"
done
```

Run an app:

```bash
streamlit run app/streamlit_app.py   # artists for a user
streamlit run app/song_app.py        # similar songs
```

## Project structure

```
music_recommendation/
├── app/          # Two Streamlit apps
├── notebooks/    # 01-03 artist models, K-means + LR, content-based K-means
├── reports/      # Saved scores
├── src/          # Data loading, KNN, K-means and rankers
└── requirements.txt
```

## Limitations

- The split is by time per user, not at one shared date, so scores may be optimistic.
- Several models were compared on the same test set.
- Offline scores show what users did play, not how they would react to a recommendation.
- Song recommendations have no listener data behind them, and the listening history is synthetic.

## Data

- [Last.fm 1K](https://huggingface.co/datasets/matthewfranglen/lastfm-1k), from [Òscar Celma](http://ocelma.net/MusicRecommendationDataset/lastfm-1K.html), for **non-commercial use**.
- [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset).

> Celma, O. (2010). *Music Recommendation and Discovery in the Long Tail*. Springer.
