# Music Recommendation System

Top-10 artist recommendations from real listening history, comparing 20 methods on the Last.fm 1K dataset: simple baselines, neighbourhood and graph methods, matrix factorisation, a neural network and combined models.

## Highlights

- **16.9 million plays** from **992 users** across **83,905 artists**
- Models are evaluated on each user's **newest** listening, which they were not trained on
- A **gradient boosting ranker** is best at predicting what a user will play next (**77.8% precision@10**)
- A **blend of EASE, SVD and ALS** recommends **artists the user has never played** (**9.5% precision@10**)

## Results

Test set scores, using 10 recommendations per user. Settings and winners are chosen on a separate validation part.

### All artists (includes replays)

| Model | Precision@10 | Hit@10 | NDCG@10 |
|---|---:|---:|---:|
| **Gradient boosting ranker** | **0.778** | **0.979** | **0.800** |
| Random forest ranker | 0.777 | 0.975 | 0.800 |
| Blend | 0.766 | 0.970 | 0.786 |
| Logistic Regression ranker | 0.763 | 0.975 | 0.786 |
| Recent favourites (baseline) | 0.758 | 0.971 | 0.779 |
| EASE | 0.726 | 0.966 | 0.747 |
| Own favourites (baseline) | 0.722 | 0.964 | 0.745 |
| ALS (tuned) | 0.589 | 0.954 | 0.605 |
| Most popular (baseline) | 0.285 | 0.780 | 0.307 |

### New artists only (discovery)

| Model | Precision@10 | Hit@10 | NDCG@10 |
|---|---:|---:|---:|
| Gradient boosting ranker | 0.096 | 0.522 | 0.103 |
| **Blend (chosen on validation)** | **0.095** | **0.519** | **0.102** |
| EASE | 0.091 | 0.516 | 0.101 |
| ALS (tuned) | 0.089 | 0.503 | 0.097 |
| SVD | 0.087 | 0.490 | 0.096 |
| Most popular (baseline) | 0.052 | 0.341 | 0.056 |

- **Precision@10:** the share of the 10 recommended artists that the user went on to play.
- **Hit@10:** the share of users with at least one correct recommendation.
- **NDCG@10:** like precision, with more credit for correct artists near the top.

The full list of methods is in [reports/experiments/leaderboard.csv](reports/experiments/leaderboard.csv).

### What we learned

- **Recency matters.** A simple "recent favourites" rule comes within 0.02 of the best model.
- **Combining methods helps.** The winners use what several methods say.
- **Tuning matters.** ALS rose from 0.500 to 0.589 (all artists) and from 0.081 to 0.089 (new artists).
- **Discovery is hard.** The best models get about 1 in 10 right for new artists.
- **The improvements are consistent across users.** Compared with a Logistic Regression ranker on play history (0.760), the boosting ranker gains 0.018 (95% bootstrap range 0.012 to 0.024). Compared with the first ALS model, the blend gains 0.014 on new artists (0.009 to 0.019).

## Method

**Data split.** Each user's plays are sorted by time: the oldest 80% for training, the next 10% for validation and the newest 10% for testing. The dataset's own splits separate *users*, so they are merged first.

| Family | Methods | Notebook |
|---|---|---|
| Baselines and recency | Popular, favourites, recent favourites, last plays, next artist (Markov chain) | [01](notebooks/01_baselines_and_recency.ipynb) |
| Neighbours and graph | User-KNN, item-KNN, K-means groups, RP3beta, EASE | [02](notebooks/02_neighbours_and_graph.ipynb) |
| Matrix factorisation | SVD, NMF, ALS, BPR, logistic MF | [03](notebooks/03_matrix_factorisation.ipynb) |
| Neural network | Denoising autoencoder (Mult-DAE) | [04](notebooks/04_neural_network.ipynb) |
| Combined | Blend, and LR, random forest and gradient boosting rankers | [05](notebooks/05_hybrid_ranker.ipynb) |
| Comparison | Leaderboard and significance check | [06](notebooks/06_final_comparison.ipynb) |

A first, simpler study of [K-means and Logistic Regression](notebooks/clustering_kmeans_lr.ipynb) is also included.

## Getting started

Requires Python 3.11.

```bash
git clone https://github.com/EngMengeang/music_recommendation.git
cd music_recommendation
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Train the baselines and ALS. The first run downloads the data (about 470 MB).

```bash
python src/train.py
```

Run the experiment notebooks in order, one at a time. This takes a while and can make a laptop hot.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for n in notebooks/0*.ipynb; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$n"
done
```

The saved outputs can be read without running anything.

## Demo app

    streamlit run app/streamlit_app.py

Pick a user to see their recommendations, or pick artists you like to get similar ones.

## Song recommender

    streamlit run app/song_app.py

Needs `clean_track.csv` (Spotify tracks) in `data/raw/`.

1. **Similar songs:** K-means clusters, then Euclidean distance.
2. **From listening history:** KNN with cosine similarity on a **synthetic** history of 15 users.

## Project structure

```
music_recommendation/
├── app/                  # Streamlit demo
├── notebooks/            # 01 to 06: experiments, plus K-means and LR
├── reports/
│   ├── experiments/      # Scores for every method and setting
│   └── ...               # Scores from the first models
├── src/
│   ├── data_loader.py    # Download and load the data
│   ├── split.py          # Per-user time split
│   ├── metrics.py        # Precision@10 and Hit@10
│   ├── train.py          # Baselines and ALS
│   ├── common.py         # Shared loading and scoring for experiments
│   └── methods.py        # All recommendation methods
└── requirements.txt
```

## Limitations

- The split is by time **per user**, not at one shared date. Some training plays are later than other users' test plays, so scores may be optimistic.
- Many methods were compared on the same test set, so the best scores are likely slightly optimistic.
- The neural network was trained for at most 80 rounds and was still improving.
- Offline scores show what users did play, not how they would react to a recommendation.
- Brand-new users and unplayed artists are not handled (cold start).
- Results come from one dataset and mostly one random seed.

## Future work

- Split at one shared date
- Content-based "similar songs" using Spotify audio features
- A hybrid model for cold start
- An API and a small web app

## Data

[Last.fm 1K](https://huggingface.co/datasets/matthewfranglen/lastfm-1k), originally collected by [Òscar Celma](http://ocelma.net/MusicRecommendationDataset/lastfm-1K.html) and distributed with permission of Last.fm for **non-commercial use**.

> Celma, O. (2010). *Music Recommendation and Discovery in the Long Tail*. Springer.
