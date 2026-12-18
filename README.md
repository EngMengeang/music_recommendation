# Music Recommendation System

Top-10 artist recommendations from real listening history, comparing simple baselines with ALS, K-means and Logistic Regression on the Last.fm 1K dataset.

## Highlights

- **16.9 million plays** from **992 users** across **83,905 artists**
- Models are evaluated on each user's **newest** listening, which they were not trained on
- **Logistic Regression** is best at predicting what a user will play next (76% precision@10)
- **ALS** is best at recommending **artists the user has never played**

## Results

Test set scores, using 10 recommendations per user.

### All artists (includes replays)

| Model | Precision@10 | Hit@10 |
|---|---:|---:|
| **Logistic Regression** | **0.762** | **0.975** |
| Own favourites (baseline) | 0.721 | 0.964 |
| ALS | 0.500 | 0.923 |
| K-means | 0.445 | 0.904 |
| Most popular (baseline) | 0.285 | 0.780 |

### New artists only (discovery)

| Model | Precision@10 | Hit@10 |
|---|---:|---:|
| **ALS** | **0.081** | **0.460** |
| K-means | 0.069 | 0.402 |
| Logistic Regression | 0.062 | 0.366 |
| Most popular (baseline) | 0.052 | 0.337 |

- **Precision@10:** the share of the 10 recommended artists that the user went on to play.
- **Hit@10:** the share of users with at least one correct recommendation.

**Takeaway:** people replay the same artists, so repeating their favourites is hard to beat. Finding new artists is much harder, and that is where ALS adds the most value.

Example: for a user whose favourites include Underworld, Plaid and Björk, ALS suggested Nightmares On Wax, Massive Attack, DJ Shadow, UNKLE and Tosca.

## Method

**Data split.** Each user's plays are sorted by time: the oldest 80% for training, the next 10% for validation and the newest 10% for testing. The dataset's own splits separate *users*, so they are merged first.

**Play counts** are dampened with `log(1 + plays)`, so that heavy replaying does not dominate.

| Model | How it works |
|---|---|
| Most popular | Recommends the artists with the most listeners |
| Own favourites | Recommends the user's most played artists |
| ALS | Matrix factorization on implicit feedback (32 factors, alpha 0.3, chosen on validation) |
| K-means | Groups users with similar taste (SVD to 50 dimensions, k = 32), then recommends what the group plays |
| Logistic Regression | Ranks candidate artists by total plays, recent plays, popularity and group popularity |

The K-means groups overlap considerably (silhouette score about 0.08), but many are recognisable, such as metal, hip hop, or jazz and classical listeners.

## Getting started

Requires Python 3.11.

```bash
git clone https://github.com/EngMengeang/music_recommendation.git
cd music_recommendation
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Train and score the baselines and ALS. The first run downloads the data (about 470 MB).

```bash
python src/train.py
```

Then run the K-means and Logistic Regression notebook, which uses the scores saved by the step above.

```bash
OPENBLAS_NUM_THREADS=1 jupyter nbconvert --to notebook --execute --inplace notebooks/clustering_kmeans_lr.ipynb
```

To read the results without running anything, open [the notebook](notebooks/clustering_kmeans_lr.ipynb).

## Project structure

```
music_recommendation/
├── notebooks/
│   └── clustering_kmeans_lr.ipynb   # K-means and Logistic Regression
├── reports/
│   ├── all_models.csv               # Scores for every model
│   ├── model_comparison.csv         # Scores from src/train.py
│   ├── metrics.json                 # ALS settings and scores
│   └── clustering_kmeans_lr.html    # Notebook exported as a web page
├── src/
│   ├── data_loader.py               # Download and load the data
│   ├── split.py                     # Per-user time split
│   ├── metrics.py                   # Precision@10 and Hit@10
│   └── train.py                     # Baselines and ALS
└── requirements.txt
```

## Limitations

- The split is by time **per user**, not at one shared date. Some training plays are later than other users' test plays, so scores may be optimistic.
- Logistic Regression uses recent listening, which the other models do not, so the comparison is not like for like.
- Offline scores show what users did play, not how they would react to a recommendation.
- Brand-new users and unplayed artists are not handled (cold start).
- Results come from one dataset and one random seed.

## Future work

- Content-based "similar songs" using Spotify audio features
- A hybrid model for cold start
- An API and a small web app

## Data

[Last.fm 1K](https://huggingface.co/datasets/matthewfranglen/lastfm-1k), originally collected by [Òscar Celma](http://ocelma.net/MusicRecommendationDataset/lastfm-1K.html) and distributed with permission of Last.fm for **non-commercial use**.

> Celma, O. (2010). *Music Recommendation and Discovery in the Long Tail*. Springer.
