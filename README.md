# Listener Segmentation and Personalized Music Recommendation

This project groups listeners by taste and then recommends artists and songs from those groups. It uses two datasets.

| Dataset | Size | Use |
|---|---|---|
| Last.fm 1K | 16.9 million plays, 992 listeners, 83,905 artists | cluster listeners and artists, recommend artists |
| Spotify Tracks | 89,578 songs after cleaning | cluster songs by sound and genre, recommend similar songs |

Two clustering models are compared, K-means and a Gaussian Mixture Model (GMM). The artist recommenders are popularity, the listener's own history, K-means groups, GMM groups (hard and soft), and two rankers (Logistic Regression and Random Forest).

## How the pieces fit

Clustering comes first and recommendation uses it. There is no correct answer for a clustering, so we cannot score the groups directly. The group recommender suggests what a listener's group plays, so its precision tells us how useful the groups are. This is why the number of listener groups (k) is chosen by recommendation precision on the valid part, and why the two result sections below depend on each other.

Each listener's history is split by time. The oldest 80 % is used to learn, the next 10 % (valid) to choose settings, and the newest 10 % (test) to report scores. The winner is picked on valid, never on test.

## Clustering results

K-means and a GMM were run on listeners, artists and songs.

Listeners, on the valid part. Precision@10 is the score of the group recommender.

| Model | k | Silhouette | Precision@10, any artist | Precision@10, new artists |
|---|---:|---:|---:|---:|
| K-means | 32 | 0.123 | 0.451 | 0.066 |
| GMM (diag), hard group | 48 | 0.100 | 0.458 | 0.064 |
| GMM (diag), soft blend | 48 | 0.100 | 0.469 | 0.065 |

- The elbow of K-means has no bend, and its silhouette peaks at only 0.15 (k = 4). The GMM's BIC is lowest at k = 16, but precision keeps rising until about k = 48. No plot gives one clear k, because taste is a continuum.
- k is the smallest value whose valid precision is within 3 % of the best. The best is 0.463 at k = 96, which gives k = 32 for K-means and k = 48 for the GMM.
- The groups are only moderately stable. The adjusted Rand index (1 means identical) is 0.46 across random starts and 0.49 between train-only and train+valid history for K-means. For the GMM it is 0.46 and 0.47. A real system should re-assign listeners from recent history.
- On average a listener is 98 % sure of one GMM group, so the soft blend adds little.

Artists. K-means with k = 20 has a silhouette of 0.24 and gives genre-like groups. The GMM has 0.20. The two groupings agree only in part (ARI 0.48).

Songs, on the valid part, with 9 audio features plus genre (genre weight 3.0) and k = 100 for both models.

| Model | Silhouette | Same genre | Neighbours kept |
|---|---:|---:|---:|
| K-means | 0.289 | 99.6 % | 0.91 |
| GMM (diag) | 0.246 | 100 % | 0.97 |

Neighbours kept is the share of the true 10 nearest songs that a search inside the cluster still finds. Same genre is high partly because genre is part of the song vector.

As hard groups the two models are about equal. The GMM is a little better at soft membership and at keeping song neighbours. K-means is simpler and has the higher silhouette.

## Recommendation results

Precision@10 is the share of the 10 suggested artists that the listener played later. These scores are on the test part.

| Task | Best method | precision@10 | Popularity |
|---|---|---:|---:|
| Next listens (any artist, replays included) | Logistic Regression | 0.778 | 0.285 |
| Discovery (artists never played before) | K-means group and GMM soft, tied | 0.066 and 0.068 | 0.052 |

| Method | Next listens | Discovery |
|---|---:|---:|
| Logistic Regression | 0.778 | 0.062 |
| Random Forest | 0.771 | 0.055 |
| Own history only | 0.720 | not applicable |
| GMM group (soft) | 0.456 | 0.068 |
| K-means group | 0.452 | 0.066 |
| GMM group (hard) | 0.446 | 0.067 |
| Popularity | 0.285 | 0.052 |

- For next listens the rankers are far ahead. They use the listener's own history, and 84 % of future plays are artists the listener already knows.
- For discovery, K-means, the GMM and Logistic Regression cannot be told apart in a bootstrap test, and all beat popularity. K-means is the simplest of them.
- If the group labels are shuffled, precision falls to 0.289, which is the popularity level (0.285). So the groups do hold information.
- On test songs, searching only inside a song's cluster finds 92 % (K-means) or 95 % (GMM) of the true 10 nearest songs. It looks at about 1 % of the catalogue.

## Run it

Python 3.11 or newer.

```bash
git clone https://github.com/EngMengeang/music_recommendation.git
cd music_recommendation
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export OPENBLAS_NUM_THREADS=4
python -m src.train all            # downloads the data (about 470 MB), trains and evaluates
streamlit run app/main.py          # opens the app
```

The pipeline can also run one stage at a time. Each stage matches a notebook.

| Command | Notebook | What it does |
|---|---|---|
| `python -m src.train preprocess` | 02 | download, clean, split by time, build matrices and vectors |
| `python -m src.train cluster` | 03 | K-means and GMM for listeners, artists and songs, and choose k (`--reuse` keeps the chosen k) |
| `python -m src.train recommend` | 04 | all recommenders and their scores |
| `python -m src.train evaluate` | 05 | leaderboard, significance tests, robustness checks (`--more-data` adds a slow experiment) |

Settings such as split sizes, k values, paths and the seed are in `configs/config.yaml`. Trained models are saved in `models/` and tables in `reports/pipeline/`.

## The app

The app has two pages and a white theme.

- Clustering shows the listener groups on a map with the artists each group plays, for K-means or GMM. It also lets you browse the song clusters.
- Recommendation suggests artists for a listener in the data and shows which suggestions the listener really played later. It also suggests artists from a few artists you type, and songs similar to one you pick.

## Notebooks

The notebooks explain each decision. Run them in order. They do not import anything from `src/`.

| Notebook | Content |
|---|---|
| `01_eda` | data quality, patterns in listening, and a first look at clustering and recommendation |
| `02_preprocessing` | cleaning, the time split, filters and the saved files |
| `03_clustering` | elbow and silhouette compared, K-means against GMM, stability |
| `04_recommendation` | every recommender and the leaderboard |
| `05_evaluation` | significance tests, the shuffled-group check, history length, more data |

The notebooks write to `data/processed/` and `reports/evaluation/`. The `src.train` pipeline writes to `models/` and `reports/pipeline/`, so the two do not overwrite each other. Their scores agree to within 0.001.

## Project structure

```
music_recommendation/
├── src/
│   ├── data_loader.py    # download and load data, precision/hit/ndcg scoring
│   ├── preprocessing.py  # clean, split by time, build matrices and vectors
│   ├── features.py       # user, artist and song vectors, candidate tables for the rankers
│   ├── clustering.py     # K-means and GMM, choosing k, saving models
│   ├── recommender.py    # popularity, group, GMM and ranker recommenders
│   ├── evaluation.py     # leaderboard, significance, robustness
│   ├── train.py          # python -m src.train <stage>
│   └── predict.py        # what the app calls
├── app/                  # Streamlit app: main.py, theme.py, services.py, views/
├── configs/config.yaml   # all settings
├── models/               # trained clustering models
├── notebooks/            # 01 to 05
├── reports/              # evaluation/ from the notebooks, pipeline/ from src.train
└── data/                 # raw/ and processed/ (not in git)
```

## Limitations

- Each user's history is split by position, not at one shared date, so scores may be too optimistic.
- Several models were compared on the same test set. Small gaps, for example between the group models, are not reliable.
- Offline scores show what users did play. They do not show how users would react to a recommendation.
- Discovery precision is low for every method, about 6 to 7 %.
- There is no listening data for songs. The history-based song method was tested on 15 invented listeners, so it shows that the method runs, not what real people like.
- The groups are only moderately stable.

## Contributors

- [Nhaaa4](https://github.com/Nhaaa4)
- [EngMengeang](https://github.com/EngMengeang)
- [VisaHuy](https://github.com/VisaHuy)
- [SeilaCP](https://github.com/SeilaCP)
- [Sovannath](https://github.com/Sovannath)

## Data

- [Last.fm 1K](https://huggingface.co/datasets/matthewfranglen/lastfm-1k), from [Òscar Celma](http://ocelma.net/MusicRecommendationDataset/lastfm-1K.html), for non-commercial use.
- [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset).

> Celma, O. (2010). *Music Recommendation and Discovery in the Long Tail*. Springer.
