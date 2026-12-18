# music_recommendation

Recommends artists using Last.fm 1K listening history.

## Setup (once)

Needs Python 3.11.

    git clone https://github.com/EngMengeang/music_recommendation.git
    cd music_recommendation
    python3.11 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Run

    source .venv/bin/activate
    python src/train.py

The first run downloads the Last.fm data (about 470 MB).

## Files

- `src/data_loader.py`: load the Last.fm files (downloads them if missing)
- `src/split.py`: split each user's history by time (80% train, 10% valid, 10% test)
- `src/metrics.py`: precision@10 and hit@10
- `src/train.py`: most popular, own favourites and ALS
- `reports/model_comparison.csv`: the scores

## Notes

- ALS settings are chosen on the validation part, not the test part.
- The split is per user, so one user's training plays can be later than another user's test plays.
- Last.fm data is for non-commercial use.
