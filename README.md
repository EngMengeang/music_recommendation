# music_recommendation

Recommends artists using Last.fm 1K listening history.

## Run

    cd ~/Desktop/music-recommendation
    source .venv/bin/activate
    python src/train.py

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
