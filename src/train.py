import sys
import warnings

warnings.filterwarnings("ignore")

USAGE = """Train and evaluate everything, one stage at a time (the stages are the notebooks 02 to 05).

    python -m src.train preprocess        02  clean and split the data
    python -m src.train cluster           03  K-means and GMM for listeners, artists, songs  (--reuse: keep the chosen k)
    python -m src.train recommend         04  recommenders and their scores
    python -m src.train evaluate          05  leaderboard, significance, robustness  (--more-data: add the slow experiment)
    python -m src.train all

Settings: configs/config.yaml. Trained models: models/. Tables: reports/pipeline/.
"""

STAGES = ["preprocess", "cluster", "recommend", "evaluate"]


def main(argv):
    wanted = argv[1] if len(argv) > 1 else ""
    if wanted not in STAGES + ["all"]:
        print(USAGE)
        return 1
    for stage in (STAGES if wanted == "all" else [wanted]):
        print(f"\n=== {stage} ===", flush=True)
        if stage == "preprocess":
            from . import preprocessing as module
        elif stage == "cluster":
            from . import clustering as module
        elif stage == "recommend":
            from . import recommender as module
        else:
            from . import evaluation as module
        module.run(reuse="--reuse" in argv, more_data="--more-data" in argv)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
