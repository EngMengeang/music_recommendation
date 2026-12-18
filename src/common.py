"""Shared code for the experiment notebooks: load the data and score every method the same way."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from data_loader import load_plays
from split import split_by_time

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "processed"
RESULTS = ROOT / "reports" / "experiments"


def prepare():
    """Split once and save a small file, so each notebook starts quickly."""
    CACHE.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    plays = load_plays()
    train, valid, test = split_by_time(plays)
    table = pd.concat([train.assign(part=0), valid.assign(part=1), test.assign(part=2)])
    table["time"] = table["timestamp"].astype("datetime64[s]").astype("int64")
    table[["user", "artist", "time", "part"]].to_parquet(CACHE / "plays.parquet", index=False)
    names = plays.drop_duplicates("artist").sort_values("artist")["artist_name"].astype(str)
    names.to_frame().to_parquet(CACHE / "names.parquet", index=False)


class Data:
    """history = what a model may learn from. future = what we try to predict."""

    def __init__(self, stage):
        if not (CACHE / "plays.parquet").exists():
            prepare()  # first run on this computer
        table = pd.read_parquet(CACHE / "plays.parquet")
        last = {"valid": 0, "test": 1}[stage]  # valid: learn from train. test: learn from train + valid
        self.shape = (int(table["user"].max()) + 1, int(table["artist"].max()) + 1)
        self.plays = table[table["part"] <= last]
        self.R = self.matrix(self.plays)                                   # play counts
        self.future = self.matrix(table[table["part"] == last + 1]) > 0    # played later

    def matrix(self, plays, values=None):
        if values is None:
            values = np.ones(len(plays), dtype="float32")
        m = csr_matrix((values, (plays["user"].values, plays["artist"].values)), shape=self.shape, dtype="float32")
        m.sum_duplicates()
        return m


def top10(scores, R, new_only):
    if new_only:
        scores = scores.copy()
        rows, cols = R.nonzero()
        scores[rows, cols] = -np.inf  # never suggest an artist the user already played
    best = np.argpartition(-scores, 10, axis=1)[:, :10]
    order = np.argsort(-np.take_along_axis(scores, best, axis=1), axis=1, kind="stable")
    return np.take_along_axis(best, order, axis=1)


def evaluate(scores, data, new_only):
    """precision@10, hit@10 and ndcg@10 (ndcg gives more credit to correct artists near the top)."""
    truth = data.future.astype("float32")
    if new_only:
        truth = truth - truth.multiply(data.R > 0)
    truth = truth.tocsr()
    truth.eliminate_zeros()
    best = top10(scores, data.R, new_only)
    rows = np.repeat(np.arange(data.shape[0]), 10)
    hits = np.asarray(truth[rows, best.ravel()]).reshape(-1, 10)

    answers = np.diff(truth.indptr)
    users = answers > 0
    discount = 1 / np.log2(np.arange(10) + 2)
    ideal = np.cumsum(discount)[np.minimum(answers[users], 10) - 1]
    precision = hits[users].sum(axis=1) / 10
    return {"precision@10": precision.mean(), "hit@10": (hits[users].sum(axis=1) > 0).mean(),
            "ndcg@10": ((hits[users] * discount).sum(axis=1) / ideal).mean()}, precision


TASKS = {"all": False, "new": True}


def save_test(method, task, per_user):
    (CACHE / "per_user").mkdir(exist_ok=True)
    np.save(CACHE / "per_user" / f"{method}__{task}.npy", per_user)


def experiment(family, methods, valid=None, test=None):
    """methods: {name: (function, list of settings)}.

    Every setting is scored on VALID. Only the best one (per task) is then scored on TEST.
    """
    valid = valid or Data("valid")
    test = test or Data("test")
    rows = []
    for name, (function, grid) in methods.items():
        start = time.time()
        best = {}
        for settings in grid:
            scores = function(valid, **settings)
            for task, new_only in TASKS.items():
                result, _ = evaluate(scores, valid, new_only)
                rows.append({"method": name, "task": task, "split": "valid", "settings": json.dumps(settings), **result})
                if task not in best or result["precision@10"] > best[task][0]:
                    best[task] = (result["precision@10"], settings)
        done = {}
        for task, (_, settings) in best.items():
            key = json.dumps(settings)
            if key not in done:
                done[key] = function(test, **settings)
            result, per_user = evaluate(done[key], test, TASKS[task])
            save_test(name, task, per_user)
            rows.append({"method": name, "task": task, "split": "test", "settings": key, **result})
            print(f"{name:18s} {task:4s} test precision@10={result['precision@10']:.3f}  best settings={key}", flush=True)
        print(f"{'':18s} ({time.time() - start:.0f} seconds)", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / f"{family}.csv", index=False)
    return table


def summary(table):
    """One line per method: its best setting's valid and test precision."""
    best_valid = table[table["split"] == "valid"].groupby(["task", "method"])["precision@10"].max().rename("valid precision@10")
    test = table[table["split"] == "test"].set_index(["task", "method"])[["precision@10", "hit@10", "ndcg@10"]]
    return test.join(best_valid).sort_values(["task", "valid precision@10"], ascending=[True, False]).round(3)


def best_settings(method, task):
    """Read the settings that won on VALID, from the saved result files."""
    table = pd.concat(pd.read_csv(f) for f in RESULTS.glob("*.csv") if f.name[:2].isdigit())
    row = table[(table["method"] == method) & (table["task"] == task) & (table["split"] == "test")].iloc[0]
    return json.loads(row["settings"])
