"""Benchmarks and the train / val / calib / test split.

Each data/<benchmark>.jsonl.gz holds one instruction per line: the text that is embedded
(`question`), a grouping field (`subject`) and the binary outcome of the target policy
(`reward`, 1 = the policy answered correctly). The outcomes are those of Qwen3-4B-Thinking-2507.

The split is 80 / 6.7 / 6.7 / 6.7 and is determined by the seed alone: three nested random
train/test partitions, identical to `datasets.Dataset.train_test_split(test_size, seed=seed)`.
Seed 0 gives the splits used in the paper.
"""
import gzip
import json
import os
from math import ceil

import numpy as np

BENCHMARKS = ["mmlu", "trivia", "cqa", "swag", "medmcqa"]
SPLITS = ("train", "val", "calib", "test")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def load_benchmark(name, data_dir=DATA_DIR):
    """{field: list} over the instructions of one benchmark, in file order."""
    with gzip.open(os.path.join(data_dir, f"{name}.jsonl.gz"), "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return {k: [r[k] for r in rows] for k in ("question", "subject", "reward")}


def _partition(idx, test_size, seed):
    """(train, test) positions; the same permutation as datasets' train_test_split."""
    n_test = ceil(test_size * len(idx))
    perm = np.random.default_rng(seed).permutation(len(idx))
    return idx[perm[n_test:]], idx[perm[:n_test]]


def split_indices(n, seed=0):
    train, rest = _partition(np.arange(n), 0.2, seed)
    rest, calib = _partition(rest, 1 / 3, seed)
    val, test = _partition(rest, 0.5, seed)
    return {"train": train, "val": val, "calib": calib, "test": test}


def load_splits(name, seed=0, data_dir=DATA_DIR):
    """{split: {field: list}}. D_train fits, D_val selects, D_calib calibrates, D_test evaluates."""
    d = load_benchmark(name, data_dir)
    return {s: {k: [v[i] for i in ix] for k, v in d.items()}
            for s, ix in split_indices(len(d["question"]), seed).items()}


def labels(name, seed=0, data_dir=DATA_DIR):
    return {s: np.asarray(d["reward"], dtype=int) for s, d in load_splits(name, seed, data_dir).items()}
