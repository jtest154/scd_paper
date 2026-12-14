"""The datasets of the OOD benchmarks: loading, the 10,000-point subsample and
the train/OOD splits.

``load_dataset`` reads a processed input (``data/*.mat``), keeps a random
subsample of 10,000 points (``numpy.random.RandomState(0)``) and returns the
dataset's splits (``make_splits``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import scipy.io as sio

#: The paper's OOD benchmarks (Figs. 3C, 4C, 5C) and their processed inputs.
DATASETS = {
    "heme": "data_train_heme.mat",
    "pancreas": "data_pancreas.mat",
    "tcga_gtex": "data_tcga_gtex.mat",
}
PAPER_DATASETS = tuple(DATASETS)


def default_data_dir() -> str:
    """Where the processed ``.mat`` inputs live.

    ``$SCD_DATA_DIR`` if set; else ``data/`` next to ``src/`` (editable /
    source checkout); else ``./data`` in the working directory (wheel install).
    """
    env = os.environ.get("SCD_DATA_DIR")
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    src_tree = os.path.abspath(os.path.join(here, "..", "..", "data"))
    if os.path.isdir(src_tree):
        return src_tree
    return os.path.abspath("data")


@dataclass
class Dataset:
    name: str
    X: np.ndarray          # (N, D) float64 features (30 projected components)
    L_day: np.ndarray      # (N,) day / condition label
    L_type: np.ndarray     # (N,) cell / sample type label
    sub_idx: np.ndarray    # (N,) rows of the input file that were kept (subsample)
    splits: dict           # split_name -> (train_idx, ood_idx)


def make_splits(L_day: np.ndarray, L_type: np.ndarray, dataset: str) -> dict:
    """Build the train/OOD split(s) for the given dataset."""
    N = len(L_day)
    all_idx = np.arange(N)
    splits = {}
    if dataset == "heme":
        # Fig. 3: train on day-2 cells, predict days 4 and 6.
        mask = L_day == 2
        splits["train_day2"] = (all_idx[mask], all_idx[~mask])
    elif dataset == "pancreas":
        # Fig. 4: train on EP cells only (type 9 = Ngn3-low EP, 10 = Ngn3-high EP).
        mask = (L_type == 9) | (L_type == 10)
        splits["train_type_9_10"] = (all_idx[mask], all_idx[~mask])
    elif dataset == "tcga_gtex":
        # Fig. 5: hold out every BRCA sample (L_type 10 == 'BRCA').
        mask = L_type != 10
        splits["BRCA"] = (all_idx[mask], all_idx[~mask])
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    return splits


def load_dataset(name: str, data_dir: str | None = None, subsample: int = 10000) -> Dataset:
    """Load a processed dataset. If it has more than ``subsample`` points (0: keep
    all), keep a random subsample of that many (``RandomState(0)``)."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    d = data_dir or default_data_dir()
    mat = sio.loadmat(os.path.join(d, DATASETS[name]))
    X, L_day, L_type = mat["counts"], mat["L_day"], mat["L_type"]
    X = np.asarray(X).astype(np.float64)
    L_day = np.asarray(L_day).ravel()
    L_type = np.asarray(L_type).ravel()
    N = X.shape[0]
    sub_idx = np.arange(N)
    if subsample > 0 and N > subsample:
        rng = np.random.RandomState(0)
        sub_idx = rng.choice(N, subsample, replace=False)
        X, L_day, L_type = X[sub_idx], L_day[sub_idx], L_type[sub_idx]
    return Dataset(name, X, L_day, L_type, sub_idx, make_splits(L_day, L_type, name))
