"""Building the benchmark inputs from public data.

    python -m scd_paper.prep.tcga_gtex WORK_DIR       # recount3 -> data_tcga_gtex.mat + scVI input
    python -m scd_paper.prep.pancreas WORK_DIR        # GEO -> data_pancreas.mat
    python -m scd_paper.prep.scvi_pancreas WORK_DIR   # GEO -> scVI input (after scd_paper.prep.pancreas)
    python -m scd_paper.prep.scvi_heme WORK_DIR       # GEO -> scVI input

Downloads go to WORK_DIR. ``--check`` (tcga_gtex, pancreas) compares the rebuilt
file with the copy shipped in ``data/``. The heme input (``data_train_heme.mat``)
is built from the raw reads (SRA) by the scripts in ``extra/heme_preprocessing/``,
outside this package (they need STAR).
"""
from __future__ import annotations

import os
import subprocess

import numpy as np


def fetch(url: str, dest: str) -> str:
    """Download ``url`` to ``dest`` with curl unless it is already there."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    tmp = dest + ".part"
    subprocess.run(["curl", "-sSfL", "--retry", "5", "-o", tmp, url], check=True)
    os.replace(tmp, dest)
    return dest


def _strings(x) -> list[str]:
    """A MATLAB cell array of strings (as loaded by scipy) or a list, as a list of str."""
    return [str(np.ravel(v)[0]) if isinstance(v, np.ndarray) else str(v) for v in np.ravel(x)]


def compare_with_shipped(rebuilt: dict, shipped_file: str, numeric=(), labels=(), strings=(),
                         rtol: float = 1e-5) -> bool:
    """Print how a rebuilt input compares with the shipped one; True if they match.

    ``numeric`` keys must agree to ``rtol`` relative to the largest stored
    value, ``labels`` exactly, ``strings`` (cell arrays) as lists of strings.
    """
    import scipy.io as sio
    if not os.path.exists(shipped_file):
        print(f"check: {shipped_file} not found, nothing to compare")
        return True
    ref, ok = sio.loadmat(shipped_file), True
    for k in numeric:
        a, b = np.asarray(rebuilt[k], np.float64), np.asarray(ref[k], np.float64)
        same_shape = a.shape == b.shape
        diff = np.abs(a - b).max() if same_shape else np.inf
        good = same_shape and diff <= rtol * max(np.abs(b).max(), 1e-30)
        ok &= good
        print(f"check {k:12s} max |rebuilt - shipped| = {diff:.2e} (largest value {np.abs(b).max():.3g})"
              f" {'ok' if good else 'MISMATCH'}")
    for k in labels:
        good = np.array_equal(np.ravel(rebuilt[k]), np.ravel(ref[k]))
        ok &= good
        print(f"check {k:12s} {'identical' if good else 'MISMATCH'}")
    for k in strings:
        good = _strings(rebuilt[k]) == _strings(ref[k])
        ok &= good
        print(f"check {k:12s} {'identical' if good else 'MISMATCH'}")
    print("check: rebuilt file matches the shipped one" if ok else "check: DIFFERENCES found")
    return ok


def default_shipped(name: str) -> str:
    from scd_paper.data import DATASETS, default_data_dir
    return os.path.join(default_data_dir(), DATASETS[name])
