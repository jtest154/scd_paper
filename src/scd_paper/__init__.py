"""The OOD re-embedding benchmarks of the SCD paper: the datasets and their
splits, the benchmark runners, and the paper's statistics.

SCD itself is the scdae package (``scdae.SCDAE``), which
``scd_paper.benchmark_ae`` uses to train it.

    from scd_paper import load_dataset
    ds = load_dataset("pancreas")        # 10,000-point subsample; ds.splits: train / OOD indices
"""
from .data import PAPER_DATASETS, load_dataset, make_splits

__all__ = ["PAPER_DATASETS", "load_dataset", "make_splits"]
__version__ = "0.1.0"
