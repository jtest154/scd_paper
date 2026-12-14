"""Build ``data_pancreas.mat`` (Fig. 4C input) from public GEO data.

The 30 components are the first 30 principal components that Bastidas-Ponce
et al. (2019) published in their AnnData file (GEO GSE132188,
``GSE132188_adata.h5ad.h5``), scaled so that the mean squared norm of a cell
is 100: ``counts / sqrt(mv) * 10`` with ``mv = mean(sum(counts**2, 1))``.
Labels: ``day`` (L_day), ``clusters_fig3_final`` (L_type),
``clusters_fig2_final`` (L_type2); ``a`` holds the published loadings.

    python -m scd_paper.prep.pancreas WORK_DIR [--out_dir DIR] [--check]

Downloads the AnnData file (334 MB) into WORK_DIR (``scd_paper.prep.scvi_pancreas``
reads it there too) and writes ``data_pancreas.mat`` to ``--out_dir``
(default WORK_DIR). ``--check`` compares it with the shipped
``data/data_pancreas.mat``: labels and loadings exactly, ``counts`` to float32
rounding.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import scipy.io as sio

from . import compare_with_shipped, default_shipped, fetch

URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE132nnn/GSE132188/suppl/GSE132188_adata.h5ad.h5"
N_PCS = 30


def build(h5ad_path: str) -> dict:
    import h5py
    with h5py.File(h5ad_path, "r") as f:                       # pre-0.7 AnnData layout
        P = f["obsm"][:]["X_pca"][:, :N_PCS].astype(np.float32)
        obs = f["obs"][:]
        names = {k: [x.decode() for x in f[f"uns/{k}_categories"][:]]
                 for k in ("day", "clusters_fig3_final", "clusters_fig2_final")}
        loadings = f["uns/PCs_loading_hvg"][:]                  # (genes, 50)
    mv = np.mean(np.sum(P ** 2, axis=1), dtype=np.float32)
    counts = P / np.sqrt(mv) * np.float32(10)
    cell = lambda v: np.array(v, dtype=object).reshape(1, -1)
    return {
        "counts": counts,
        "L_day": obs["day"].astype(np.uint8).reshape(-1, 1),
        "L_type": obs["clusters_fig3_final"].astype(np.int8).reshape(-1, 1),
        "L_type2": obs["clusters_fig2_final"].astype(np.int8).reshape(-1, 1),
        "day_names": cell(names["day"]),
        "type_names": cell(names["clusters_fig3_final"]),
        "type2_names": cell(names["clusters_fig2_final"]),
        "mv": np.array([[mv]], dtype=np.float32),
        "a": loadings.T.astype(np.float32),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("work_dir")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--check", action="store_true", help="compare with the shipped data/data_pancreas.mat")
    a = p.parse_args(argv)
    h5ad = fetch(URL, os.path.join(a.work_dir, os.path.basename(URL)))
    d = build(h5ad)
    out = os.path.join(a.out_dir or a.work_dir, "data_pancreas.mat")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sio.savemat(out, d, do_compression=True)
    print(f"wrote {out}: {d['counts'].shape[0]} cells x {d['counts'].shape[1]} components", flush=True)
    if a.check:
        ok = compare_with_shipped(d, default_shipped("pancreas"), numeric=("counts", "mv", "a"),
                                  labels=("L_day", "L_type", "L_type2"),
                                  strings=("day_names", "type_names", "type2_names"))
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
