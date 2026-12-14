"""
scd_paper.benchmark_scvi -- OOD re-embedding benchmark for scVI, on raw counts.

Inputs: ``data_scvi_{dataset}.npz`` (counts) and ``data_scvi_{dataset}_meta.mat``
(labels) in the data directory, written by :mod:`scd_paper.prep`. A random
subsample of 10,000 cells is kept (RandomState(0), as in
:func:`scd_paper.data.load_dataset`) and split as in
:func:`scd_paper.data.make_splits`. Replicate r uses seed 100r+42. Requires
the ``scvi`` extra.

    python -m scd_paper.benchmark_scvi --datasets heme pancreas tcga_gtex

Output (in --out_dir): benchmark_embeddings_{dataset}_scvi{tag}_nc{NC}.{json,mat}
"""
import argparse
import os
import time
import warnings

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr

from .data import default_data_dir, make_splits
from .fileio import save_embeddings

warnings.filterwarnings("ignore")

SCVI_DATASETS = ("heme", "pancreas", "tcga_gtex")


def load_scvi_dataset(name, data_dir=None):
    d = data_dir or default_data_dir()
    X = sp.load_npz(os.path.join(d, f"data_scvi_{name}.npz")).tocsr()
    meta = sio.loadmat(os.path.join(d, f"data_scvi_{name}_meta.mat"))
    return X, meta["L_day"].ravel(), meta["L_type"].ravel()


def evaluate_consistency(emb_all, emb_split, train_idx, ood_idx, k=50):
    """Consistency summary printed during the run and stored in the JSON output
    (the paper's statistics are computed by scd_paper.analyze).

    emb_split is aligned to emb_all (orthogonal Procrustes after centring and
    scaling). The distances from at most 3,000 OOD cells to at most 3,000
    training cells (RandomState(42)) are compared: Spearman and Pearson
    correlations, overlap of the k nearest training cells, and the mean
    displacement of the OOD cells between the two embeddings.
    """
    mtx1 = emb_all.copy()
    mtx2 = emb_split.copy()
    mtx1 -= mtx1.mean(0); mtx2 -= mtx2.mean(0)
    norm1 = np.linalg.norm(mtx1, 'fro')
    norm2 = np.linalg.norm(mtx2, 'fro')
    if norm1 > 0: mtx1 /= norm1
    if norm2 > 0: mtx2 /= norm2
    U, _, Vt = np.linalg.svd(mtx2.T @ mtx1, full_matrices=False)
    R = U @ Vt
    mtx2_aligned = (mtx2 @ R) * norm1

    rng = np.random.RandomState(42)
    ood_sub = ood_idx if len(ood_idx) <= 3000 else rng.choice(ood_idx, 3000, replace=False)
    train_sub = train_idx if len(train_idx) <= 3000 else rng.choice(train_idx, 3000, replace=False)

    dist_all_full = cdist(emb_all[ood_sub], emb_all[train_sub])
    dist_split_full = cdist(mtx2_aligned[ood_sub], mtx2_aligned[train_sub])

    knn_all = np.argsort(dist_all_full, axis=1)[:, :k]
    knn_split = np.argsort(dist_split_full, axis=1)[:, :k]
    overlaps = [len(set(a) & set(b)) / k for a, b in zip(knn_all, knn_split)]
    knn_overlap = np.mean(overlaps)

    d1 = dist_all_full.ravel()
    d2 = dist_split_full.ravel()
    sp_r, _ = spearmanr(d1, d2)
    pe_r, _ = pearsonr(d1, d2)

    displacement = np.linalg.norm(emb_all[ood_sub] - mtx2_aligned[ood_sub], axis=1).mean()

    return {
        'spearman_r': float(sp_r),
        'pearson_r': float(pe_r),
        'knn_overlap_k50': float(knn_overlap),
        'mean_ood_displacement': float(displacement),
    }


def run_scvi(X_sparse, train_idx, ood_idx, seed, n_components=3,
             n_layers=1, n_hidden=128, max_epochs=400, rep=0, **kw):
    """Two scVI models with the same settings, one trained on all cells and one
    on the cells train_idx; returns the latent representation of all cells by
    each (emb_all, emb_split). Early stopping (patience 40) monitors a held-out
    10% of a model's training cells (15% for the model on train_idx if it has
    fewer than 500 cells); with fewer than 100 cells there is no early
    stopping and nothing is held out."""
    import scvi
    import anndata as ad
    import torch

    scvi.settings.seed = seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    N, G = X_sparse.shape

    # below this many cells: no early stopping, nothing held out
    SMALL_THRESHOLD = 100
    if N >= SMALL_THRESHOLD:
        use_early_stopping = True
        train_size = 0.9
    else:
        use_early_stopping = False
        train_size = 1.0

    # ── Full embedding (train on all cells) ──
    adata_all = ad.AnnData(X=X_sparse.copy())
    scvi.model.SCVI.setup_anndata(adata_all)
    model_all = scvi.model.SCVI(
        adata_all,
        n_latent=n_components,
        n_layers=n_layers,
        n_hidden=n_hidden,
    )
    model_all.train(max_epochs=max_epochs, train_size=train_size,
                    early_stopping=use_early_stopping,
                    early_stopping_patience=40 if use_early_stopping else None)
    emb_all = model_all.get_latent_representation().astype(np.float32)

    # ── Split embedding (train on train cells only) ──
    adata_train = ad.AnnData(X=X_sparse[train_idx].copy())
    scvi.model.SCVI.setup_anndata(adata_train)
    model_train = scvi.model.SCVI(
        adata_train,
        n_latent=n_components,
        n_layers=n_layers,
        n_hidden=n_hidden,
    )
    n_train = len(train_idx)
    if n_train >= SMALL_THRESHOLD:
        use_es_split = True
        train_size_split = 0.9 if n_train >= 500 else 0.85
    else:
        use_es_split = False
        train_size_split = 1.0
    model_train.train(max_epochs=max_epochs, train_size=train_size_split,
                      early_stopping=use_es_split,
                      early_stopping_patience=40 if use_es_split else None)

    # latent representation of all cells by the model trained on train_idx
    # (same genes, same variable names)
    adata_full_for_predict = ad.AnnData(X=X_sparse.copy())
    adata_full_for_predict.var_names = adata_train.var_names
    emb_split = model_train.get_latent_representation(adata_full_for_predict).astype(np.float32)

    return emb_all, emb_split


METHODS = [
    ('scVI',          run_scvi, {'n_layers': 1, 'n_hidden': 128}),
    ('scVI_2layer',   run_scvi, {'n_layers': 2, 'n_hidden': 128}),
    ('scVI_large',    run_scvi, {'n_layers': 3, 'n_hidden': 200}),
]


def main(argv=None):
    p = argparse.ArgumentParser(description="scVI OOD benchmark")
    p.add_argument("--datasets", nargs="+", required=True, choices=SCVI_DATASETS)
    p.add_argument("--data_dir", default=None)
    p.add_argument("--out_dir", default="results")
    p.add_argument("--tag", default="")
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--n_components", type=int, default=3)
    p.add_argument("--subsample", type=int, default=10000)
    p.add_argument("--n_reps", type=int, default=10)
    p.add_argument("--max_epochs", type=int, default=1000)
    args = p.parse_args(argv)
    NC, N_REPS = args.n_components, args.n_reps
    os.makedirs(args.out_dir, exist_ok=True)
    methods = [m for m in METHODS if not args.methods or m[0] in args.methods]
    print(f"Settings: {vars(args)}", flush=True)
    for DATASET in args.datasets:
        X, L_day, L_type = load_scvi_dataset(DATASET, args.data_dir)
        N = X.shape[0]
        if args.subsample > 0 and N > args.subsample:
            rng = np.random.RandomState(0)
            sub_idx = rng.choice(N, args.subsample, replace=False)
            X, L_day, L_type = X[sub_idx], L_day[sub_idx], L_type[sub_idx]
        splits = make_splits(L_day, L_type, DATASET)
        for sn, (tr, od) in splits.items():
            print(f"[{DATASET}] split '{sn}': train={len(tr)}, ood={len(od)}, X={X.shape}", flush=True)
        results, embeddings = {}, {}
        for method_name, method_fn, method_kw in methods:
            results[method_name], embeddings[method_name] = {}, {}
            for split_name, (train_idx, ood_idx) in splits.items():
                print(f"\n[{DATASET}] Method: {method_name} | Split: {split_name}", flush=True)
                rep_results, rep_embeddings = [], []
                for rep in range(N_REPS):
                    seed = rep * 100 + 42
                    t0 = time.time()
                    try:
                        emb_all, emb_split = method_fn(X, train_idx, ood_idx, seed, n_components=NC,
                                                       max_epochs=args.max_epochs, rep=rep, **method_kw)
                        metrics = evaluate_consistency(emb_all, emb_split, train_idx, ood_idx)
                        metrics.update(time_s=time.time() - t0, success=True, actual_nc=emb_all.shape[1])
                        rep_results.append(metrics)
                        rep_embeddings.append({"emb_all": emb_all.astype(np.float32),
                                               "emb_split": emb_split.astype(np.float32)})
                        print(f"  Rep {rep}: spear={metrics['spearman_r']:.3f}  "
                              f"knn50={metrics['knn_overlap_k50']:.3f}  t={metrics['time_s']:.1f}s", flush=True)
                    except Exception as e:
                        import traceback
                        traceback.print_exc()
                        rep_results.append({"success": False, "error": str(e)})
                        rep_embeddings.append(None)
                results[method_name][split_name] = rep_results
                embeddings[method_name][split_name] = rep_embeddings
        stem = os.path.join(args.out_dir, f"benchmark_embeddings_{DATASET}_scvi{args.tag}_nc{NC}")
        save_embeddings(stem, results, embeddings, [m[0] for m in methods], splits, L_day, L_type, NC, N_REPS)


if __name__ == "__main__":
    main()
