"""
scd_paper.benchmark_manifold -- OOD re-embedding benchmark for the methods
that are not autoencoders: PCA, UMAP, Isomap, PHATE, t-SNE (openTSNE) and
PaCMAP.

For every method, split and replicate r, one model is fitted on all points
(seed 100r+42) and one on the split's training points (seed 100r+43); the
second embeds the OOD points with the method's transform. PCA is not run on
tcga_gtex (the paper does not report it in Fig. 5C). Requires the
``baselines`` extra.

    python -m scd_paper.benchmark_manifold --datasets heme pancreas tcga_gtex

Output (in --out_dir): benchmark_embeddings_{dataset}_manifold{tag}_nc{NC}.{json,mat}
"""
import argparse
import fnmatch
import os
import time
import warnings

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr

from .data import DATASETS, load_dataset
from .fileio import save_embeddings

warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────────
# Method wrappers
# Each returns (embed_all, embed_split) — both (N, nc)
# ──────────────────────────────────────────────────

def run_pca(X_all, train_idx, ood_idx, seed, n_components=3, seed_split=None, **kw):
    if seed_split is None: seed_split = seed + 1
    from sklearn.decomposition import PCA
    pca_all = PCA(n_components=n_components, random_state=seed).fit_transform(X_all)
    pca_train = PCA(n_components=n_components, random_state=seed_split).fit(X_all[train_idx])
    embed_split = np.zeros_like(pca_all)
    embed_split[train_idx] = pca_train.transform(X_all[train_idx])
    embed_split[ood_idx] = pca_train.transform(X_all[ood_idx])
    return pca_all, embed_split


def run_umap(X_all, train_idx, ood_idx, seed, n_components=3, init='spectral', n_neighbors=15, seed_split=None, **kw):
    if seed_split is None: seed_split = seed + 1
    import umap
    um_all = umap.UMAP(n_components=n_components, random_state=seed,
                       n_neighbors=n_neighbors, min_dist=0.1, init=init)
    emb_all = um_all.fit_transform(X_all)
    um_split = umap.UMAP(n_components=n_components, random_state=seed_split,
                         n_neighbors=n_neighbors, min_dist=0.1, init=init)
    um_split.fit(X_all[train_idx])
    embed_split = np.zeros_like(emb_all)
    embed_split[train_idx] = um_split.transform(X_all[train_idx])
    embed_split[ood_idx] = um_split.transform(X_all[ood_idx])
    return emb_all, embed_split


def run_isomap(X_all, train_idx, ood_idx, seed, n_components=3, n_neighbors=15, seed_split=None, **kw):
    from sklearn.manifold import Isomap
    iso_all = Isomap(n_components=n_components, n_neighbors=n_neighbors)
    emb_all = iso_all.fit_transform(X_all)
    iso_split = Isomap(n_components=n_components, n_neighbors=n_neighbors)
    iso_split.fit(X_all[train_idx])
    embed_split = np.zeros_like(emb_all)
    embed_split[train_idx] = iso_split.transform(X_all[train_idx])
    embed_split[ood_idx] = iso_split.transform(X_all[ood_idx])
    return emb_all, embed_split


def run_phate(X_all, train_idx, ood_idx, seed, n_components=3, mds_solver='sgd', knn=5, seed_split=None, **kw):
    if seed_split is None: seed_split = seed + 1
    import phate
    ph_all = phate.PHATE(n_components=n_components, random_state=seed,
                         n_jobs=-1, verbose=0, mds_solver=mds_solver, knn=knn)
    emb_all = ph_all.fit_transform(X_all)
    ph_split = phate.PHATE(n_components=n_components, random_state=seed_split,
                           n_jobs=-1, verbose=0, mds_solver=mds_solver, knn=knn)
    ph_split.fit(X_all[train_idx])
    embed_split = np.zeros_like(emb_all)
    embed_split[train_idx] = ph_split.transform(X_all[train_idx])
    embed_split[ood_idx] = ph_split.transform(X_all[ood_idx])
    return emb_all, embed_split


def run_openTSNE(X_all, train_idx, ood_idx, seed, n_components=3,
                 initialization='pca', seed_split=None, **kw):
    """t-SNE (openTSNE). Its transform supports 2D embeddings only, so
    n_components is capped at 2."""
    if seed_split is None: seed_split = seed + 1
    from openTSNE import TSNE as oTSNE
    nc = min(n_components, 2)
    tsne_all = oTSNE(n_components=nc, random_state=seed, n_jobs=-1,
                     verbose=False, initialization=initialization)
    emb_all = tsne_all.fit(X_all)
    tsne_split = oTSNE(n_components=nc, random_state=seed_split, n_jobs=-1,
                       verbose=False, initialization=initialization)
    emb_train = tsne_split.fit(X_all[train_idx])
    embed_split = np.zeros((X_all.shape[0], nc), dtype=np.float64)
    embed_split[train_idx] = np.array(emb_train)
    emb_ood = emb_train.transform(X_all[ood_idx])
    embed_split[ood_idx] = np.array(emb_ood)
    return np.array(emb_all), embed_split


def run_pacmap(X_all, train_idx, ood_idx, seed, n_components=3, seed_split=None, **kw):
    if seed_split is None: seed_split = seed + 1
    import pacmap
    pm_all = pacmap.PaCMAP(n_components=n_components, random_state=seed)
    emb_all = pm_all.fit_transform(X_all)
    pm_split = pacmap.PaCMAP(n_components=n_components, random_state=seed_split)
    train_data = X_all[train_idx]
    pm_split.fit(train_data)
    embed_split = np.zeros_like(emb_all)
    embed_split[train_idx] = pm_split.transform(train_data, basis=train_data)
    embed_split[ood_idx] = pm_split.transform(X_all[ood_idx], basis=train_data)
    return emb_all, embed_split


def evaluate_consistency(emb_all, emb_split, train_idx, ood_idx, k=50):
    """Consistency summary printed during the run and stored in the JSON output
    (the paper's statistics are computed by scd_paper.analyze).

    emb_split is aligned to emb_all (both centred and scaled to unit Frobenius
    norm, orthogonal Procrustes rotation, then scaled to emb_all's norm). The
    distances from at most 3,000 OOD points to at most 3,000 training points
    (RandomState(42)) are compared: Spearman and Pearson correlations, overlap
    of the k nearest training points, and the mean displacement of the OOD
    points between the two embeddings.
    """
    mtx1 = emb_all.copy()
    mtx2 = emb_split.copy()
    mtx1 -= mtx1.mean(0); mtx2 -= mtx2.mean(0)
    norm1 = np.sqrt((mtx1**2).sum()); norm2 = np.sqrt((mtx2**2).sum())
    mtx1 /= (norm1 + 1e-12); mtx2 /= (norm2 + 1e-12)
    U, _, Vt = np.linalg.svd(mtx2.T @ mtx1)
    R = U @ Vt
    mtx2_aligned = mtx2 @ R
    emb_split_aligned = mtx2_aligned * norm1

    max_ood = min(len(ood_idx), 3000)
    max_train = min(len(train_idx), 3000)
    rng = np.random.RandomState(42)
    ood_sub = rng.choice(ood_idx, max_ood, replace=False)
    train_sub = rng.choice(train_idx, max_train, replace=False)

    emb_all_std = emb_all.copy()
    emb_all_std -= emb_all_std.mean(0)
    emb_all_std /= (np.sqrt((emb_all_std**2).sum()) + 1e-12)
    emb_all_std *= norm1

    dist_all = cdist(emb_all_std[ood_sub], emb_all_std[train_sub]).ravel()
    dist_split = cdist(emb_split_aligned[ood_sub], emb_split_aligned[train_sub]).ravel()

    spearman_r, _ = spearmanr(dist_all, dist_split)
    pearson_r, _ = pearsonr(dist_all, dist_split)

    dist_all_full = cdist(emb_all_std[ood_sub], emb_all_std[train_sub])
    dist_split_full = cdist(emb_split_aligned[ood_sub], emb_split_aligned[train_sub])
    knn_all = np.argsort(dist_all_full, axis=1)[:, :k]
    knn_split = np.argsort(dist_split_full, axis=1)[:, :k]
    overlaps = [len(set(knn_all[i]) & set(knn_split[i])) / k for i in range(max_ood)]
    knn_overlap = np.mean(overlaps)

    disp = np.sqrt(((emb_all_std[ood_sub] - emb_split_aligned[ood_sub])**2).sum(1))
    mean_displacement = disp.mean()

    return {
        'spearman_r': float(spearman_r),
        'pearson_r': float(pearson_r),
        'knn_overlap_k50': float(knn_overlap),
        'mean_ood_displacement': float(mean_displacement),
    }


# ──────────────────────────────────────────────────
# Registry
METHODS = [
    # PCA
    ('PCA',                    run_pca,             {}),

    # UMAP — 3 initializations (n_neighbors=15)
    ('UMAP_spectral',          run_umap,            {'init': 'spectral'}),
    ('UMAP_random',            run_umap,            {'init': 'random'}),
    ('UMAP_pca',               run_umap,            {'init': 'pca'}),
    # UMAP — n_neighbors sweep (spectral init)
    ('UMAP_nn5',               run_umap,            {'init': 'spectral', 'n_neighbors': 5}),
    ('UMAP_nn30',              run_umap,            {'init': 'spectral', 'n_neighbors': 30}),
    ('UMAP_nn50',              run_umap,            {'init': 'spectral', 'n_neighbors': 50}),
    ('UMAP_nn100',             run_umap,            {'init': 'spectral', 'n_neighbors': 100}),

    # Isomap — n_neighbors sweep
    ('Isomap_nn5',             run_isomap,          {'n_neighbors': 5}),
    ('Isomap_nn15',            run_isomap,          {'n_neighbors': 15}),
    ('Isomap_nn30',            run_isomap,          {'n_neighbors': 30}),
    ('Isomap_nn50',            run_isomap,          {'n_neighbors': 50}),

    # PHATE — 2 solvers + knn sweep (sgd solver)
    ('PHATE_sgd',              run_phate,           {'mds_solver': 'sgd', 'knn': 5}),
    ('PHATE_smacof',           run_phate,           {'mds_solver': 'smacof', 'knn': 5}),
    ('PHATE_sgd_knn10',        run_phate,           {'mds_solver': 'sgd', 'knn': 10}),
    ('PHATE_sgd_knn15',        run_phate,           {'mds_solver': 'sgd', 'knn': 15}),
    ('PHATE_sgd_knn30',        run_phate,           {'mds_solver': 'sgd', 'knn': 30}),

    # openTSNE — 3 inits (capped at 2D)
    ('openTSNE_pca',           run_openTSNE,        {'initialization': 'pca'}),
    ('openTSNE_random',        run_openTSNE,        {'initialization': 'random'}),
    ('openTSNE_spectral',      run_openTSNE,        {'initialization': 'spectral'}),

    # PaCMAP
    ('PaCMAP',                 run_pacmap,          {}),
]

# Methods the paper does not report for a dataset (Fig. 5C omits PCA).
NOT_REPORTED = {"tcga_gtex": {"PCA"}}


def main(argv=None):
    parser = argparse.ArgumentParser(description="OOD re-embedding benchmark (manifold baselines)")
    parser.add_argument("--datasets", type=str, nargs="+", default=["heme"], choices=list(DATASETS.keys()))
    parser.add_argument("--methods", type=str, nargs="+", default=None,
                        help="Method names or glob patterns (default: all)")
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--n_components", type=int, default=3)
    parser.add_argument("--subsample", type=int, default=10000)
    parser.add_argument("--n_reps", type=int, default=10)
    args = parser.parse_args(argv)
    NC, N_REPS = args.n_components, args.n_reps
    os.makedirs(args.out_dir, exist_ok=True)
    methods = METHODS
    if args.methods:
        methods = [m for m in METHODS if any(fnmatch.fnmatch(m[0], p) for p in args.methods)]
    print(f"Settings: {vars(args)}", flush=True)

    for DATASET in args.datasets:
        print(f"\n{'#'*70}\n# DATASET: {DATASET}\n{'#'*70}", flush=True)
        ds = load_dataset(DATASET, args.data_dir, args.subsample)
        X, L_day, L_type, splits = ds.X, ds.L_day, ds.L_type, ds.splits
        for sn, (tr, od) in splits.items():
            print(f"  Split '{sn}': train={len(tr)}, ood={len(od)}", flush=True)
        results, embeddings = {}, {}
        ds_methods = [m for m in methods if m[0] not in NOT_REPORTED.get(DATASET, ())]
        for method_name, method_fn, method_kw in ds_methods:
            results[method_name], embeddings[method_name] = {}, {}
            for split_name, (train_idx, ood_idx) in splits.items():
                print(f"\n{'='*60}\n[{DATASET}] Method: {method_name} | Split: {split_name}", flush=True)
                rep_results, rep_embeddings = [], []
                for rep in range(N_REPS):
                    seed_full, seed_split = rep * 100 + 42, rep * 100 + 43
                    t0 = time.time()
                    try:
                        emb_all, emb_split = method_fn(
                            X, train_idx, ood_idx, seed_full, n_components=NC,
                            seed_split=seed_split, rep=rep, dataset=DATASET, **method_kw)
                        metrics = evaluate_consistency(emb_all, emb_split, train_idx, ood_idx)
                        metrics.update(time_s=time.time() - t0, success=True, actual_nc=emb_all.shape[1])
                        rep_results.append(metrics)
                        rep_embeddings.append({"emb_all": emb_all.astype(np.float32),
                                               "emb_split": emb_split.astype(np.float32)})
                        print(f"  Rep {rep}: spear={metrics['spearman_r']:.3f}  "
                              f"knn50={metrics['knn_overlap_k50']:.3f}  t={metrics['time_s']:.1f}s", flush=True)
                    except Exception as e:
                        print(f"  Rep {rep}: FAILED -- {e}", flush=True)
                        rep_results.append({"success": False, "error": str(e)})
                        rep_embeddings.append(None)
                results[method_name][split_name] = rep_results
                embeddings[method_name][split_name] = rep_embeddings
        stem = os.path.join(args.out_dir, f"benchmark_embeddings_{DATASET}_manifold{args.tag}_nc{NC}")
        save_embeddings(stem, results, embeddings, [m[0] for m in ds_methods], splits, L_day, L_type, NC, N_REPS)


if __name__ == "__main__":
    main()
