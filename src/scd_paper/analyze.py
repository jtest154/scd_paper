"""
scd_paper.analyze -- the paper's statistics from saved benchmark embeddings.

Reads an embeddings .mat file (written by the benchmark runners or
:mod:`scd_paper.merge`) and computes, for every method, split and replicate:

* re-embedding consistency at the OOD points: k = 50 nearest-neighbour
  overlap (the paper's Jaccard index) and Spearman and Pearson correlations
  of distances (``evaluate_consistency``);
* kNN classification of cell type and of day in each embedding
  (``evaluate_classification``).

Prints summary tables and writes ``{prefix}_results.json`` and
``{prefix}_results.mat`` (default prefix: the input's name without
"_embeddings") and, unless --no_plots, scatter plots in ``plots/``.

Usage:
    python -m scd_paper.analyze benchmark_embeddings_pancreas_nc3.mat
    python -m scd_paper.analyze benchmark_embeddings_pancreas_nc3.mat --output_prefix my_run
    python -m scd_paper.analyze benchmark_embeddings_pancreas_nc3.mat --no_plots --n_jobs 16
"""

import argparse
import numpy as np
import scipy.io as sio
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr, pearsonr
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
import warnings, time, json, os
warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────────
# Evaluation: re-embedding consistency
# ──────────────────────────────────────────────────

def evaluate_consistency(emb_all, emb_split, train_idx, ood_idx, k=50,
                         corr_max_pairs=1_000_000):
    """Agreement of two embeddings of the same points, at the OOD points.

    emb_all: embedding by the model trained on all points; emb_split: by the
    model trained on the training points only (train_idx is not used). For
    each OOD point, its distances to all points are computed in both
    embeddings (float64). Returns
      knn_overlap_k50: fraction of its k nearest neighbours that the two
        embeddings share (the point itself counts as one), averaged over the
        OOD points; with k = 50, the paper's Jaccard index;
      spearman_r, pearson_r: correlations of the two embeddings' distances,
        over at most corr_max_pairs randomly chosen (OOD point, point) pairs
        (RandomState(0));
      mean_ood_displacement: mean distance between the two embeddings of an
        OOD point (coordinates as given, not aligned).
    """
    mtx2_aligned = emb_split

    ood_sub = np.asarray(ood_idx)

    # distances in float64
    A_full = np.ascontiguousarray(emb_all, dtype=np.float64)
    A_split = np.ascontiguousarray(mtx2_aligned, dtype=np.float64)
    A_ood_full = A_full[ood_sub]
    A_ood_split = A_split[ood_sub]

    dist_all_full = cdist(A_ood_full, A_full)
    dist_split_full = cdist(A_ood_split, A_split)

    M, N = dist_all_full.shape
    k_eff = min(k, N)

    # the k nearest neighbours of each OOD point in each embedding
    knn_all = np.argpartition(dist_all_full, k_eff - 1, axis=1)[:, :k_eff]
    knn_split = np.argpartition(dist_split_full, k_eff - 1, axis=1)[:, :k_eff]

    # neighbours shared by the two embeddings
    hits = (knn_all[:, :, None] == knn_split[:, None, :]).any(axis=1)
    knn_overlap = hits.sum(axis=1).mean() / k_eff

    # distance correlations, over at most corr_max_pairs random pairs
    d1 = dist_all_full.ravel()
    d2 = dist_split_full.ravel()
    total_pairs = d1.size
    if total_pairs > corr_max_pairs:
        rng = np.random.RandomState(0)
        sel = rng.choice(total_pairs, corr_max_pairs, replace=False)
        d1s = d1[sel]; d2s = d2[sel]
    else:
        d1s = d1; d2s = d2
    sp_r, _ = spearmanr(d1s, d2s)
    pe_r, _ = pearsonr(d1s, d2s)

    displacement = np.linalg.norm(
        A_ood_full - A_ood_split, axis=1).mean()

    return {
        'spearman_r': float(sp_r),
        'pearson_r': float(pe_r),
        'knn_overlap_k50': float(knn_overlap),
        'mean_ood_displacement': float(displacement),
    }


# ──────────────────────────────────────────────────
# Evaluation: classification
# ──────────────────────────────────────────────────

def evaluate_classification(emb_all, emb_split, train_idx, ood_idx,
                            L_type, L_day, k_clf=15, n_cv_splits=5):
    """kNN classification (k_clf neighbours) of cell type (L_type) and of day
    (L_day) in each embedding: stratified n_cv_splits-fold cross-validation
    over all points (shuffled, seed 42). Returns, per label, the accuracy and
    macro F1 in emb_all (``*_full``) and emb_split (``*_split``) and their
    differences, split - full (``*_delta``)."""
    results = {}
    for label_name, labels in [('type', L_type), ('day', L_day)]:
        skf = StratifiedKFold(n_splits=n_cv_splits, shuffle=True, random_state=42)
        accs_full, f1s_full = [], []
        for cv_train, cv_test in skf.split(emb_all, labels):
            clf = KNeighborsClassifier(n_neighbors=k_clf)
            clf.fit(emb_all[cv_train], labels[cv_train])
            pred = clf.predict(emb_all[cv_test])
            accs_full.append(accuracy_score(labels[cv_test], pred))
            f1s_full.append(f1_score(labels[cv_test], pred, average='macro', zero_division=0))
        acc_full = np.mean(accs_full)
        f1_full = np.mean(f1s_full)

        accs_split, f1s_split = [], []
        for cv_train, cv_test in skf.split(emb_split, labels):
            clf = KNeighborsClassifier(n_neighbors=k_clf)
            clf.fit(emb_split[cv_train], labels[cv_train])
            pred = clf.predict(emb_split[cv_test])
            accs_split.append(accuracy_score(labels[cv_test], pred))
            f1s_split.append(f1_score(labels[cv_test], pred, average='macro', zero_division=0))
        acc_split = np.mean(accs_split)
        f1_split = np.mean(f1s_split)

        results[f'{label_name}_acc_full'] = float(acc_full)
        results[f'{label_name}_f1_full'] = float(f1_full)
        results[f'{label_name}_acc_split'] = float(acc_split)
        results[f'{label_name}_f1_split'] = float(f1_split)
        results[f'{label_name}_acc_delta'] = float(acc_split - acc_full)
        results[f'{label_name}_f1_delta'] = float(f1_split - f1_full)

    return results


# ──────────────────────────────────────────────────
# Load embeddings from .mat
# ──────────────────────────────────────────────────

def load_embeddings(mat_path):
    """Load a benchmark embeddings .mat file (format: scd_paper.fileio).

    Each method has its own L_day, L_type and, per split, train_idx and ood_idx,
    so one file can hold methods run on different data (scd_paper.merge).

    Returns:
        method_names: list of str
        split_names: list of str
        n_reps: int
        nc: int
        method_data: dict  {method: {'L_day': ..., 'L_type': ...,
                                      'splits': {split: (train_idx, ood_idx)}}}
        embeddings: dict  {method: {split: [rep0_dict, rep1_dict, ...]}}
            where each rep dict is {'emb_all': (N_M,nc), 'emb_split': (N_M,nc)} or None
    """
    print(f"Loading {mat_path} ...", flush=True)
    mat = sio.loadmat(mat_path)

    # Extract string arrays (scipy.io wraps strings in nested 1-element arrays)
    def extract_names(arr):
        out = []
        for s in arr.ravel():
            while hasattr(s, 'ravel') and s.ndim > 0:
                s = s.ravel()[0]
            out.append(str(s).strip())
        return out

    method_names = extract_names(mat['method_names'])
    split_names = extract_names(mat['split_names'])
    n_reps = int(mat['n_reps'].ravel()[0])
    nc = int(mat['n_components'].ravel()[0])

    method_data = {}
    embeddings = {}
    n_loaded = 0
    for mname in method_names:
        safe = mname.replace('-', '_').replace(' ', '_')

        # Per-method labels
        md = {
            'L_day': mat[f'L_day_{safe}'].ravel(),
            'L_type': mat[f'L_type_{safe}'].ravel(),
            'splits': {},
        }
        for sname in split_names:
            md['splits'][sname] = (
                mat[f'train_idx_{safe}_{sname}'].ravel(),
                mat[f'ood_idx_{safe}_{sname}'].ravel(),
            )
        method_data[mname] = md

        # Per-method embeddings for each split and rep
        embeddings[mname] = {}
        for sname in split_names:
            reps = []
            for r in range(n_reps):
                key_all = f'emb_all_{safe}_{sname}_rep{r}'
                key_split = f'emb_split_{safe}_{sname}_rep{r}'
                if key_all in mat and key_split in mat:
                    reps.append({
                        'emb_all': mat[key_all].astype(np.float64),
                        'emb_split': mat[key_split].astype(np.float64),
                    })
                    n_loaded += 1
                else:
                    reps.append(None)
            embeddings[mname][sname] = reps

    print(f"  {len(method_names)} methods, {len(split_names)} splits, {n_reps} reps",
          flush=True)
    print(f"  {n_loaded} embeddings loaded, nc={nc}", flush=True)

    return method_names, split_names, n_reps, nc, method_data, embeddings


# ──────────────────────────────────────────────────
# Compute all metrics from embeddings
# ──────────────────────────────────────────────────

def compute_all_metrics(embeddings, method_data, method_names, split_names,
                        n_reps, n_jobs=1):
    """Recompute consistency + classification metrics for all method/split/rep combos.

    Each method has its own L_day, L_type, train/ood indices in method_data.
    n_jobs: number of parallel worker processes (1 = serial).
    """
    # Build list of jobs. Each job is fully self-contained: it bundles the
    # method's own labels and indices so workers don't need shared state.
    jobs = []
    for mname in method_names:
        md = method_data[mname]
        L_day_m = md['L_day']
        L_type_m = md['L_type']
        for sname in split_names:
            train_idx, ood_idx = md['splits'][sname]
            for r in range(n_reps):
                emb_data = embeddings[mname][sname][r]
                if emb_data is not None:
                    jobs.append((
                        mname, sname, r,
                        emb_data['emb_all'], emb_data['emb_split'],
                        train_idx, ood_idx, L_day_m, L_type_m,
                    ))

    total = len(jobs)
    results = {m: {s: [None] * n_reps for s in split_names} for m in method_names}

    # Fill in failed entries for missing embeddings
    for mname in method_names:
        for sname in split_names:
            for r in range(n_reps):
                if embeddings[mname][sname][r] is None:
                    results[mname][sname][r] = {'success': False, 'error': 'no embedding'}

    if n_jobs == 1:
        done = 0
        for job in jobs:
            mname, sname, r, metrics = _run_one_worker(job)
            results[mname][sname][r] = metrics
            done += 1
            if metrics.get('success'):
                print(f"  [{done}/{total}] {mname} | {sname} | rep{r}: "
                      f"spear={metrics['spearman_r']:.3f}  "
                      f"knn50={metrics['knn_overlap_k50']:.3f}  "
                      f"type_acc_d={metrics['type_acc_delta']:+.3f}  "
                      f"({metrics['time_s']:.1f}s)", flush=True)
            else:
                print(f"  [{done}/{total}] {mname} | {sname} | rep{r}: "
                      f"FAILED -- {metrics.get('error')}", flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        print(f"  Using {n_jobs} parallel workers", flush=True)
        done = 0
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            futures = {ex.submit(_run_one_worker, job): job for job in jobs}
            for fut in as_completed(futures):
                mname, sname, r, metrics = fut.result()
                results[mname][sname][r] = metrics
                done += 1
                if metrics.get('success'):
                    print(f"  [{done}/{total}] {mname} | {sname} | rep{r}: "
                          f"spear={metrics['spearman_r']:.3f}  "
                          f"knn50={metrics['knn_overlap_k50']:.3f}  "
                          f"type_acc_d={metrics['type_acc_delta']:+.3f}  "
                          f"({metrics['time_s']:.1f}s)", flush=True)
                else:
                    print(f"  [{done}/{total}] {mname} | {sname} | rep{r}: "
                          f"FAILED -- {metrics.get('error')}", flush=True)

    return results


def _run_one_worker(job):
    """Top-level worker for ProcessPoolExecutor (must be picklable).

    Job tuple is fully self-contained: each method carries its own labels
    and indices, so no shared state is needed across methods.
    """
    mname, sname, r, emb_all, emb_split, train_idx, ood_idx, L_day, L_type = job
    t0 = time.time()
    try:
        metrics = evaluate_consistency(emb_all, emb_split, train_idx, ood_idx)
        clf_metrics = evaluate_classification(
            emb_all, emb_split, train_idx, ood_idx, L_type, L_day
        )
        metrics.update(clf_metrics)
        metrics['time_s'] = time.time() - t0
        metrics['success'] = True
        return mname, sname, r, metrics
    except Exception as e:
        return mname, sname, r, {'success': False, 'error': str(e)}


# ──────────────────────────────────────────────────
# Summary tables
# ──────────────────────────────────────────────────

def print_summary_tables(results, method_names, split_names, n_reps, nc):
    def ms(arr):
        if len(arr) == 1:
            return f"{arr[0]:>6.3f}       "
        return f"{arr.mean():>6.3f}+/-{arr.std():.3f}"

    # Table 1: Consistency
    print("\n\n" + "="*120, flush=True)
    print(f"TABLE 1: RE-EMBEDDING CONSISTENCY (nc={nc}, {n_reps} reps)", flush=True)
    print("="*120, flush=True)
    h = f"{'Method':<22} {'Split':<16} {'Spearman':>14} {'Pearson':>14} {'kNN-50':>14} {'Displace':>14}"
    print(h); print("-"*len(h))
    for mname in method_names:
        for sname in split_names:
            ok = [r for r in results[mname][sname] if r.get('success')]
            if not ok:
                print(f"{mname:<22} {sname:<16} {'FAILED':>14}"); continue
            print(f"{mname:<22} {sname:<16} "
                  f"{ms(np.array([r['spearman_r'] for r in ok]))} "
                  f"{ms(np.array([r['pearson_r'] for r in ok]))} "
                  f"{ms(np.array([r['knn_overlap_k50'] for r in ok]))} "
                  f"{ms(np.array([r['mean_ood_displacement'] for r in ok]))}")

    # Table 2: Classification -- Cell Type
    print("\n\n" + "="*140, flush=True)
    print(f"TABLE 2: CLASSIFICATION -- CELL TYPE (kNN k=15, nc={nc})", flush=True)
    print("="*140, flush=True)
    h2 = (f"{'Method':<22} {'Split':<16} "
          f"{'Full Acc':>14} {'Full F1':>14} "
          f"{'Split Acc':>14} {'Split F1':>14} "
          f"{'dAcc':>14} {'dF1':>14}")
    print(h2); print("-"*len(h2))
    for mname in method_names:
        for sname in split_names:
            ok = [r for r in results[mname][sname] if r.get('success')]
            if not ok:
                print(f"{mname:<22} {sname:<16} {'FAILED':>14}"); continue
            print(f"{mname:<22} {sname:<16} "
                  f"{ms(np.array([r['type_acc_full'] for r in ok]))} "
                  f"{ms(np.array([r['type_f1_full'] for r in ok]))} "
                  f"{ms(np.array([r['type_acc_split'] for r in ok]))} "
                  f"{ms(np.array([r['type_f1_split'] for r in ok]))} "
                  f"{ms(np.array([r['type_acc_delta'] for r in ok]))} "
                  f"{ms(np.array([r['type_f1_delta'] for r in ok]))}")

    # Table 3: Classification -- Day
    print("\n\n" + "="*140, flush=True)
    print(f"TABLE 3: CLASSIFICATION -- DAY (kNN k=15, nc={nc})", flush=True)
    print("="*140, flush=True)
    h3 = (f"{'Method':<22} {'Split':<16} "
          f"{'Full Acc':>14} {'Full F1':>14} "
          f"{'Split Acc':>14} {'Split F1':>14} "
          f"{'dAcc':>14} {'dF1':>14}")
    print(h3); print("-"*len(h3))
    for mname in method_names:
        for sname in split_names:
            ok = [r for r in results[mname][sname] if r.get('success')]
            if not ok:
                print(f"{mname:<22} {sname:<16} {'FAILED':>14}"); continue
            print(f"{mname:<22} {sname:<16} "
                  f"{ms(np.array([r['day_acc_full'] for r in ok]))} "
                  f"{ms(np.array([r['day_f1_full'] for r in ok]))} "
                  f"{ms(np.array([r['day_acc_split'] for r in ok]))} "
                  f"{ms(np.array([r['day_f1_split'] for r in ok]))} "
                  f"{ms(np.array([r['day_acc_delta'] for r in ok]))} "
                  f"{ms(np.array([r['day_f1_delta'] for r in ok]))}")


# ──────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────

# Method family colors for scatter plots
FAMILY_COLORS = {
    'PCA':       '#888888',
    'UMAP':      '#1f77b4',
    'Isomap':    '#ff7f0e',
    'PHATE':     '#2ca02c',
    'openTSNE':  '#d62728',
    'PaCMAP':    '#9467bd',
    'VAE':       '#7f7f7f',
    'MICAE':     '#ff9896',
    'MECAE':     '#aec7e8',
}

def _get_family(name):
    for prefix in ['MICAE', 'MECAE', 'VAE', 'UMAP', 'Isomap', 'PHATE',
                   'openTSNE', 'PaCMAP', 'PCA']:
        if name.startswith(prefix):
            return prefix
    return 'Other'


def _scatter_panel(ax, results, method_names, sname,
                   x_key, y_key, x_label, y_label, title):
    """Plot one scatter panel with error bars, colored by method family."""
    plotted_families = set()
    for mname in method_names:
        ok = [r for r in results[mname][sname] if r.get('success')]
        if not ok:
            continue
        x_vals = np.array([r[x_key] for r in ok])
        y_vals = np.array([r[y_key] for r in ok])

        family = _get_family(mname)
        color = FAMILY_COLORS.get(family, '#333333')
        label = family if family not in plotted_families else None
        plotted_families.add(family)

        n = len(x_vals)
        x_se = x_vals.std() / np.sqrt(n) if n > 1 else 0.0
        y_se = y_vals.std() / np.sqrt(n) if n > 1 else 0.0
        ax.errorbar(x_vals.mean(), y_vals.mean(),
                   xerr=x_se, yerr=y_se,
                   fmt='o', color=color, markersize=6,
                   capsize=3, capthick=1, elinewidth=1,
                   alpha=0.8, label=label)
        ax.annotate(mname, (x_vals.mean(), y_vals.mean()),
                   fontsize=5, alpha=0.65,
                   xytext=(4, 4), textcoords='offset points')

    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel(y_label, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)


def generate_plots(results, method_names, split_names, plot_dir='plots'):
    """Generate a 2x2 figure of metric scatter plots with error bars.

    Panels:
      (0,0) Spearman r  vs  kNN-50 overlap
      (0,1) Pearson r   vs  kNN-50 overlap
      (1,0) Spearman r  vs  Type classification accuracy (delta)
      (1,1) Spearman r  vs  Day classification accuracy (delta)
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.makedirs(plot_dir, exist_ok=True)

    for sname in split_names:
        fig, axes = plt.subplots(2, 2, figsize=(18, 14))
        fig.suptitle(f'Benchmark metrics -- {sname}', fontsize=15, fontweight='bold')

        _scatter_panel(axes[0, 0], results, method_names, sname,
                      'spearman_r', 'knn_overlap_k50',
                      'Spearman r', 'kNN-50 overlap',
                      'Spearman r vs kNN-50')

        _scatter_panel(axes[0, 1], results, method_names, sname,
                      'pearson_r', 'knn_overlap_k50',
                      'Pearson r', 'kNN-50 overlap',
                      'Pearson r vs kNN-50')

        _scatter_panel(axes[1, 0], results, method_names, sname,
                      'spearman_r', 'type_acc_delta',
                      'Spearman r', 'Type acc delta (split - full)',
                      'Spearman r vs Type classification')

        _scatter_panel(axes[1, 1], results, method_names, sname,
                      'spearman_r', 'day_acc_delta',
                      'Spearman r', 'Day acc delta (split - full)',
                      'Spearman r vs Day classification')

        # Shared legend from first panel
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=7,
                  fontsize=9, framealpha=0.9,
                  bbox_to_anchor=(0.5, -0.02))

        plt.tight_layout(rect=[0, 0.03, 1, 0.96])
        fig.savefig(os.path.join(plot_dir, f'metric_scatter_{sname}.png'),
                   dpi=150, bbox_inches='tight')
        plt.close(fig)

    print(f"Plots saved to {plot_dir}/", flush=True)


# ──────────────────────────────────────────────────
# Save results
# ──────────────────────────────────────────────────

def save_results(results, method_names, split_names, n_reps, nc, output_prefix):
    """Save computed metrics to JSON and .mat files."""

    # JSON: full results dict
    json_path = f'{output_prefix}_results.json'
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"JSON saved to {json_path}", flush=True)

    # .mat: metric arrays shaped (n_methods, n_splits, n_reps)
    metric_keys = [
        'spearman_r', 'pearson_r', 'knn_overlap_k50', 'mean_ood_displacement',
        'type_acc_full', 'type_f1_full', 'type_acc_split', 'type_f1_split',
        'type_acc_delta', 'type_f1_delta',
        'day_acc_full', 'day_f1_full', 'day_acc_split', 'day_f1_split',
        'day_acc_delta', 'day_f1_delta',
        'time_s',
    ]

    mat_out = {
        'method_names': np.array(method_names, dtype=object),
        'split_names': np.array(split_names, dtype=object),
        'n_components': nc,
        'n_reps': n_reps,
    }

    for mk in metric_keys:
        arr = np.full((len(method_names), len(split_names), n_reps), np.nan)
        for mi, mname in enumerate(method_names):
            for si, sname in enumerate(split_names):
                reps = results[mname][sname]
                for ri, r in enumerate(reps):
                    if r.get('success') and mk in r:
                        arr[mi, si, ri] = r[mk]
        mat_out[mk] = arr

    mat_path = f'{output_prefix}_results.mat'
    sio.savemat(mat_path, mat_out)
    print(f".mat saved to {mat_path}", flush=True)


# ──────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────

def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Analyze benchmark embeddings: compute metrics and generate plots.')
    parser.add_argument('mat_file', type=str,
                        help='Path to benchmark embeddings .mat file')
    parser.add_argument('--output_prefix', type=str, default=None,
                        help='Output prefix for results files (default: derived from input)')
    parser.add_argument('--no_plots', action='store_true',
                        help='Skip plot generation')
    parser.add_argument('--n_jobs', type=int, default=1,
                        help='Parallel worker processes for metric computation (default: 1).')
    args = parser.parse_args(argv)

    if args.output_prefix is None:
        # benchmark_embeddings_nc3.mat -> benchmark_nc3
        base = os.path.splitext(os.path.basename(args.mat_file))[0]
        args.output_prefix = base.replace('_embeddings', '')

    # Load
    (method_names, split_names, n_reps, nc,
     method_data, embeddings) = load_embeddings(args.mat_file)

    # Compute metrics
    print("\nComputing metrics ...", flush=True)
    t0 = time.time()
    results = compute_all_metrics(
        embeddings, method_data, method_names, split_names, n_reps,
        n_jobs=args.n_jobs)
    print(f"\nMetrics computed in {(time.time()-t0)/60:.1f} min", flush=True)

    # Print tables
    print_summary_tables(results, method_names, split_names, n_reps, nc)

    # Save
    save_results(results, method_names, split_names, n_reps, nc, args.output_prefix)

    # Plots
    if not args.no_plots:
        print("\nGenerating plots ...", flush=True)
        try:
            generate_plots(results, method_names, split_names)
        except Exception as e:
            print(f"Plotting failed (non-fatal): {e}", flush=True)

    print("\nDone!", flush=True)


if __name__ == '__main__':
    main()
