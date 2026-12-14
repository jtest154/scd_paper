"""Re-embedding consistency printed during the autoencoder benchmark
(:mod:`scd_paper.benchmark_ae`) and stored in its JSON output. The paper's
statistics are computed afterwards from the saved embeddings by
:mod:`scd_paper.analyze`."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr


def evaluate_consistency(emb_all, emb_split, train_idx, ood_idx, k=50,
                         corr_max_pairs=100_000):
    """Agreement of two embeddings of the same points, at the OOD points.

    emb_all: embedding by the model trained on all points; emb_split: by the
    model trained on the training points only (train_idx is not used). For
    each OOD point, its distances to all points are computed in both
    embeddings (float32). Returns
      knn_overlap_k50: fraction of its k nearest neighbours that the two
        embeddings share (the point itself counts as one), averaged over the
        OOD points;
      spearman_r, pearson_r: correlations of the two embeddings' distances,
        over at most corr_max_pairs randomly chosen (OOD point, point) pairs
        (RandomState(0));
      mean_ood_displacement: mean distance between the two embeddings of an
        OOD point (coordinates as given, not aligned).
    """
    mtx2_aligned = emb_split

    ood_sub = np.asarray(ood_idx)

    # distances in float32
    A_full = np.ascontiguousarray(emb_all, dtype=np.float32)
    A_split = np.ascontiguousarray(mtx2_aligned, dtype=np.float32)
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
