#!/usr/bin/env python3
"""Step 3: build data_train_heme.mat from the STARsolo output of align.py.

Steps (no RNA velocity is computed):

  each library, in order of name:
    Gene counts ('Unique', Gene/filtered) of the cells STARsolo called, kept only
      if the cell is in the study's cell metadata for that library;
    genes with >= 3 counts in >= 3 of those cells;
    spliced counts (Velocyto/filtered) of the same cells and genes;
  all libraries: the genes kept in every library (sorted by name), libraries concatenated;
  genes: 1,000 highly variable genes of the Gene counts (scanpy, flavor 'seurat_v3')
    + mouse transcription factors (mouse_tfs.txt) + Weinreb et al.'s Table S3 genes
    (table_s3_genes.txt), those present, sorted: 1,197 genes;
  expression: spliced counts of these genes, scaled to 10,000 per cell, log1p (float32);
  PCA (as MATLAB's pca, 30 components): a = coefficients, b = scores,
    e = % variance explained (all components), data_mean;
    counts = b / sqrt(mv) * 10 with mv = mean squared norm of b (float32);
  labels: L_type, L_start = 1-based codes of cell type and starting population
    (names sorted; Lu_type, Lu_start), L_day = time point.

    python build_dataset.py WORK_DIR [--out data_train_heme.mat] [--check SHIPPED.mat]

`--check` compares the result with a shipped file (e.g. the package's
data/data_train_heme.mat). Needs scanpy (with scikit-misc) and anndata.
"""
import argparse
import os
import sys
import time

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io as sio
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
METADATA = "GSM4185642_stateFate_inVitro_metadata.txt.gz"
LABELS = {"Cell type annotation": "cell_type", "Starting population": "starting_population",
          "Time point": "time_point"}
N_HVG, TARGET_SUM, N_PCS = 1000, 1e4, 30


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_solo(d, mtx):
    """One STARsolo matrix as cells x genes (float32), named by barcode and gene symbol."""
    x = sc.read_mtx(os.path.join(d, mtx)).T
    x.obs_names = pd.read_csv(os.path.join(d, "barcodes.tsv"), header=None)[0].values
    x.var_names = pd.read_csv(os.path.join(d, "features.tsv"), header=None, sep="\t")[1].values
    x.var_names_make_unique()
    return x


def load_library(work, lib, meta):
    """One library: the cells in the cell metadata, the gene filter, the spliced counts."""
    solo = os.path.join(work, f"starsolo_{lib}", "Solo.out")
    g = read_solo(os.path.join(solo, "Gene", "filtered"), "matrix.mtx")
    lm = meta[meta["Library"] == lib].set_index("Cell barcode")
    dash = np.array([f"{b[:8]}-{b[8:16]}" for b in g.obs_names])
    keep = np.isin(dash, lm.index)
    g = g[keep].copy()
    g = g[:, np.asarray((g.X >= 3).sum(axis=0)).ravel() >= 3].copy()
    for col, name in LABELS.items():
        g.obs[name] = lm.loc[dash[keep], col].values
    s = read_solo(os.path.join(solo, "Velocyto", "filtered"), "spliced.mtx")
    g.layers["spliced"] = s[g.obs_names, g.var_names].X.copy()
    return g, len(lm)


def matlab_pca(X, k):
    """MATLAB's [coeff, score, ~, ~, explained] = pca(X, 'NumComponents', k), in float64."""
    mu = X.mean(axis=0, dtype=np.float64)
    Xc = X.astype(np.float64) - mu
    lam, V = np.linalg.eigh(Xc.T @ Xc / (X.shape[0] - 1))
    lam, V = lam[::-1], V[:, ::-1]
    V = V * np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(V.shape[1])])  # largest |coeff| > 0
    return V[:, :k], Xc @ V[:, :k], 100 * lam / lam.sum(), mu


def build(work):
    meta = pd.read_csv(os.path.join(work, METADATA), sep="\t")
    libs = sorted(d[len("starsolo_"):] for d in os.listdir(work) if d.startswith("starsolo_")
                  and os.path.exists(os.path.join(work, d, "Solo.out", "Gene", "filtered", "matrix.mtx")))
    missing = sorted(set(meta["Library"]) - set(libs))
    if missing:
        sys.exit(f"no STARsolo output for libraries {missing}")
    parts, n_listed = [], 0
    for lib in libs:
        g, n = load_library(work, lib, meta)
        parts.append(g)
        n_listed += n
        log(f"{lib}: {g.n_obs} of {n} metadata cells, {g.n_vars} genes")
    common = sorted(set.intersection(*(set(g.var_names) for g in parts)))
    adata = ad.AnnData(
        X=sp.vstack([sp.csr_matrix(g[:, common].X) for g in parts], format="csr"),
        obs=pd.concat([g.obs for g in parts], ignore_index=True),
        var=pd.DataFrame(index=common))
    adata.obs.index = adata.obs.index.astype(str)
    adata.layers["spliced"] = sp.vstack([sp.csr_matrix(g[:, common].layers["spliced"]) for g in parts],
                                        format="csr")
    log(f"{adata.n_obs} of {n_listed} metadata cells, {len(common)} genes kept in every library")

    sc.pp.highly_variable_genes(adata, n_top_genes=N_HVG, flavor="seurat_v3")
    hvg = set(adata.var_names[adata.var["highly_variable"]])
    with open(os.path.join(HERE, "mouse_tfs.txt")) as f:
        tfs = {line.strip() for line in f if line.strip()}
    with open(os.path.join(HERE, "table_s3_genes.txt")) as f:
        dge = {line.rstrip("\n") for line in f if line.rstrip("\n")}
    names = set(common)
    genes = sorted(hvg | (tfs & names) | (dge & names))
    log(f"{len(genes)} genes: {len(hvg)} HVGs, {len(tfs & names)} TFs, {len(dge & names)} Table S3 genes")

    col = {g: j for j, g in enumerate(common)}
    S = adata.layers["spliced"][:, [col[g] for g in genes]].tocsr()
    total = np.maximum(np.asarray(S.sum(axis=1), dtype=np.float32).ravel(), np.float32(1))
    size_factors = np.float32(TARGET_SUM) / total
    X = np.log1p((sp.diags(size_factors) @ S).toarray())                  # float32
    a, b, e, mu = matlab_pca(X, N_PCS)
    b = b.astype(np.float32)
    mv = np.float32(np.mean(np.sum(b.astype(np.float64) ** 2, axis=1)))
    counts = (b / np.sqrt(mv) * np.float32(10)).astype(np.float32)

    cell_type = pd.Categorical(adata.obs["cell_type"].astype(str))
    start = pd.Categorical(adata.obs["starting_population"].astype(str))
    return X, {
        "counts": counts, "mv": np.array([[mv]], np.float32), "b": b,
        "data_mean": mu.astype(np.float32)[None, :], "e": e.astype(np.float32)[:, None],
        "a": a.astype(np.float32),
        "L_type": (cell_type.codes + 1).astype(np.int8)[:, None],
        "Lu_type": np.array(list(cell_type.categories), dtype=object),
        "L_start": (start.codes + 1).astype(np.int8)[:, None],
        "Lu_start": np.array(list(start.categories), dtype=object),
        "L_day": adata.obs["time_point"].to_numpy().astype(np.uint8)[:, None],
        "gene_names": np.array(genes, dtype=object),
    }


def matlab_strings(mat):
    """MATLAB string arrays saved in a .mat (scipy reads them as opaque objects), as lists of str.

    Each is stored in __function_workspace__ as uint64 [1, 2, rows, cols, length of each
    string] followed by the characters (UTF-16)."""
    buf = mat["__function_workspace__"].tobytes()
    found, off = [], 0
    while off + 32 <= len(buf):
        h = np.frombuffer(buf[off:off + 32], "<u8")
        n = int(h[2]) * int(h[3])
        if h[0] == 1 and h[1] == 2 and 0 < n < 10 ** 6 and off + 32 + 8 * n <= len(buf):
            lens = np.frombuffer(buf[off + 32:off + 32 + 8 * n], "<u8").astype(np.int64)
            end = off + 32 + 8 * n + 2 * int(lens.sum())
            if lens.max() < 1000 and end <= len(buf):
                try:
                    chars = buf[off + 32 + 8 * n:end].decode("utf-16-le")
                except UnicodeDecodeError:
                    chars = ""
                if chars and chars.isprintable():
                    pos = np.concatenate([[0], np.cumsum(lens)])
                    found.append([chars[pos[i]:pos[i + 1]] for i in range(n)])
                    off = end
                    continue
        off += 1
    return found


def check(new, X, shipped_path):
    """Compare with the shipped file.

    The shipped PCA is in single precision, and the direction of a component
    whose eigenvalue nearly equals the next one's is ill-conditioned. So the
    data are compared independently of the PCA output (genes, cells, labels,
    gene means, variance explained, and whether the shipped coefficients are
    eigenvectors of the rebuilt data's covariance), and the differences of the
    PCA output are printed."""
    old = sio.loadmat(shipped_path)
    strings = matlab_strings(old)
    ok = True

    def same(name, x, y):
        nonlocal ok
        eq = list(x) == list(y)
        ok &= eq
        print(f"  {name:10s} {'identical' if eq else 'DIFFERENT'} ({len(x)} entries)")

    def close(name, d, tol, what=""):
        nonlocal ok
        ok &= d < tol
        print(f"  {name:10s} {d:.1e} {what}{'' if d < tol else '  TOO LARGE'}")

    print("cells, genes, labels:")
    shipped_genes = [s for s in strings if len(s) == len(new["gene_names"])]
    same("genes", new["gene_names"], shipped_genes[0] if shipped_genes else [])
    for k in ("L_day", "L_start", "L_type"):
        same(k, new[k].ravel(), old[k].ravel())
    for k in ("Lu_type", "Lu_start"):
        cand = [s for s in strings if len(s) == len(new[k])]
        same(k, new[k], cand[0] if cand else [])
    if not ok:
        print("NOT the same data")
        return False

    print("expression data:")
    m0, m1 = old["data_mean"].astype(np.float64), new["data_mean"].astype(np.float64)
    close("data_mean", np.abs(m1 - m0).max() / np.abs(m0).max(), 1e-5, "relative difference")
    close("e", np.abs(new["e"].astype(np.float64) - old["e"]).max(), 1e-4, "difference (% of variance)")
    Xc = X.astype(np.float64) - X.mean(axis=0, dtype=np.float64)
    a0 = old["a"].astype(np.float64)
    Ca = Xc.T @ (Xc @ a0) / (X.shape[0] - 1)
    ray = np.sum(a0 * Ca, axis=0)
    close("a0 eigen", (np.linalg.norm(Ca - a0 * ray, axis=0) / ray).max(), 1e-5,
          "relative residual of the shipped coefficients as eigenvectors of the rebuilt covariance")
    lam = new["e"].ravel().astype(np.float64)
    k = old["a"].shape[1]
    gap = np.minimum(np.r_[np.inf, lam[:k - 1] - lam[1:k]], lam[:k] - lam[1:k + 1]) / lam[:k]
    well = gap > 1e-3
    dp = np.abs((X.astype(np.float64) - m0) @ a0 - old["b"])[:, well].max(axis=1)
    print(f"  {'scores':10s} the shipped mean and coefficients applied to the rebuilt data give the shipped "
          f"scores: {100 * np.mean(dp < 1e-4):.2f}% of cells within 1e-4, max {dp.max():.1e}")

    print("PCA output (shipped: single precision):")
    da = np.abs(new["a"].astype(np.float64) - a0).max(axis=0)
    close("a", da[well].max(), 1e-4, f"max |difference|, components with distinct eigenvalues ({well.sum()})")
    for j in np.where(~well)[0]:
        print(f"  {'':10s} component {j + 1}: {da[j]:.1e} (eigenvalue within {100 * gap[j]:.2f}% of a "
              f"neighbour's: direction ill-conditioned)")
    for key in ("b", "counts"):
        d = np.abs(new[key].astype(np.float64) - old[key].astype(np.float64))
        dw = d[:, well].max(axis=1)
        print(f"  {key:10s} max |difference| {d.max():.1e} (max |value| {np.abs(old[key]).max():.0f}); "
              f"distinct-eigenvalue components: {100 * np.mean(dw < 1e-4):.2f}% of cells within 1e-4, "
              f"max {dw.max():.1e}")
    print("same data; PCA output equal to the precision of the shipped single-precision PCA"
          if ok else "NOT the same data")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work_dir")
    ap.add_argument("--out", default=None, help="default <work_dir>/data_train_heme.mat")
    ap.add_argument("--check", default=None, help="a data_train_heme.mat to compare with (e.g. the shipped one)")
    args = ap.parse_args()
    out = args.out or os.path.join(args.work_dir, "data_train_heme.mat")
    X, new = build(args.work_dir)
    sio.savemat(out, new, do_compression=True)
    log(f"wrote {out}")
    if args.check:
        sys.exit(0 if check(new, X, args.check) else 1)


if __name__ == "__main__":
    main()
