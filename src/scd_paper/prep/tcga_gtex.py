"""Build the TCGA/GTEx inputs (Fig. 5C) from public recount3 data.

Writes ``data_tcga_gtex.mat`` and, from the same data, the scVI input.
``--check`` compares the result with the shipped ``data/data_tcga_gtex.mat``.

* Samples: every recount3 TCGA and GTEx sample except GTEx TESTIS (63 projects,
  30,019 samples). Projects in recount3's listing order; within a project,
  samples ordered by ``rail_id`` as text (the order ``recount3::create_rse``
  returns). Label: the project (``L_type`` = ``L_day`` = 1-based index into the
  sorted project names ``Lu``).
* TPM per project: ``raw_counts / bp_length``, scaled to 1e6 per sample
  (annotation G026).
* Genes: Seurat ``FindVariableFeatures(selection.method = "vst", nfeatures =
  5000)`` on the TPM matrix: loess (span 0.3, degree 2) of log10 variance on
  log10 mean, then the variance of the standardised values clipped at
  sqrt(#samples). The loess is R's own (netlib) code, through scikit-misc.
* Values: Seurat ``LogNormalize`` of those genes (``log1p(TPM / sample total
  * 1e6)``), divided by each gene's maximum, centred, scaled so the mean squared
  sample norm is 100; 30 principal components (MATLAB ``pca`` sign
  convention), scaled the same way.
* scVI input: the TPM of the 5,000 genes.

    python -m scd_paper.prep.tcga_gtex WORK_DIR [--out_dir DIR] [--jobs N] [--check]

Downloads ~3 GB into WORK_DIR/recount3 and reads it three times (memory: up to
~5 GB per job, for the largest project). Writes ``data_tcga_gtex.mat``,
``data_scvi_tcga_gtex.npz`` (CSR, samples x genes) and
``data_scvi_tcga_gtex_meta.mat`` to ``--out_dir`` (default WORK_DIR).
"""
from __future__ import annotations

import argparse
import gzip
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import scipy.io as sio
import scipy.sparse as sp

from . import compare_with_shipped, default_shipped, fetch

BASE = "https://duffel.rail.bio/recount3/human"
GTF_URL = f"{BASE}/annotations/gene_sums/human.gene_sums.G026.gtf.gz"
SOURCES = ("gtex", "tcga")
EXCLUDE = ("TESTIS", "STUDY_NA")
N_GENES, N_PCS, SPAN = 5000, 30, 0.3


def metadata_url(source):
    return f"{BASE}/data_sources/{source}/metadata/{source}.recount_project.MD.gz"


def counts_url(source, project):
    return f"{BASE}/data_sources/{source}/gene_sums/{project[-2:]}/{project}/{source}.gene_sums.{project}.G026.gz"


def read_projects(rdir):
    """[(source, project, [sample ids])] in recount3's order (see module docstring)."""
    rows = {}
    for src in SOURCES:
        path = fetch(metadata_url(src), os.path.join(rdir, f"{src}.recount_project.MD.gz"))
        with gzip.open(path, "rt") as f:
            hdr = f.readline().rstrip("\n").split("\t")
            ir, ie, ip = hdr.index("rail_id"), hdr.index("external_id"), hdr.index("project")
            for line in f:
                c = line.rstrip("\n").split("\t")
                if c[ip] not in EXCLUDE:
                    rows.setdefault((src, c[ip]), []).append((c[ir], c[ie]))
    return [(src, proj, [e for _, e in sorted(r)]) for (src, proj), r in rows.items()]


def read_gtf(path):
    """gene_id -> (bp_length, gene_name); recount3 stores bp_length in the score column."""
    out = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            c = line.rstrip("\n").split("\t")
            gid = c[8].split('gene_id "', 1)[1].split('"', 1)[0]
            name = c[8].split('gene_name "', 1)[1].split('"', 1)[0] if 'gene_name "' in c[8] else gid
            out[gid] = (float(c[5]), name)
    return out


# ---- per-project work, run in worker processes ---------------------------
_BP = {}


def _init(bp):
    _BP.update(bp)


def _tpm(path, order):
    """Genes and TPM (genes x samples, columns in ``order``) of one project."""
    with gzip.open(path, "rt") as f:
        for line in f:
            if not line.startswith("##"):
                header = line.rstrip("\n").split("\t")[1:]
                break
        genes, rows = [], []
        for line in f:
            gid, rest = line.split("\t", 1)
            genes.append(gid)
            rows.append(np.array(rest.split("\t"), dtype=np.float64))
    if sorted(header) != sorted(order):
        raise RuntimeError(f"{path}: samples differ from the recount3 metadata")
    col = {s: i for i, s in enumerate(header)}
    counts = np.vstack(rows)[:, [col[s] for s in order]]
    rpk = counts / np.array([_BP[g] for g in genes])[:, None]
    return genes, rpk / (rpk.sum(0) / 1e6)


def _moments(job):
    genes, T = _tpm(*job)
    m = T.mean(1)
    return genes, (T.shape[1], m, ((T - m[:, None]) ** 2).sum(1))


def _clipped(job):
    path, order, mu, sd, vmax = job
    return clipped_sums(_tpm(path, order)[1], mu, sd, vmax)


def _rows(job):
    path, order, sel = job
    _, T = _tpm(path, order)
    return T[sel], T.sum(0)


# ---- Seurat vst, PCA and scaling -------------------------------------------
def pooled_moments(parts, n):
    """Per-gene mean and variance (ddof 1) from per-project ``(n_p, mean_p, M2_p)``."""
    mu = sum(k * m for k, m, _ in parts) / n
    var = sum(m2 + k * (m - mu) ** 2 for k, m, m2 in parts) / (n - 1)
    return mu, var


def clipped_sums(T, mu, sd, vmax, chunk=4096):
    """Per gene (rows of T): sum of squared standardised non-zero values, each
    clipped at ``vmax``, and the number of non-zero values (Seurat SparseRowVarStd)."""
    sq, nnz = np.zeros(len(T)), np.zeros(len(T))
    for i in range(0, len(T), chunk):
        t, m, s = T[i:i + chunk], mu[i:i + chunk, None], sd[i:i + chunk, None]
        nz = t != 0
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.minimum(vmax, (t - m) / s)
        sq[i:i + chunk] = np.where(nz, z * z, 0.0).sum(1)
        nnz[i:i + chunk] = nz.sum(1)
    return sq, nnz


def vst_select(mu, sd, sq, nnz, n, n_genes=N_GENES):
    """Seurat vst: indices of the top ``n_genes`` by standardised variance, in input order.

    ``sd``: expected sd per gene (``loess_sd``); ``sq``/``nnz``: per gene, the sum
    of squared standardised non-zero values clipped at sqrt(n), and their number.
    """
    vs = np.zeros_like(mu)
    nc = sd > 0
    vs[nc] = (sq[nc] + (n - nnz[nc]) * (mu[nc] / sd[nc]) ** 2) / (n - 1)
    return np.sort(np.argsort(-vs, kind="stable")[:n_genes]), vs


def loess_sd(mu, var, span=SPAN):
    """Expected sd per gene: 10**loess(log10 var ~ log10 mean), as Seurat's vst."""
    from skmisc.loess import loess
    nc = var > 0
    fit = loess(np.log10(mu[nc]), np.log10(var[nc]), span=span, degree=2)
    fit.fit()
    sd = np.zeros_like(mu)
    sd[nc] = np.sqrt(10 ** fit.outputs.fitted_values)
    return sd


def pca_matlab(Y, k):
    """MATLAB ``pca(Y, 'NumComponents', k)``: coeff, score, explained (%), mean."""
    mu = Y.mean(0, keepdims=True)
    Yc = Y - mu
    w, V = np.linalg.eigh(Yc.T @ Yc / (len(Y) - 1))
    w, V = w[::-1], V[:, ::-1][:, :k]
    V = V * np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(k)])   # largest |coeff| positive
    return V, Yc @ V, 100 * w / w.sum(), mu


def scale100(X):
    """Scale so the mean squared row norm is 100: ``X / sqrt(mv) * 10``, mv = mean squared row norm."""
    mv = np.mean(np.sum(X ** 2, axis=1))
    return X / np.sqrt(mv) * 10, mv


def build(work_dir, jobs=8, log=print):
    t0 = time.time()
    rdir = os.path.join(work_dir, "recount3")
    os.makedirs(rdir, exist_ok=True)
    projects = read_projects(rdir)
    gtf = read_gtf(fetch(GTF_URL, os.path.join(rdir, "human.gene_sums.G026.gtf.gz")))
    with ThreadPoolExecutor(min(jobs, 8)) as ex:
        paths = list(ex.map(lambda p: fetch(counts_url(p[0], p[1]),
                                            os.path.join(rdir, f"{p[0]}.gene_sums.{p[1]}.G026.gz")), projects))
    orders = [p[2] for p in projects]
    uuid = [s for o in orders for s in o]
    n = len(uuid)
    log(f"{len(projects)} projects, {n} samples ({time.time() - t0:.0f}s)")

    with Pool(jobs, initializer=_init, initargs=({g: v[0] for g, v in gtf.items()},)) as pool:
        r = pool.map(_moments, list(zip(paths, orders)))
        genes = r[0][0]
        if any(x[0] != genes for x in r):
            raise RuntimeError("projects list different genes")
        mu, var = pooled_moments([x[1] for x in r], n)
        sd = loess_sd(mu, var)
        log(f"{len(genes)} genes: means/variances, loess fit ({time.time() - t0:.0f}s)")
        r = pool.map(_clipped, [(p, o, mu, sd, np.sqrt(n)) for p, o in zip(paths, orders)])
        sel, _ = vst_select(mu, sd, sum(x[0] for x in r), sum(x[1] for x in r), n)
        log(f"vst: {len(sel)} variable genes ({time.time() - t0:.0f}s)")
        r = pool.map(_rows, [(p, o, sel) for p, o in zip(paths, orders)])
    tpm = np.concatenate([x[0] for x in r], axis=1).T                     # samples x genes
    total = np.concatenate([x[1] for x in r])
    gene_ids = [genes[i] for i in sel]

    # LogNormalize (scale 1e6), then divide by each gene's maximum
    Y = np.log1p(tpm / total[:, None] * 1e6)
    Y = Y / Y.max(0)
    keep = ~np.isnan(Y.sum(0))                                           # drop genes with NaN (0/0: 0 everywhere)
    Y, tpm, gene_ids = Y[:, keep], tpm[:, keep], [g for g, k in zip(gene_ids, keep) if k]
    Y, _ = scale100(Y - Y.mean(0))
    A, score, explained, mean = pca_matlab(Y, N_PCS)                     # 30 principal components
    counts, mv = scale100(score)
    Lu = sorted({p[1] for p in projects})
    L = np.concatenate([np.full(len(o), Lu.index(p[1]) + 1) for p, o in zip(projects, orders)]).astype(np.uint8)
    cell = lambda v: np.array(v, dtype=object).reshape(-1, 1)
    d = {"a": A, "e": explained[:, None], "mv": np.array([[mv]]), "counts": counts, "counts_mean": mean,
         "gene_names": cell(gene_ids), "gene_syms": cell([gtf[g][1] for g in gene_ids]), "Lu": cell(Lu),
         "uuid": cell(uuid), "L_type": L[:, None], "L_day": L[:, None]}
    scvi_meta = {"L_day": L[:, None], "L_type": L[:, None], "uuid": cell(uuid), "gene_names": cell(gene_ids)}
    log(f"done ({time.time() - t0:.0f}s)")
    return d, sp.csr_matrix(tpm.astype(np.float32)), scvi_meta


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("work_dir")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="worker processes")
    p.add_argument("--check", action="store_true", help="compare with the shipped data/data_tcga_gtex.mat")
    a = p.parse_args(argv)
    d, X, meta = build(a.work_dir, a.jobs, log=lambda s: print(s, flush=True))
    out = a.out_dir or a.work_dir
    os.makedirs(out, exist_ok=True)
    sio.savemat(os.path.join(out, "data_tcga_gtex.mat"), d, do_compression=True)
    sp.save_npz(os.path.join(out, "data_scvi_tcga_gtex.npz"), X)
    sio.savemat(os.path.join(out, "data_scvi_tcga_gtex_meta.mat"), meta)
    print(f"wrote data_tcga_gtex.mat ({d['counts'].shape[0]} samples x {d['counts'].shape[1]} components) "
          f"and data_scvi_tcga_gtex.npz ({X.shape[0]} x {X.shape[1]} TPM) to {out}", flush=True)
    if a.check:
        ok = compare_with_shipped(d, default_shipped("tcga_gtex"), numeric=("counts", "a", "e", "mv"),
                                  labels=("L_type", "L_day"), strings=("gene_names", "gene_syms", "Lu", "uuid"))
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
