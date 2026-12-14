# scd_paper: reproducing the SCD paper

Code and data to reproduce, from scratch, the out-of-distribution (OOD)
re-embedding benchmarks (Figs. 3C, 4C, 5C) of the paper below. That means
training SCD and every compared method on all three datasets.

> J. Z. Kim *et al.*, *Modeling Unseen Data with Structural Curvature
> Decomposition Generates Accurate Predictions of Gene Expression in Diverse
> Contexts* (2026).

SCD is trained by the `scdae` package (`scdae.SCDAE`, version 0.1.0). This
package adds the data, the compared methods, the benchmark runners and the
paper's statistics.

## Install

Two environments: the baselines (torch, numba, scvi-tools) conflict with GPU JAX.

```bash
python -m venv .venv && source .venv/bin/activate
pip install "jax[cuda12]==0.5.3" optax==0.2.4      # or plain "jax" for CPU
pip install -e ".[autoencoders]"                    # SCD (scdae 0.1.0), autoencoder baselines, analysis

python -m venv .venv-baselines && source .venv-baselines/bin/activate
pip install -e ".[baselines,scvi,prep,plots]"       # manifold methods, scVI, data prep
```

Check, in `.venv`: `python -m unittest discover -s tests -t .` (runs on CPU).

## Data

`data/` (or `$SCD_DATA_DIR`) holds the paper's processed inputs: 30 projected
expression components per cell/sample, with labels. All three can be rebuilt
from public data: pancreas and TCGA/GTEx in Python by `scd_paper.prep`, heme from
the raw reads by the scripts in `extra/heme_preprocessing/` (outside the
package: they need STAR and a 61 GB download).

| file | dataset (figure) | source | built by |
|---|---|---|---|
| `data_train_heme.mat` | hematopoiesis, Weinreb *et al.* 2020 (3) | raw reads, SRA (GEO GSE140802) | `extra/heme_preprocessing` |
| `data_pancreas.mat` | pancreatic endocrinogenesis, Bastidas-Ponce *et al.* 2019 (4) | GEO GSE132188 | `scd_paper.prep.pancreas` |
| `data_tcga_gtex.mat` | TCGA + GTEx bulk RNA-seq (5) | recount3 | `scd_paper.prep.tcga_gtex` |

```bash
python -m scd_paper.prep.tcga_gtex data_raw --check   # ~3 GB download; writes data_raw/data_tcga_gtex.mat
python -m scd_paper.prep.pancreas data_raw --check    # 334 MB download; writes data_raw/data_pancreas.mat
```

`--check` compares the rebuilt file with the one in `data/`.

* **TCGA/GTEx**: every TCGA and GTEx sample in recount3 except testis (30,019),
  in recount3's order; TPM; Seurat's `vst` selection of 5,000 variable genes
  (with R's loess code, through scikit-misc);
  log-normalised, each gene divided by its maximum; 30 principal components.
* **Pancreas**: the first 30 principal components in the study's AnnData file
  on GEO (`GSE132188_adata.h5ad.h5`).
* **Heme**: the 35 runs of raw reads aligned with STARsolo (GRCm38,
  Ensembl 93). Of the 130,887 cells in the study's cell metadata, the 122,767
  that STARsolo calls are kept, with 1,197 genes: 1,000 variable genes plus
  mouse transcription factors and the genes of the study's Table S3. The 30
  principal components come from their log-normalised spliced counts.
  `extra/heme_preprocessing/README.md` describes every step.

In all three, the components are scaled so that the points' mean squared norm
is 100.

Data sources:

> C. Weinreb, A. Rodriguez-Fraticelli, F. D. Camargo and A. M. Klein, Lineage
> tracing on transcriptional landscapes links state to fate during
> differentiation, *Science* **367**, eaaw3381 (2020).
> https://doi.org/10.1126/science.aaw3381
>
> A. Bastidas-Ponce, S. Tritschler, L. Dony, K. Scheibner, M. Tarquis-Medina,
> C. Salinno, S. Schirge, I. Burtscher, A. Böttcher, F. J. Theis, H. Lickert
> and M. Bakhti, Comprehensive single cell mRNA profiling reveals a detailed
> roadmap for pancreatic endocrinogenesis, *Development* **146**, dev173849
> (2019). https://doi.org/10.1242/dev.173849
>
> C. Wilks, S. C. Zheng, F. Y. Chen, R. Charles, B. Solomon, J. P. Ling,
> E. L. Imada, D. Zhang, L. Joseph, J. T. Leek, A. E. Jaffe, A. Nellore,
> L. Collado-Torres, K. D. Hansen and B. Langmead, recount3: summaries and
> queries for large-scale RNA-seq expression and splicing, *Genome Biology*
> **22**, 323 (2021). https://doi.org/10.1186/s13059-021-02533-6 (TCGA and
> GTEx data)

scVI needs raw expression instead: `scd_paper.prep` writes
`data_scvi_<dataset>.npz` + `_meta.mat` (heme and pancreas from GEO,
TCGA/GTEx from recount3 by `scd_paper.prep.tcga_gtex`; ~8 GB of downloads in
`data_raw/`). scVI's heme input is GEO's processed counts of all 130,887
cells, so its 10,000-cell subsample differs from the other methods'; for
pancreas and TCGA/GTEx the subsample is the same.

## Reproduce the paper

```bash
bash scripts/reproduce_paper.sh results          # FAST=1 for closed-form SCD derivatives
```

Stages (`STAGES=...` selects a subset): `prep` inputs from public data
(TCGA/GTEx and pancreas rebuilt and checked against `data/`; scVI inputs) → `ae`
autoencoders (GPU, one dataset per GPU, `GPUS="0 1 2"`) → `manifold` (CPU) →
`scvi` → `merge` → `analyze` (the paper's statistics) → `compare` (Welch
t-tests against the published statistics in `paper_results/`, and whether
SCD beats every other method on both metrics).

Methods (those of Figs. 3C, 4C, 5C; 53 per dataset; PCA is not run on
TCGA/GTEx):

| family | variants |
|---|---|
| SCD (`scdae.SCDAE`) | the paper's loss weights and off-manifold radius |
| VAE | ReLU and softplus, β ∈ {0.1, 0.5, 1, 2, 4, 8, 16} |
| MICAE, MECAE (curvature-regularised AE) | softplus, α ∈ {0.001, 0.01, 0.05, 0.1, 0.5, 1, 5} |
| scVI | 1 layer × 128, 2 layers × 128, 3 layers × 200 |
| PCA | — |
| UMAP | init spectral / random / PCA (15 neighbours); 5, 30, 50, 100 neighbours |
| Isomap | 5, 15, 30, 50 neighbours |
| PHATE | SGD and SMACOF (k = 5); SGD with k = 10, 15, 30 |
| t-SNE (openTSNE, 2D) | init PCA / random / spectral |
| PaCMAP | — |

`paper_results/` holds the published per-replicate statistics for these
methods.
Every model is retrained: 10 replicates per method, a fixed 10,000-point
subsample, each model trained twice (all points; training split only).

Metrics, comparing the two models' embeddings at the OOD points: **k-NN
overlap**, the fraction of each OOD point's k = 50 nearest neighbours that the
two embeddings share, averaged over the OOD points (the paper's "Jaccard
index"); and the **Spearman correlation** of the distances from the OOD
points to all points (1,000,000 randomly chosen pairs). Splits: heme trains on day 2; pancreas on
Ngn3-low/high EP cells; TCGA/GTEx on everything but BRCA.

Single steps: `scd-benchmark-ae`, `scd-benchmark-manifold`,
`scd-benchmark-scvi`, `scd-merge`, `scd-analyze`, `scd-compare`
(`--methods 'VAE_*'` and `--tag` split runs; see `--help`).

## SCD settings, closed-form derivatives, GPUs

`scd-benchmark-ae` trains SCD with `scdae.SCDAE` and these settings:
- the paper's loss weights (20, 200, 2, 5, 5, 0, 5, 5, 1, 1, 10; square roots,
  in `scdae.TERM_NAMES` order) and off-manifold radius 20;
- encoder and decoder widths 200-400-200;
- 10 replicates, up to 30,000 steps with patience 2,000, 10% of the training
  points held out, learning rate 1e-4;
- the inputs as given (`scale=False`: they are already scaled to a mean
  squared norm of 100).

The trained models are saved as
`<out_dir>/models/scd_<dataset>_{full,ood}.npz` (`scdae.SCDAE.load`).

`--fast` (`FAST=1` in the script) trains SCD with `scdae.SCDAE(fast=True)`.
The Jacobians and Hessians in the curvature terms are then computed in closed
form instead of by automatic differentiation; the loss is the same up to
floating-point rounding.

With two or more visible GPUs (`--concurrent auto`), each method's two models
(all points; training split) train at the same time on separate GPUs. SCD
uses one GPU per model. The baseline autoencoders spread their replicates
over their half of the GPUs.

`SCD_COMPILE_CACHE=<dir>` stores compiled programs in `<dir>` and reuses them
in later runs.

## SCD on your own data

Use `scdae` directly (`pip install scdae`; https://github.com/jtest154/scdae).
Its defaults are the settings above, except that it trains one replicate and
centres the data and scales them to a total variance of 100.

```python
import scdae
model = scdae.SCDAE(n_components=3).fit(X)   # X: (n_samples, n_features), e.g. top 30 PCs
Z = model.transform(X_new)                   # embed unseen samples
```

## Layout

```
src/scd_paper/models.py                    autoencoder baselines: VAE, MICAE, MECAE (JAX)
src/scd_paper/benchmark_*.py               benchmark runners (autoencoders incl. SCD via scdae, manifold methods, scVI)
src/scd_paper/parallel.py                  concurrent training on separate GPUs
src/scd_paper/{merge,analyze,compare}.py   merging, the paper's statistics, comparison
src/scd_paper/prep/                        inputs from public data (recount3, GEO)
extra/heme_preprocessing/                  heme input from the raw reads (STAR; not part of the package)
data/, paper_results/                      processed inputs; published statistics
scripts/reproduce_paper.sh                 full reproduction
```

Environment: Python 3.12, scdae 0.1.0, jax 0.5.3, optax 0.2.4, numpy 2.5,
scipy 1.18, scikit-learn 1.9; baselines environment: torch 2.10,
umap-learn 0.5.11, phate 2.0.0, openTSNE 1.0.4, pacmap 0.9.1,
scvi-tools 1.5.2, h5py 3.16, scikit-misc 0.5.3.

## License

BSD 3-Clause; see [LICENSE](LICENSE).
