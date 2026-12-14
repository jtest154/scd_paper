"""
scd_paper.prep.scvi_pancreas: the pancreas input of scVI.

    python -m scd_paper.prep.scvi_pancreas [WORK_DIR]

Downloads raw count data from GEO (GSE132188_RAW.tar), extracts
CellRanger output matrices, combines samples, keeps the cells of the
published AnnData file (GSE132188_adata.h5ad.h5, Bastidas-Ponce et al. 2019),
subsets to the genes it marks as highly variable, and saves for scVI.

Runs in WORK_DIR (default: the current directory): downloads go to
WORK_DIR/pancreas_raw, the outputs to WORK_DIR. The AnnData file must be in
WORK_DIR (``scd_paper.prep.pancreas`` downloads it there).

Input:  GEO GSE132188_RAW.tar (410 MB) + GSE132188_adata.h5ad.h5
Output:
  data_scvi_pancreas.npz       - sparse CSR raw counts (36351 x 3999)
  data_scvi_pancreas_meta.mat  - L_day, L_type, gene_names
"""

# run in WORK_DIR (first argument), where the downloads and outputs go
import os as _os
import sys as _sys
if len(_sys.argv) > 1:
    _os.makedirs(_sys.argv[1], exist_ok=True)
    _os.chdir(_sys.argv[1])


import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import scanpy as sc
import anndata as ad
import os, time, subprocess, tarfile, gzip
import pandas as pd

GEO_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE132nnn/GSE132188/suppl/GSE132188_RAW.tar"
TAR_FILE = "pancreas_raw/GSE132188_RAW.tar"
EXTRACT_DIR = "pancreas_raw"
H5AD_FILE = "GSE132188_adata.h5ad.h5"

t0 = time.time()

# -- Download RAW.tar if needed -------------------------------------------
os.makedirs(EXTRACT_DIR, exist_ok=True)
if not os.path.exists(TAR_FILE):
    print(f"Downloading GSE132188_RAW.tar (~410 MB) ...")
    subprocess.run(['curl', '-L', '-o', TAR_FILE, '--retry', '5', '-C', '-', GEO_URL],
                   check=True)
else:
    print(f"  {TAR_FILE} already exists, skipping download")

# -- Extract tar contents --------------------------------------------------
print(f"\nExtracting {TAR_FILE} ...")
with tarfile.open(TAR_FILE, 'r') as tf:
    members = tf.getnames()
    print(f"  {len(members)} files in archive")
    for m in members[:10]:
        print(f"    {m}")
    if len(members) > 10:
        print(f"    ... ({len(members) - 10} more)")
    tf.extractall(EXTRACT_DIR)
print(f"  Extracted to {EXTRACT_DIR}/")

# -- Discover sample files -------------------------------------------------
# The archive may hold per-sample .tar.gz files or the matrix, barcode and
# gene/feature files themselves; both are handled
print("\nDiscovering sample files ...")
all_files = []
for root, dirs, files in os.walk(EXTRACT_DIR):
    for f in files:
        all_files.append(os.path.join(root, f))

# List the first 30 files
for f in sorted(all_files)[:30]:
    size = os.path.getsize(f)
    print(f"  {f} ({size/1e6:.1f} MB)")

# Check if there are .tar.gz files to extract further
tar_gz_files = [f for f in all_files if f.endswith('.tar.gz')]
if tar_gz_files:
    print(f"\nExtracting {len(tar_gz_files)} inner tar.gz files ...")
    for tgz in tar_gz_files:
        sample_name = os.path.basename(tgz).replace('.tar.gz', '')
        sample_dir = os.path.join(EXTRACT_DIR, sample_name)
        # Skip if already extracted
        if os.path.isdir(sample_dir) and any(
            f.endswith('.mtx') for _, _, files in os.walk(sample_dir) for f in files):
            print(f"  {sample_name} already extracted, skipping")
            continue
        os.makedirs(sample_dir, exist_ok=True)
        with tarfile.open(tgz, 'r:gz') as tf:
            tf.extractall(sample_dir)
        print(f"  Extracted {tgz} -> {sample_dir}/")
    # Re-scan
    all_files = []
    for root, dirs, files in os.walk(EXTRACT_DIR):
        for f in files:
            all_files.append(os.path.join(root, f))

# Look for matrix.mtx files
mtx_files = [f for f in all_files if 'matrix' in f.lower() and f.endswith(('.mtx', '.mtx.gz'))]
barcode_files = [f for f in all_files if 'barcode' in f.lower()]
gene_files = [f for f in all_files if 'gene' in f.lower() or 'feature' in f.lower()]

print(f"\n  MTX files: {mtx_files}")
print(f"  Barcode files: {barcode_files}")
print(f"  Gene files: {gene_files}")

# -- Load and combine samples ---------------------------------------------
print("\nLoading count matrices ...")

if mtx_files:
    # Standard CellRanger output
    adatas = []
    for mtx in sorted(mtx_files):
        base_dir = os.path.dirname(mtx)
        # Find matching barcode and gene files
        bc_file = [f for f in barcode_files if os.path.dirname(f) == base_dir]
        gn_file = [f for f in gene_files if os.path.dirname(f) == base_dir]

        if bc_file and gn_file:
            print(f"  Loading from {base_dir} ...")
            try:
                a = sc.read_10x_mtx(base_dir, var_names='gene_symbols', make_unique=True)
                print(f"    {a.shape}")
                adatas.append(a)
            except Exception as e:
                print(f"    Failed: {e}")
                # the sample is skipped; print the shape of its matrix
                from scipy.io import mmread
                X = mmread(mtx).T.tocsr()
                print(f"    Manual load: {X.shape}")

    if adatas:
        # Add sample index suffix to barcodes to match h5ad convention
        # h5ad uses: BARCODE-1-{sample_idx} where sample_idx is 0-indexed
        for si, a in enumerate(adatas):
            a.obs_names = [f"{bc}-{si}" for bc in a.obs_names]
        adata_raw = ad.concat(adatas, join='outer')
        adata_raw.var_names_make_unique()
        print(f"  Combined: {adata_raw.shape}")
    else:
        print("  No AnnData objects loaded, trying manual approach ...")
        adata_raw = None
else:
    print("  No MTX files found. Checking for other formats ...")
    # list filtered .h5 files (not read)
    h5_files = [f for f in all_files if f.endswith('.h5') and 'filtered' in f.lower()]
    print(f"  H5 files: {h5_files}")
    adata_raw = None

if adata_raw is None:
    print("\n  ERROR: Could not load raw counts. Listing all extracted files:")
    for f in sorted(all_files):
        size = os.path.getsize(f)
        print(f"    {f} ({size/1e6:.2f} MB)")
    raise RuntimeError("Failed to load raw count matrices from GEO archive")

# -- Match to h5ad cells ---------------------------------------------------
print(f"\nLoading reference h5ad: {H5AD_FILE} ...")
adata_ref = ad.read_h5ad(H5AD_FILE)
print(f"  Reference: {adata_ref.shape}")
print(f"  Reference barcodes: {adata_ref.obs_names[:3].tolist()}")
print(f"  Raw barcodes: {adata_raw.obs_names[:3].tolist()}")

# Keep the cells present in both; fail if fewer than 80% of the reference's are found
common = sorted(set(adata_raw.obs_names) & set(adata_ref.obs_names))
print(f"  Common barcodes: {len(common)} / {adata_ref.shape[0]}")

if len(common) >= adata_ref.shape[0] * 0.8:
    adata_raw = adata_raw[common].copy()
    adata_ref = adata_ref[common].copy()
    print(f"  Matched {len(common)} cells")
else:
    raise RuntimeError(f"Barcode matching failed: only {len(common)} / {adata_ref.shape[0]} matched. "
                       f"Raw barcodes: {adata_raw.obs_names[:3].tolist()}, "
                       f"Ref barcodes: {adata_ref.obs_names[:3].tolist()}")

print(f"  Filtered raw: {adata_raw.shape}")

# -- Genes: the AnnData file's highly variable genes ------------------------
print("\nUsing the AnnData file's HVG annotations ...")
hvg_genes = adata_ref.var_names[adata_ref.var['highly_variable_genes']].tolist()
print(f"  Annotated HVGs: {len(hvg_genes)}")

# Find intersection with raw data genes
common_genes = [g for g in hvg_genes if g in adata_raw.var_names]
print(f"  HVGs found in raw data: {len(common_genes)}")

# If fewer than half are found, select up to 3,999 HVGs from the raw counts instead
if len(common_genes) < len(hvg_genes) * 0.5:
    print(f"  Too few matches, selecting HVGs from the raw counts ...")
    adata_tmp = adata_raw.copy()
    sc.pp.normalize_total(adata_tmp, target_sum=1e4)
    sc.pp.log1p(adata_tmp)
    sc.pp.highly_variable_genes(adata_tmp, n_top_genes=min(3999, adata_raw.shape[1]),
                                 flavor='seurat')
    common_genes = adata_tmp.var_names[adata_tmp.var['highly_variable']].tolist()
    print(f"  Computed {len(common_genes)} HVGs")
    del adata_tmp

adata_raw = adata_raw[:, common_genes].copy()
print(f"  Final shape: {adata_raw.shape}")

# -- Encode labels (from matched reference) --------------------------------
print("\nEncoding labels ...")
# day column may be categorical with values like 'E12.5' or numeric 0-3
day_vals = adata_ref.obs['day']
if hasattr(day_vals, 'cat'):
    day_vals = day_vals.astype(str)
day_unique = sorted(day_vals.unique())
day_to_idx = {d: i for i, d in enumerate(day_unique)}
L_day = day_vals.map(day_to_idx).values.astype(np.uint8).reshape(-1, 1)
day_names_list = [str(d) for d in day_unique]
print(f"  Days: {day_names_list}")

types = sorted(adata_ref.obs['clusters_fig3_final'].unique())
type_to_idx = {t: i for i, t in enumerate(types)}
L_type = adata_ref.obs['clusters_fig3_final'].map(type_to_idx).values.astype(np.int8).reshape(-1, 1)
type_names = types

print(f"  L_day unique: {sorted(set(L_day.ravel().tolist()))}")
print(f"  L_type: {len(type_names)} types")

# -- Save -------------------------------------------------------------------
X_final = adata_raw.X
if not sp.issparse(X_final):
    X_final = sp.csr_matrix(X_final)
X_final = X_final.tocsr().astype(np.float32)

print(f"\nSaving ...")
sp.save_npz('data_scvi_pancreas.npz', X_final)
print(f"  data_scvi_pancreas.npz: {X_final.shape}, nnz={X_final.nnz}")

sio.savemat('data_scvi_pancreas_meta.mat', {
    'L_day': L_day,
    'L_type': L_type,
    'day_names': np.array(day_names_list, dtype=object),
    'type_names': np.array([str(t) for t in type_names], dtype=object),
    'gene_names': np.array(common_genes, dtype=object),
    'n_cells': X_final.shape[0],
    'n_genes': X_final.shape[1],
}, do_compression=True)
print(f"  data_scvi_pancreas_meta.mat saved")

# -- Verify -----------------------------------------------------------------
X_check = sp.load_npz('data_scvi_pancreas.npz')
print(f"\nVerification:")
print(f"  Shape: {X_check.shape}, nnz={X_check.nnz}")
sample = X_check[:100, :].toarray()
print(f"  Integer check: {np.allclose(sample, np.round(sample))}")
print(f"  Value range: [{sample.min()}, {sample.max()}]")

print(f"\nTotal time: {(time.time()-t0)/60:.1f} min")
print("Done.")
