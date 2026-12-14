"""
scd_paper.prep.scvi_heme: the heme input of scVI.

    python -m scd_paper.prep.scvi_heme [WORK_DIR]

Downloads normalized count data from GEO (GSE140802, Weinreb 2020),
recovers raw UMI counts, selects HVGs, and saves for scVI.

The GEO data are total-count-normalized expression; raw counts are recovered
by dividing each cell by its minimum nonzero value and rounding.

Runs in WORK_DIR (default: the current directory): downloads go to
WORK_DIR/heme_raw, the outputs to WORK_DIR. Reads WORK_DIR/data_train_heme.mat
and prints its cell count and days for comparison.

Input:  Downloads from GEO (GSM4185642 - stateFate_inVitro)
Output:
  data_scvi_heme.npz         - sparse CSR raw counts (N x 3000)
  data_scvi_heme_meta.mat    - L_day, L_type, gene_names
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
import os, time, gzip, subprocess

BASE_URL = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4185nnn/GSM4185642/suppl"
FILES = {
    'counts': 'GSM4185642_stateFate_inVitro_normed_counts.mtx.gz',
    'genes':  'GSM4185642_stateFate_inVitro_gene_names.txt.gz',
    'meta':   'GSM4185642_stateFate_inVitro_metadata.txt.gz',
    'barcodes': 'GSM4185642_stateFate_inVitro_cell_barcodes.txt.gz',
}
N_HVGS = 3000
DATA_DIR = 'heme_raw'

t0 = time.time()

# -- Download -------------------------------------------------------------
os.makedirs(DATA_DIR, exist_ok=True)
for key, fname in FILES.items():
    fpath = os.path.join(DATA_DIR, fname)
    if os.path.exists(fpath):
        print(f"  {fname} already exists, skipping download")
        continue
    url = f"{BASE_URL}/{fname}"
    print(f"Downloading {fname} ...")
    subprocess.run(['curl', '-L', '-o', fpath, '--retry', '5', '-C', '-', url],
                   check=True)
    print(f"  Saved to {fpath}")

# -- Load normalized counts -----------------------------------------------
print("\nLoading normalized counts ...")
from scipy.io import mmread
counts_path = os.path.join(DATA_DIR, FILES['counts'])
# mmread can handle .gz directly
X_normed = mmread(counts_path).tocsr()  # cells x genes
print(f"  Normalized counts: {X_normed.shape}")

# Load gene names
with gzip.open(os.path.join(DATA_DIR, FILES['genes']), 'rt') as f:
    gene_names = [line.strip() for line in f]
print(f"  Genes: {len(gene_names)}")

# Load metadata
import pandas as pd
meta_path = os.path.join(DATA_DIR, FILES['meta'])
metadata = pd.read_csv(meta_path, sep='\t', compression='gzip')
print(f"  Metadata: {metadata.shape}")
print(f"  Columns: {list(metadata.columns)}")

# Load barcodes
with gzip.open(os.path.join(DATA_DIR, FILES['barcodes']), 'rt') as f:
    barcodes = [line.strip() for line in f]
print(f"  Barcodes: {len(barcodes)}")

assert X_normed.shape[0] == len(barcodes) == len(metadata), "Row count mismatch!"
assert X_normed.shape[1] == len(gene_names), "Gene count mismatch!"

# -- Recover raw counts ----------------------------------------------------
print("\nRecovering raw UMI counts ...")
# For each cell, divide by min nonzero value and round
X_raw = X_normed.copy().astype(np.float64)
for i in range(X_raw.shape[0]):
    row = X_raw[i]
    if sp.issparse(row):
        data = row.data
    else:
        data = row[row > 0]
    if len(data) == 0:
        continue
    min_val = data.min()
    if min_val > 0:
        # Divide entire row
        if sp.issparse(row):
            X_raw[i].data[:] = np.round(data / min_val)
        else:
            X_raw[i] = np.round(X_raw[i] / min_val)
    if i % 20000 == 0:
        print(f"  Processed {i:,}/{X_raw.shape[0]:,} cells ...")

# Round to nearest integer and convert
X_raw = X_raw.astype(np.float64)
X_raw.data[:] = np.round(X_raw.data)
X_raw = X_raw.astype(np.float32)
print(f"  Raw counts shape: {X_raw.shape}")

# Verify integer
sample = X_raw[:100, :].toarray() if sp.issparse(X_raw) else X_raw[:100, :]
max_frac = np.max(np.abs(sample - np.round(sample)))
print(f"  Max fractional deviation: {max_frac:.6f}")
assert max_frac < 0.01, f"Recovered counts not integer! max_frac={max_frac}"
print("  Verified: integer counts")

# -- Cells of days 2, 4 and 6 (the days of data_train_heme.mat) ------------
print("\nSelecting the cells of days 2, 4 and 6 ...")
# The day column is the metadata column whose values include 2, 4 and 6
print(f"  Metadata columns: {list(metadata.columns)}")
print(f"  First few rows:")
print(metadata.head())

# Find the time point column
time_col = None
for col in metadata.columns:
    vals = metadata[col].unique()
    if set([2, 4, 6]).issubset(set(vals)) or set(['2', '4', '6']).issubset(set(vals)):
        time_col = col
        print(f"  Time point column: '{col}' with values: {sorted(vals)}")
        break

if time_col is None:
    # none found: print the first values of every column
    for col in metadata.columns:
        print(f"    {col}: {metadata[col].unique()[:10]}")

# The benchmark's heme input, for comparison (printed only)
existing = sio.loadmat('data_train_heme.mat')
n_existing = existing['counts'].shape[0]
L_day_existing = existing['L_day'].ravel()
L_type_existing = existing['L_type'].ravel()
print(f"  Existing heme: {n_existing} cells, days={sorted(set(L_day_existing.tolist()))}")

# Keep the cells of days 2, 4 and 6
if time_col is not None:
    day_mask = metadata[time_col].isin([2, 4, 6]).values  # numpy bool array
    print(f"  Cells with day 2/4/6: {day_mask.sum()}")
else:
    # no day column: all cells
    day_mask = np.ones(len(metadata), dtype=bool)
    print(f"  WARNING: Could not find time point column, using all cells")

# -- Build AnnData for HVG selection ---------------------------------------
print("\nSelecting HVGs ...")
adata = ad.AnnData(X=X_raw[day_mask], var=pd.DataFrame(index=gene_names))
adata_hvg = adata.copy()
sc.pp.normalize_total(adata_hvg, target_sum=1e4)
sc.pp.log1p(adata_hvg)
sc.pp.highly_variable_genes(adata_hvg, n_top_genes=N_HVGS, flavor='seurat')
hvg_mask = adata_hvg.var['highly_variable'].values
hvg_names = adata_hvg.var_names[hvg_mask].tolist()
print(f"  Selected {len(hvg_names)} HVGs")
del adata_hvg

# Subset to HVGs
X_final = X_raw[day_mask][:, hvg_mask]
if not sp.issparse(X_final):
    X_final = sp.csr_matrix(X_final)
X_final = X_final.tocsr().astype(np.float32)
print(f"  Final shape: {X_final.shape}")

# -- Encode labels ---------------------------------------------------------
if time_col is not None:
    L_day = metadata.loc[day_mask, time_col].values.astype(np.uint8).reshape(-1, 1)
else:
    L_day = np.zeros((X_final.shape[0], 1), dtype=np.uint8)

# L_type: the first metadata column whose name contains 'type', 'cluster' or
# 'cell' and that has 5-30 distinct values
type_col = None
for col in metadata.columns:
    if 'type' in col.lower() or 'cluster' in col.lower() or 'cell' in col.lower():
        n_unique = metadata[col].nunique()
        if 5 <= n_unique <= 30:
            type_col = col
            break

if type_col is not None:
    types = sorted(metadata.loc[day_mask, type_col].unique())
    type_to_idx = {t: i for i, t in enumerate(types)}
    L_type = metadata.loc[day_mask, type_col].map(type_to_idx).values.astype(np.int8).reshape(-1, 1)
    type_names = types
    print(f"  Cell type column: '{type_col}', {len(types)} types")
else:
    L_type = np.zeros((X_final.shape[0], 1), dtype=np.int8)
    type_names = ['unknown']
    print(f"  WARNING: No cell type column found")

day_names = sorted(set(L_day.ravel().tolist()))
print(f"  L_day unique: {day_names}")
print(f"  L_type unique: {sorted(set(L_type.ravel().tolist()))}")

# -- Save -------------------------------------------------------------------
print(f"\nSaving ...")
sp.save_npz('data_scvi_heme.npz', X_final)
print(f"  data_scvi_heme.npz: {X_final.shape}, nnz={X_final.nnz}")

sio.savemat('data_scvi_heme_meta.mat', {
    'L_day': L_day,
    'L_type': L_type,
    'day_names': np.array([str(d) for d in day_names], dtype=object),
    'type_names': np.array([str(t) for t in type_names], dtype=object),
    'gene_names': np.array(hvg_names, dtype=object),
    'n_cells': X_final.shape[0],
    'n_genes': X_final.shape[1],
}, do_compression=True)
print(f"  data_scvi_heme_meta.mat saved")

# -- Verify -----------------------------------------------------------------
X_check = sp.load_npz('data_scvi_heme.npz')
print(f"\nVerification:")
print(f"  Shape: {X_check.shape}, nnz={X_check.nnz}")
print(f"  Total counts: {X_check.sum():.0f}")
vals = X_check[:100, :].toarray().flatten()
print(f"  Integer check: {np.allclose(vals, np.round(vals))}")

print(f"\nTotal time: {(time.time()-t0)/60:.1f} min")
print("Done.")
