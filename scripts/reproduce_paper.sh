#!/usr/bin/env bash
# Retrain every model in the paper's three OOD benchmarks (Figs. 3C, 4C, 5C)
# from scratch, compute the statistics, and compare with the published ones.
#
#   bash scripts/reproduce_paper.sh [OUT_DIR]
#
# Environment variables:
#   JAX_PY       python with scd_paper[autoencoders] + GPU jax  (default: .venv/bin/python)
#   BASE_PY      python with scd_paper[baselines,scvi,prep]      (default: .venv-baselines/bin/python)
#   GPUS         space-separated GPU ids, one dataset per GPU  (default: "0 1 2")
#   STAGES       subset of: prep ae manifold scvi merge analyze compare
#   FAST=1       SCD with closed-form derivatives (scdae.SCDAE(fast=True))
#
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${1:-results_repro}
PAPER=paper_results   # the published statistics (Figs. 3C, 4C, 5C)
FAST_FLAG=$([[ ${FAST:-0} == 1 ]] && echo --fast || true)
JAX_PY=${JAX_PY:-.venv/bin/python}
export SCD_COMPILE_CACHE=${SCD_COMPILE_CACHE:-$PWD/.jax_cache}   # compiled-program cache, kept in this folder
BASE_PY=${BASE_PY:-.venv-baselines/bin/python}
read -r -a GPU <<< "${GPUS:-0 1 2}"
STAGES=${STAGES:-"prep ae manifold scvi merge analyze compare"}
DATASETS=(heme pancreas tcga_gtex)
RAW=data_raw
mkdir -p "$OUT/logs"
has() { [[ " $STAGES " == *" $1 "* ]]; }

# 1. public data: rebuild the TCGA/GTEx (recount3) and pancreas (GEO) inputs and
#    check them against data/ (training reads data/; heme is shipped only), and
#    build the scVI raw-count inputs of all three datasets
if has prep; then
  mkdir -p $RAW && ln -sf ../data/data_train_heme.mat $RAW/data_train_heme.mat  # scvi_heme reads it
  $BASE_PY -m scd_paper.prep.tcga_gtex $RAW --check > "$OUT/logs/prep_tcga_gtex.log" 2>&1  # + its scVI input
  $BASE_PY -m scd_paper.prep.pancreas $RAW --check > "$OUT/logs/prep_pancreas.log" 2>&1    # + AnnData for scvi_pancreas
  for d in heme pancreas; do
    [[ -f $RAW/data_scvi_$d.npz ]] || $BASE_PY -m scd_paper.prep.scvi_$d $RAW > "$OUT/logs/prep_scvi_$d.log" 2>&1
  done
  for d in heme pancreas tcga_gtex; do cp $RAW/data_scvi_$d.npz $RAW/data_scvi_${d}_meta.mat data/; done
fi

# 2. autoencoder family (SCD, VAE, MICAE, MECAE), one dataset per GPU
if has ae; then
  pids=()
  for i in "${!DATASETS[@]}"; do
    d=${DATASETS[$i]}
    CUDA_VISIBLE_DEVICES=${GPU[$((i % ${#GPU[@]}))]} \
      $JAX_PY -u -m scd_paper.benchmark_ae --datasets "$d" --out_dir "$OUT" --no_progress $FAST_FLAG \
      > "$OUT/logs/ae_$d.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
fi

# 3. manifold baselines (CPU)
if has manifold; then
  pids=()
  for d in "${DATASETS[@]}"; do
    $BASE_PY -u -m scd_paper.benchmark_manifold --datasets "$d" --out_dir "$OUT" \
      > "$OUT/logs/manifold_$d.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
fi

# 4. scVI (needs data/data_scvi_{dataset}.npz)
if has scvi; then
  for d in "${DATASETS[@]}"; do
    if [[ -f data/data_scvi_$d.npz ]]; then
      CUDA_VISIBLE_DEVICES=${GPU[0]} $BASE_PY -u -m scd_paper.benchmark_scvi --datasets "$d" \
        --out_dir "$OUT" > "$OUT/logs/scvi_$d.log" 2>&1
    else
      echo "skip scVI for $d: data/data_scvi_$d.npz not found" | tee -a "$OUT/logs/scvi_$d.log"
    fi
  done
fi

# 5. merge per dataset (later files overwrite earlier on overlap)
if has merge; then
  for d in "${DATASETS[@]}"; do
    files=()
    for f in "$OUT/benchmark_embeddings_${d}_ae_nc3.json" \
             "$OUT/benchmark_embeddings_${d}_manifold_nc3.json" \
             "$OUT/benchmark_embeddings_${d}_scvi_nc3.json"; do
      [[ -f $f ]] && files+=("$f")
    done
    $JAX_PY -m scd_paper.merge "${files[@]}" -o "$OUT/benchmark_embeddings_${d}_nc3"
  done
fi

# 6. paper statistics (k=50 neighbour overlap, Spearman, kNN classification)
if has analyze; then
  for d in "${DATASETS[@]}"; do
    (cd "$OUT" && "$OLDPWD/$JAX_PY" -m scd_paper.analyze "benchmark_embeddings_${d}_nc3.mat" \
       --no_plots --n_jobs 16 > "logs/analyze_$d.log" 2>&1)
  done
fi

# 7. compare with the published statistics
if has compare; then
  for d in "${DATASETS[@]}"; do
    $JAX_PY -m scd_paper.compare "$PAPER/benchmark_${d}_nc3_results.json" \
      "$OUT/benchmark_${d}_nc3_results.json" | tee "$OUT/compare_$d.txt"
  done
fi
