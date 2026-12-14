#!/usr/bin/env bash
# Rebuild data_train_heme.mat from the raw reads and compare it with the shipped file.
#
#   bash run_all.sh WORK_DIR
#
# WORK_DIR needs ~150 GB free (61 GB of reads, 30 GB reference and index, 23 GB of
# STARsolo output, temporary FASTQs).
# Optional: PY = the Python with scanpy, anndata and scikit-misc (default python3);
# STAR = an existing STAR 2.7.x; FASTERQ_DUMP = SRA Toolkit's fasterq-dump, used for any
# run ENA does not serve (see README).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
W=$(mkdir -p "$1" && cd "$1" && pwd)
PY=${PY:-python3}
bash "$HERE/star_index.sh" "$W"
STAR=${STAR:-$W/tools/STAR_2.7.11b/Linux_x86_64_static/STAR}
"$PY" "$HERE/download_reads.py" "$W" ${FASTERQ_DUMP:+--fasterq-dump "$FASTERQ_DUMP"} \
  > "$W/download.log" 2>&1 &                                                 # reads arrive...
DL=$!
"$PY" "$HERE/align.py" "$W" --star "$STAR" --index "$W/star_index" --wait   # ...and are aligned as they do
wait $DL
"$PY" "$HERE/build_dataset.py" "$W" --check "$HERE/../../data/data_train_heme.mat"
