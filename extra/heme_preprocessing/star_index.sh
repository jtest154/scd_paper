#!/usr/bin/env bash
# Step 0: STAR and its mouse genome index (GRCm38, Ensembl release 93).
#
#   bash star_index.sh WORK_DIR [THREADS]
#
# Downloads the STAR 2.7.11b static Linux binary (github.com/alexdobin/STAR, MIT licence;
# skipped if $STAR points to an existing binary), the Ensembl 93 primary assembly and
# annotation (~830 MB), and builds WORK_DIR/star_index (~26 GB on disk; ~32 GB RAM).
# --sjdbOverhang 60 (reads are up to 61 bp).
set -euo pipefail
W=$(mkdir -p "$1" && cd "$1" && pwd); T=${2:-32}
mkdir -p "$W/tools" "$W/ref"
if [[ -z "${STAR:-}" ]]; then
  STAR=$W/tools/STAR_2.7.11b/Linux_x86_64_static/STAR
  if [[ ! -x $STAR ]]; then
    curl -sSfL --retry 5 -o "$W/tools/STAR_2.7.11b.zip" \
      https://github.com/alexdobin/STAR/releases/download/2.7.11b/STAR_2.7.11b.zip
    python3 -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" \
      "$W/tools/STAR_2.7.11b.zip" "$W/tools"
    chmod +x "$STAR"
  fi
fi
echo "STAR $("$STAR" --version)"
E=https://ftp.ensembl.org/pub/release-93
for f in fasta/mus_musculus/dna/Mus_musculus.GRCm38.dna.primary_assembly.fa gtf/mus_musculus/Mus_musculus.GRCm38.93.gtf; do
  b=$(basename $f)
  if [[ ! -f $W/ref/$b ]]; then
    curl -sSfL --retry 5 -o "$W/ref/$b.gz" "$E/$f.gz"
    gzip -dk "$W/ref/$b.gz"
  fi
done
if [[ ! -f $W/star_index/SA ]]; then
  mkdir -p "$W/star_index"
  "$STAR" --runMode genomeGenerate --genomeDir "$W/star_index" \
    --genomeFastaFiles "$W/ref/Mus_musculus.GRCm38.dna.primary_assembly.fa" \
    --sjdbGTFfile "$W/ref/Mus_musculus.GRCm38.93.gtf" --sjdbOverhang 60 \
    --runThreadN "$T" --outFileNamePrefix "$W/star_index/" > "$W/star_index.log"
fi
echo "index: $W/star_index"
