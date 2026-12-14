#!/usr/bin/env python3
"""Step 2a: split one run into the paired FASTQs STARsolo expects.

The runs are inDrops reads whose cell barcode and UMI were already extracted
into the read name. ENA's read names are

    @SRR10510924.1 AAACCGCC-GAGGCTGA:AGGAGA:NB502063_104_HJGTYBGX5_1_11101_8207_7230/1
                   BC1      BC2      UMI    original read name

Writes
  R1: the cDNA read, named by the original read name
  R2: a synthetic 22 bp read, BC1 + BC2 (16 bp cell barcode) + UMI (6 bp), quality 'F'
  whitelist: every cell barcode seen (sorted), so STARsolo corrects nothing
  barcode read counts (tab-separated, most reads first), used to identify the library.

    python reformat_fastq.py RUN.fastq.gz R1.fastq R2.fastq whitelist.txt barcode_reads.tsv
"""
import subprocess
import sys
from collections import Counter


def reformat(inp, out_r1, out_r2, whitelist, counts_tsv):
    barcodes, n, skipped = Counter(), 0, 0
    src = subprocess.Popen(["gzip", "-dc", inp], stdout=subprocess.PIPE, bufsize=1 << 22)
    fin = src.stdout
    with open(out_r1, "w") as r1, open(out_r2, "w") as r2:
        while True:
            header = fin.readline().decode().strip()
            if not header:
                break
            seq = fin.readline().decode().strip()
            fin.readline()
            qual = fin.readline().decode().strip()
            name = header[1:].split(" ", 1)[-1]          # drop ENA's 'SRRxxx.n ' prefix
            parts = name.split(":")
            if len(parts) < 3:
                skipped += 1
                continue
            bc = parts[0].split("-")
            if len(bc) != 2:
                skipped += 1
                continue
            cb, umi, orig = bc[0] + bc[1], parts[1], ":".join(parts[2:])
            barcodes[cb] += 1
            r1.write(f"@{orig}\n{seq}\n+\n{qual}\n")
            r2.write(f"@{orig}\n{cb}{umi}\n+\n{'F' * (len(cb) + len(umi))}\n")
            n += 1
    if src.wait():
        raise RuntimeError(f"gzip failed on {inp}")
    with open(whitelist, "w") as f:
        for b in sorted(barcodes):
            f.write(b + "\n")
    with open(counts_tsv, "w") as f:
        for b, c in barcodes.most_common():
            f.write(f"{b}\t{c}\n")
    return n, skipped, len(barcodes)


if __name__ == "__main__":
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    n, skipped, nb = reformat(*sys.argv[1:6])
    print(f"reads {n:,}, skipped {skipped:,}, barcodes {nb:,}")
