#!/usr/bin/env python3
"""Step 2: STARsolo on every run.

For each downloaded run in <work_dir>/reads:
  1. reformat_fastq.py: R1 (cDNA), R2 (barcode + UMI), whitelist of all barcodes;
  2. its library, from runs.tsv (the names of the files submitted to SRA, as
     NCBI lists them), checked: the library's cells in the study's cell
     metadata must be among the run's 20,000 most-read barcodes. SRR10510913
     (LSK_d2_3) also holds the reads of LSK_d4_1_1's cells; build_dataset.py
     (step 3) keeps only each library's own cells;
  3. STARsolo (GRCm38, Ensembl 93; Gene and Velocyto counts; EmptyDrops_CR cell
     calling; multimappers by EM), in <work_dir>/starsolo_<library>/;
  4. delete the BAM and the reformatted FASTQs.

    python align.py WORK_DIR --star STAR --index STAR_INDEX [--jobs 2] [--threads 32] [--wait]

`--wait` keeps going until every run listed in runs.tsv is done or
download_reads.py has finished, so it can run alongside the download. Safe to
re-run: finished runs are skipped.
"""
import argparse
import concurrent.futures as cf
import csv
import os
import re
import shutil
import subprocess
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
METADATA_URL = ("https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4185nnn/GSM4185642/suppl/"
                "GSM4185642_stateFate_inVitro_metadata.txt.gz")
STAR_ARGS = [
    "--soloType", "CB_UMI_Simple",
    "--soloCBstart", "1", "--soloCBlen", "16", "--soloUMIstart", "17", "--soloUMIlen", "6",
    "--soloFeatures", "Gene", "Velocyto",
    "--soloCellFilter", "EmptyDrops_CR",
    "--soloMultiMappers", "EM",
    "--outSAMtype", "BAM", "SortedByCoordinate",
    "--outSAMattributes", "NH", "HI", "nM", "AS", "CR", "UR", "CB", "UB", "GX", "GN", "sS", "sQ", "sM",
    "--limitBAMsortRAM", "30000000000",
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def metadata_path(work_dir):
    path = os.path.join(work_dir, os.path.basename(METADATA_URL))
    if not os.path.exists(path):
        subprocess.run(["curl", "-sSfL", "--retry", "5", "-o", path + ".part", METADATA_URL], check=True)
        os.replace(path + ".part", path)
    return path


def library_cells(work_dir):
    m = pd.read_csv(metadata_path(work_dir), sep="\t")
    return {lib: set(g["Cell barcode"].str.replace("-", "", regex=False)) for lib, g in m.groupby("Library")}


def run_libraries():
    with open(os.path.join(HERE, "runs.tsv")) as f:
        return {r["run"]: r["library"] for r in csv.DictReader(f, delimiter="\t")}


def check_library(counts_tsv, libs, lib, top=20000):
    """Fraction of the library's metadata cells among the run's most-read barcodes (must be ~1),
    and the library with the next highest fraction."""
    bcs = set(pd.read_csv(counts_tsv, sep="\t", header=None, nrows=top)[0])
    f1 = len(libs[lib] & bcs) / len(libs[lib])
    f2, lib2 = max((len(c & bcs) / len(c), other) for other, c in libs.items() if other != lib)
    if f1 < 0.9:
        raise RuntimeError(f"only {100 * f1:.0f}% of {lib}'s cells are among the run's top barcodes")
    return f1, lib2, f2


def process(run, lib, args, libs):
    work = args.work_dir
    fq = os.path.join(work, "fastq")
    os.makedirs(fq, exist_ok=True)
    r1, r2, wl, bc = (os.path.join(fq, f"{run}_{s}") for s in
                      ("R1.fastq", "R2.fastq", "whitelist.txt", "barcode_reads.tsv"))
    t0 = time.time()
    r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "reformat_fastq.py"),
                        os.path.join(work, "reads", f"{run}.fastq.gz"), r1, r2, wl, bc],
                       check=True, capture_output=True, text=True)   # a process each: no shared GIL
    n, skipped, nb = (int(x.replace(",", "")) for x in re.findall(r"\d[\d,]*", r.stdout)[:3])
    f1, lib2, f2 = check_library(bc, libs, lib)
    out = os.path.join(work, f"starsolo_{lib}")
    if os.path.exists(out):                       # an interrupted earlier attempt
        shutil.rmtree(out)
    os.makedirs(out)
    with open(os.path.join(work, "logs", f"{run}.star.log"), "w") as lg:
        subprocess.run([args.star, "--genomeDir", os.path.abspath(args.index), "--readFilesIn", r1, r2,
                        "--soloCBwhitelist", wl, *STAR_ARGS, "--runThreadN", str(args.threads)],
                       cwd=out, stdout=lg, stderr=subprocess.STDOUT, check=True)
    os.remove(os.path.join(out, "Aligned.sortedByCoord.out.bam"))
    shutil.move(bc, os.path.join(out, "barcode_reads.tsv"))
    for f in (r1, r2, wl):
        os.remove(f)
    with open(os.path.join(out, "Solo.out", "Gene", "Summary.csv")) as f:
        summary = dict(line.strip().split(",", 1) for line in f if "," in line)
    msg = (f"{run} = {lib} ({100 * f1:.0f}% of its cells in the top barcodes; next {lib2} {100 * f2:.0f}%): "
           f"{n:,} reads, {nb:,} barcodes, {summary.get('Estimated Number of Cells')} cells called, "
           f"{float(summary.get('Reads Mapped to Genome: Unique', 'nan')):.3f} unique mapped, "
           f"{time.time() - t0:.0f}s")
    with open(os.path.join(work, "aligned", f"{run}.tsv"), "w") as f:
        f.write(f"{run}\t{lib}\t{f1:.4f}\t{lib2}\t{f2:.4f}\t{n}\t{summary.get('Estimated Number of Cells')}\n")
    return msg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work_dir")
    ap.add_argument("--star", required=True, help="STAR 2.7.x binary")
    ap.add_argument("--index", required=True, help="STAR index (see star_index.sh)")
    ap.add_argument("--jobs", type=int, default=2, help="runs aligned at once")
    ap.add_argument("--threads", type=int, default=32, help="STAR threads per run")
    ap.add_argument("--wait", action="store_true", help="wait for runs still downloading")
    args = ap.parse_args()
    work = args.work_dir
    for d in ("logs", "aligned"):
        os.makedirs(os.path.join(work, d), exist_ok=True)
    run_lib = run_libraries()
    runs = sorted(run_lib)
    libs = library_cells(work)
    log(f"{len(runs)} runs, {len(libs)} libraries in the cell metadata")
    pending = [r for r in runs if not os.path.exists(os.path.join(work, "aligned", f"{r}.tsv"))]
    failed, running = [], {}
    with cf.ThreadPoolExecutor(args.jobs) as ex:
        while pending or running:
            for run in list(pending):
                if len(running) >= args.jobs:
                    break
                if os.path.exists(os.path.join(work, "reads", f"{run}.fastq.gz")):
                    running[ex.submit(process, run, run_lib[run], args, libs)] = run
                    pending.remove(run)
            if not running:
                if not args.wait or os.path.exists(os.path.join(work, "reads", ".finished")):
                    break
                time.sleep(20)
                continue
            done, _ = cf.wait(running, timeout=20, return_when=cf.FIRST_COMPLETED)
            for fut in done:
                run = running.pop(fut)
                try:
                    log(fut.result())
                except Exception as e:  # keep going; reported at the end
                    failed.append(run)
                    log(f"{run} FAILED: {e!r}")
    rows = [open(os.path.join(work, "aligned", f"{r}.tsv")).read().split("\t")
            for r in runs if os.path.exists(os.path.join(work, "aligned", f"{r}.tsv"))]
    found = [r[1] for r in rows]
    log(f"aligned {len(rows)}/{len(runs)} runs; failed {failed}; not downloaded {pending}")
    if len(set(found)) != len(found):
        log(f"ERROR: libraries assigned twice: {sorted(l for l in set(found) if found.count(l) > 1)}")
    missing = sorted(set(libs) - set(found))
    log(f"libraries without a run: {missing}" if missing else "every library has exactly one run")
    sys.exit(1 if failed or pending or missing or len(set(found)) != len(found) else 0)


if __name__ == "__main__":
    main()
