#!/usr/bin/env python3
"""Step 1: download the raw reads of Weinreb et al. 2020 (in vitro, GEO GSM4185642).

The 35 sequencing runs of SRA experiment SRX7199569 (one per inDrops library),
61.2 GB of gzipped FASTQ at ENA, 1.46 billion reads. Every file is fetched as
several byte ranges at once (`--ranges`), several files at a time (`--jobs`),
and checked against ENA's md5 before it is renamed to
`<work_dir>/reads/<run>.fastq.gz`.

A run fails if ENA answers with anything other than the requested bytes (for
example a redirect). With `--fasterq-dump PATH` (NCBI SRA Toolkit), such runs
are made from NCBI's .sra files instead, which are free to download from AWS
(NCBI's SRA data locator gives the address and md5): fasterq-dump, read names
written as ENA writes them, read count checked against ENA's.

    python download_reads.py WORK_DIR [--jobs 4] [--ranges 8] [--fasterq-dump PATH] [--runs RUN ...]

Needs curl and gzip. Safe to re-run: finished files are skipped.
"""
import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import os
import shutil
import subprocess
import time

EXPERIMENT = "SRX7199569"
REPORT = ("https://www.ebi.ac.uk/ena/portal/api/filereport?accession={acc}&result=read_run"
          "&fields=run_accession,read_count,fastq_ftp,fastq_bytes,fastq_md5&format=tsv")
SDL = "https://locate.ncbi.nlm.nih.gov/sdl/2/retrieve?acc={run}"     # NCBI SRA data locator


class NotServed(RuntimeError):
    """The server answered a byte-range request with something other than the bytes."""


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def run_table(work_dir, accession=EXPERIMENT):
    """ENA's file report (cached as <work_dir>/ena_runs.tsv): one row per run."""
    path = os.path.join(work_dir, "ena_runs.tsv")
    if not os.path.exists(path):
        subprocess.run(["curl", "-sSfL", "--retry", "5", "-o", path + ".part",
                        REPORT.format(acc=accession)], check=True)
        os.replace(path + ".part", path)
    with open(path) as f:
        return sorted(csv.DictReader(f, delimiter="\t"), key=lambda r: r["run_accession"])


def fetch_range(url, part, start, end):
    """Append bytes start..end of url to part, resuming after dropped connections.

    Only a 206 (partial content) answer is kept, so that an error page or a
    redirect never ends up in the data."""
    want = end - start + 1
    headers = part + ".headers"
    for _ in range(100):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have >= want:
            return have == want
        if os.path.exists(headers):
            os.remove(headers)
        with open(part, "ab") as f:
            r = subprocess.run(["curl", "-sS", "--connect-timeout", "30", "--speed-limit", "10000",
                                "--speed-time", "60", "-D", headers, "-r", f"{start + have}-{end}", url],
                               stdout=f, stderr=subprocess.DEVNULL)
        status = ""
        if os.path.exists(headers):
            with open(headers) as h:
                lines = [line.split() for line in h if line.startswith("HTTP/")]
            status = lines[-1][1] if lines and len(lines[-1]) > 1 else ""
        if status and status != "206":
            os.truncate(part, have)
            raise NotServed(f"{url}: HTTP {status} instead of the requested bytes")
        if r.returncode:
            time.sleep(5)
    return False


def fetch_file(url, dest, size, md5, n_ranges):
    """url -> dest in n_ranges parallel byte ranges; md5-checked; up to 3 attempts."""
    parts = dest + ".parts"
    for attempt in range(3):
        os.makedirs(parts, exist_ok=True)
        step = -(-size // n_ranges)
        bounds = [(i * step, min(size, (i + 1) * step) - 1) for i in range(n_ranges)]
        with cf.ThreadPoolExecutor(n_ranges) as ex:
            futs = [ex.submit(fetch_range, url, f"{parts}/p{i}", *bounds[i]) for i in range(n_ranges)]
        errors = [f.exception() for f in futs if f.exception() is not None]
        if errors:                                  # e.g. NotServed: nothing worth keeping
            shutil.rmtree(parts, ignore_errors=True)
            raise errors[0]
        if all(f.result() for f in futs):
            with open(dest + ".part", "wb") as out:
                for i in range(n_ranges):
                    with open(f"{parts}/p{i}", "rb") as f:
                        shutil.copyfileobj(f, out, 1 << 24)
            got = md5sum(dest + ".part")
            if got == md5:
                os.replace(dest + ".part", dest)
                shutil.rmtree(parts)
                return
            log(f"{os.path.basename(dest)}: md5 {got} != {md5}, downloading again")
            os.remove(dest + ".part")
        shutil.rmtree(parts, ignore_errors=True)
    raise RuntimeError(f"{url}: download failed")


def sra_file(run):
    """Address, size and md5 of NCBI's .sra file for a run on a free (not requester-pays) server."""
    out = subprocess.run(["curl", "-sSfL", "--retry", "5", SDL.format(run=run)],
                         check=True, capture_output=True, text=True).stdout
    for res in json.loads(out)["result"]:
        for f in res.get("files", []):
            if f.get("type") == "sra" and f.get("name") == run:
                for loc in f.get("locations", []):
                    if loc.get("link") and not loc.get("payRequired"):
                        return loc["link"], int(f["size"]), f["md5"]
    raise RuntimeError(f"{run}: NCBI lists no free .sra file")


def from_sra(row, reads_dir, n_ranges, fasterq_dump):
    """FASTQ for a run ENA does not serve, from NCBI's .sra file."""
    run, dest = row["run_accession"], os.path.join(reads_dir, f"{row['run_accession']}.fastq.gz")
    url, size, md5 = sra_file(run)
    tmp = os.path.join(reads_dir, f"{run}.sra_tmp")
    os.makedirs(tmp, exist_ok=True)
    sra = os.path.join(tmp, f"{run}.sra")
    if not os.path.exists(sra):
        fetch_file(url, sra, size, md5, n_ranges)
    # ENA's read names: '@<run>.<n> <original name>/1'; HOME keeps the toolkit's settings in tmp
    subprocess.run([fasterq_dump, "--seq-defline", "@$ac.$si $sn/1", "--qual-defline", "+",
                    "-e", "8", "-t", tmp, "-O", tmp, "-f", sra], check=True,
                   env={**os.environ, "HOME": tmp}, stdout=subprocess.DEVNULL)
    fq = os.path.join(tmp, f"{run}.fastq")
    with open(fq, "rb") as f:
        n = sum(1 for _ in f) // 4
    if n != int(row["read_count"]):
        raise RuntimeError(f"{run}: {n} reads from the .sra file, ENA lists {row['read_count']}")
    with open(dest + ".part", "wb") as out:
        subprocess.run(["gzip", "-1", "-c", fq], stdout=out, check=True)
    os.replace(dest + ".part", dest)
    shutil.rmtree(tmp)


def download(row, reads_dir, n_ranges, fasterq_dump=None):
    run = row["run_accession"]
    dest = os.path.join(reads_dir, f"{run}.fastq.gz")
    if os.path.exists(dest):
        return run, 0.0, ""
    t0 = time.time()
    try:
        fetch_file("https://" + row["fastq_ftp"], dest, int(row["fastq_bytes"]), row["fastq_md5"], n_ranges)
        return run, time.time() - t0, ""
    except NotServed as e:
        if not fasterq_dump:
            raise RuntimeError(f"{e}; ENA does not serve {run}: re-run with --fasterq-dump") from e
    from_sra(row, reads_dir, n_ranges, fasterq_dump)
    return run, time.time() - t0, " (ENA does not serve it: from NCBI's .sra file)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work_dir")
    ap.add_argument("--jobs", type=int, default=4, help="files downloaded at once")
    ap.add_argument("--ranges", type=int, default=8, help="connections per file")
    ap.add_argument("--fasterq-dump", default=None,
                    help="SRA Toolkit's fasterq-dump, for the runs ENA does not serve")
    ap.add_argument("--runs", nargs="*", default=None, help="only these runs")
    args = ap.parse_args()
    reads_dir = os.path.join(args.work_dir, "reads")
    os.makedirs(reads_dir, exist_ok=True)
    finished = os.path.join(reads_dir, ".finished")      # tells align.py --wait to stop waiting
    if os.path.exists(finished) and not args.runs:
        os.remove(finished)
    rows = [r for r in run_table(args.work_dir) if not args.runs or r["run_accession"] in args.runs]
    total = sum(int(r["fastq_bytes"]) for r in rows)
    log(f"{len(rows)} runs, {total / 1e9:.1f} GB, {sum(int(r['read_count']) for r in rows):,} reads")
    t0, done, fetched, failed = time.time(), 0, 0, []
    largest_first = sorted(rows, key=lambda r: -int(r["fastq_bytes"]))
    try:
        with cf.ThreadPoolExecutor(args.jobs) as ex:
            futs = {ex.submit(download, r, reads_dir, args.ranges, args.fasterq_dump): r
                    for r in largest_first}
            for fut in cf.as_completed(futs):
                try:
                    run, dt, note = fut.result()
                except Exception as e:
                    failed.append(futs[fut]["run_accession"])
                    log(f"FAILED: {e}")
                    continue
                done += int(futs[fut]["fastq_bytes"])
                if dt == 0:                         # downloaded before
                    continue
                fetched += int(futs[fut]["fastq_bytes"])
                log(f"{run} ok ({dt:.0f}s){note}; {done / 1e9:.1f}/{total / 1e9:.1f} GB, "
                    f"{fetched / 1e6 / max(time.time() - t0, 1):.1f} MB/s overall")
    finally:
        if not args.runs:
            open(finished, "w").close()
    if failed:
        raise SystemExit(f"failed: {failed} (re-run to retry)")
    log("all downloads verified")


if __name__ == "__main__":
    main()
