# Hematopoiesis data (Fig. 3): from raw reads to `data_train_heme.mat`

These scripts build `data/data_train_heme.mat` from the public raw reads. They
are not part of the `scd_paper` package: they need STAR (not pip-installable),
a 61 GB download and ~150 GB of disk.

## Run it

```bash
bash run_all.sh WORK_DIR        # PY=<python> STAR=<STAR binary> optional
```

or step by step:

```bash
bash star_index.sh WORK_DIR                                        # 0. STAR 2.7.11b + GRCm38/Ensembl 93 index
python download_reads.py WORK_DIR                                  # 1. raw reads from ENA (md5-checked)
python align.py WORK_DIR --star STAR --index WORK_DIR/star_index   # 2. reformat + STARsolo per run
python build_dataset.py WORK_DIR --check ../../data/data_train_heme.mat   # 3. cells, genes, PCA, comparison
```

Steps 1 and 2 can run at the same time: `align.py --wait` aligns each run as
soon as it is downloaded. All steps skip work already done, so they can be
re-run after an interruption.

`build_dataset.py --check` compares the result with the shipped
`data/data_train_heme.mat`. Cells, genes and labels must be identical; the
differences in gene means, variance explained and PCA output are printed.
The shipped PCA is in single precision, so the data are also compared
independently of it: whether the shipped coefficients are eigenvectors of
the rebuilt data's covariance.

**Requirements:**

* `curl` and `gzip`.
* STAR 2.7.x: `star_index.sh` downloads the static Linux binary of 2.7.11b
  unless `STAR` is set.
* Python with numpy, scipy, pandas, anndata, scanpy and scikit-misc. The
  package's baselines environment, `pip install -e ".[scvi,prep]"`, has
  them all, since scanpy comes with scvi-tools.
* About 150 GB of disk:
  * 61 GB of reads;
  * 30 GB for the reference and index;
  * 23 GB of STARsolo output;
  * up to 20 GB of temporary FASTQs per run being aligned.
* About 60 GB of RAM per run being aligned (`--jobs`; default 2 runs of
  32 threads each).

**If ENA does not serve a file.** If ENA answers a request with anything
other than the file (for example a redirect), `download_reads.py` stops
rather than saving the answer. Two ways forward:

* re-run `download_reads.py` later;
* or pass `--fasterq-dump PATH`, with PATH pointing to the `fasterq-dump`
  binary of NCBI's SRA Toolkit (version 3.4.1). The script then builds
  the run's FASTQ from NCBI's `.sra` file instead, which is free to download
  from AWS, with the same read names as ENA's file.

## Data

* **Study**: Weinreb, Rodriguez-Fraticelli, Camargo & Klein, *Lineage tracing on
  transcriptional landscapes links state to fate during differentiation*,
  Science 367, eaaw3381 (2020). The benchmark uses the *in vitro* experiment: mouse
  haematopoietic progenitors (Lin⁻Kit⁺Sca1⁺ and Lin⁻Kit⁺Sca1⁻) sampled on
  days 2, 4 and 6, sequenced with inDrops.
* **Reads**: GEO GSE140802, sample GSM4185642, which is SRA experiment SRX7199569.
  * 35 runs, SRR10510898–SRR10510932, one per inDrops library, with 27–79
    million reads each: 1.46 billion reads and 61.2 GB of gzipped FASTQ at
    ENA.
  * The deposited reads are already demultiplexed. Each read is the cDNA (up
    to 61 bp), and its name carries the cell barcode (two 8 bp halves) and the
    6 bp UMI.
  * `runs.tsv` gives each run's library: the name of the file submitted to
    SRA (`<library>.sorted.fastq.gz`; `sFiV_` before the three day-2 `d2_*`
    libraries), as NCBI's SRA data locator lists it, with the read count.
  * SRR10510913 (`LSK_d2_3`) also holds the reads of all the cells of
    `LSK_d4_1_1`, a library that has its own run (SRR10510914). Cell
    selection by library (step 3.1 below) drops those cells.
* **Cell metadata**: GEO `GSM4185642_stateFate_inVitro_metadata.txt.gz`.
  It lists 130,887 cells in 35 libraries (848–7,617 each), with library,
  cell barcode, time point, starting population and cell type annotation.
  `align.py` downloads it.
* **Gene lists** (in this folder):
  * `mouse_tfs.txt`: 1,721 mouse transcription factors (gene symbols).
  * `table_s3_genes.txt`: the 391 gene symbols of Weinreb et al.'s Table S3,
    sheet *DGE of progenitors in vitro*, column *Gene symbol*, written by
    `table_s3_genes.py` from `aaw3381-weinreb-table-s3.xlsx` (a Science
    supplementary file, downloaded by hand).

## What each step does

**0. Genome index** (`star_index.sh`). The GRCm38 primary assembly and the
Ensembl release 93 annotation, indexed with
`STAR --runMode genomeGenerate --sjdbOverhang 60`.

**1. Download** (`download_reads.py`). ENA's `fastq.gz` file for each run is
fetched in several byte ranges at once. Each file is checked against ENA's
md5.

**2. Alignment** (`align.py`), for each run:

1. *Reformat* (`reformat_fastq.py`), from ENA's read names
   `@SRR….n BC1-BC2:UMI:read/1`. It writes:
   * R1: the cDNA read;
   * R2: a synthetic 22 bp read, BC1 + BC2 (16 bp cell barcode) + UMI
     (6 bp), with quality `F`;
   * a whitelist of every barcode seen in the run, so STARsolo corrects no
     barcodes.
2. *Library*: taken from `runs.tsv`, then checked: all of the library's cells
   in the metadata must be among the run's 20,000 most-read barcodes.
3. *STARsolo*, with these settings:
   ```
   --soloType CB_UMI_Simple --soloCBstart 1 --soloCBlen 16 --soloUMIstart 17 --soloUMIlen 6
   --soloCBwhitelist <run>_whitelist.txt --soloFeatures Gene Velocyto
   --soloCellFilter EmptyDrops_CR --soloMultiMappers EM
   --outSAMtype BAM SortedByCoordinate --outSAMattributes NH HI nM AS CR UR CB UB GX GN sS sQ sM
   --limitBAMsortRAM 30000000000
   ```
   Three outputs are used downstream:
   * the cells STARsolo calls (EmptyDrops);
   * their Gene counts, `Gene/filtered/matrix.mtx` (uniquely mapped reads);
   * their spliced counts, `Velocyto/filtered/spliced.mtx`.

   The BAM and the reformatted FASTQs are deleted.

**3. Dataset** (`build_dataset.py`):

1. *Cells* (each library): the cells STARsolo called that are also in the
   cell metadata for that library (barcode `BC1-BC2`), in STARsolo's order
   (sorted barcodes): 122,767 of the 130,887 cells in the metadata. Gene
   names are made unique as anndata does (`Gene-1`, …).
2. *Genes* (each library): genes with ≥ 3 counts (Gene counts) in ≥ 3 of
   those cells.
3. *Combine*: libraries concatenated in order of name (`LK_d2`, `LK_d4_1`, …,
   `LSK_…`, `d2_1`, …, `d6_2_3`), keeping the 2,627 genes that pass step 2 in
   every library, sorted by name.
4. *Gene selection*: the union, sorted by name, of
   * 1,000 highly variable genes: `scanpy.pp.highly_variable_genes(adata,
     n_top_genes=1000, flavor="seurat_v3")` on the Gene counts of all cells
     (Seurat's variance-stabilising selection);
   * the transcription factors of `mouse_tfs.txt` present in the data (216
     of 1,721);
   * the Table S3 genes present in the data (216 of 391).

   That makes 1,197 genes.
5. *Expression*: the spliced counts of these genes, each cell scaled to a
   total of 10,000 over these genes (size factor `1e4 / max(total, 1)`),
   then `log1p`, in float32.
6. *PCA*, as MATLAB's `[a, b, ~, ~, e] = pca(X, 'NumComponents', 30)`, in
   double precision (eigendecomposition of the covariance):
   * `a`: the 1,197 × 30 coefficients, with the largest |entry| of each
     column positive;
   * `b`: the scores;
   * `e`: the % of variance explained by all components;
   * `data_mean`: the gene means.
7. *Scaling*: `counts = b / sqrt(mv) * 10`, where `mv` is the mean squared
   norm of the rows of `b`, so the points' mean squared norm is 100
   (float32). `counts` is what the models are trained on.
8. *Labels*: `L_day` is the time point (2, 4, 6). `L_start` and `L_type` are
   1-based codes of the starting population and cell type annotation, with
   the names (`Lu_start`, `Lu_type`) in sorted order.

The output `data_train_heme.mat` has the variables of the shipped file plus
`gene_names`. The package reads `counts`, `L_day` and `L_type`.

## Files

| file | |
|---|---|
| `run_all.sh` | all steps |
| `star_index.sh` | STAR binary, reference, index |
| `download_reads.py` | reads from ENA (or NCBI's `.sra` files) |
| `reformat_fastq.py` | one run → STARsolo's R1/R2/whitelist |
| `align.py` | reformat, library check, STARsolo for every run |
| `build_dataset.py` | `data_train_heme.mat`; `--check` compares with the shipped file |
| `table_s3_genes.py` | `table_s3_genes.txt` from the Table S3 .xlsx |
| `runs.tsv` | run → library |
| `mouse_tfs.txt`, `table_s3_genes.txt` | gene lists |
