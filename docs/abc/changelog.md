# abc-model changelog

Changes of abc-model before its merge into sce2g; later changes are in the {doc}`sce2g changelog </changelog>`.

## Unreleased

Breaking changes; results differ from 0.1 and the legacy pipeline.

- Genes are identified by Ensembl ID (version removed), which must be unique in the gene
  table; names need not be. Scores, Hi-C fallbacks, gene statistics and `sc.link_matrix` group
  by `TargetGeneEnsembl_ID`. Expression tables and the ubiquitous-gene list match Ensembl IDs,
  else gene names.
- Reference files are no longer part of the package; they are read from a reference
  directory (`$SCE2G_DATA`, see {doc}`/install`). The default gene list is scE2G's GENCODE v43
  list (20,531 genes, unique Ensembl IDs) instead of the legacy RefSeq list, in which some
  genes share an Ensembl ID.
- hg19 is no longer supported.
- Peaks on fragment files (bulk and `sc.predict_groups`) are called by MACS3 on the reads in
  memory instead of a tagAlign text file; the peaks are identical, and the genome-wide K562
  snATAC replicate (225 million fragments) no longer spends 19 min writing and parsing reads.
  Fragment files need MACS3: `executable: macs2` is rejected for them.
- Empty narrowPeak and BED files (MACS3 found no peaks) are read as empty tables.
- Group labels containing `/` no longer break single-cell peak calling.
- A plain BED file in the biosample `peaks` column no longer crashes the candidates and QC steps.
- Fragment files are read without one Python string per fragment: `signal.Fragments` holds
  chromosomes and barcodes as integer codes plus their names, and int32 positions.
  `read_fragments` and `count_fragments` also accept a `Fragments` object. Reading the 225
  million fragments of a K562 snATAC-seq file into an `"abc"` source takes 45 s and 11 GB of
  memory instead of 147 s and 61 GB.
- Barcodes whose group is missing (NaN or None) are ignored instead of forming a group `"nan"`.
- `PairedInsertions` stores its insertions sorted (new field `right_by_left`).
- `signal.load_all` and `activity.load_signals` read a file listed twice only once and take a
  `cache` of sources already loaded; the pipeline reads a fragment file once for peaks and
  signal.
- QC distance metrics are NaN instead of raising when no pair passes the threshold.
- `sc.predict_groups` returns an empty table, with a warning, when `min_reads` skips every group.
- With `parquet: true`, the filter step reads `EnhancerPredictionsAllPutative.parquet`
  instead of the two gzipped tables; `sce2g abc filter` also reads `.parquet` files.
- `contact.HiC` has a `cache` option that keeps each chromosome in memory once read;
  `sc.predict_groups` uses it, so Hi-C is read and normalized once per run instead of once per
  group (about 3.3 GB for a genome-wide 5 kb ENCODE map).
- A chromosome with no pixels, or missing from the `.hic` file, has no Hi-C contacts (with a
  warning when missing) and falls back to the powerlaw, with both backends. The hictkpy backend
  raised IndexError, and both raised KeyError for a missing chromosome.
- `predict.run` builds the pair table once for all chromosomes instead of concatenating
  per-chromosome tables (peak memory 1.1x instead of 1.6x the table), and returns an empty table
  when no chromosome has both genes and elements.
- `sc.link_matrix` returns a sparse table (`Sparse[float64, 0.0]` columns) instead of a dense
  element-by-gene table.
- `sce2g.abc.datasets.k562_chr22()` reads the example data from `examples/chr22` in the reference
  directory instead of downloading it, and no longer returns the legacy RefSeq `genes` and `tss`
  files; the quickstart and tutorial use the reference genes and promoters restricted to chr22.
- `activity.prepare_genes` no longer takes `name_fields` and `primary`; `name` is the gene symbol
  and the gene table has no `symbol` column.
- `qnorm_K562.tsv` and `abc_thresholds.tsv` are only needed when used (`use_qnorm: true`, no
  explicit threshold).
- `sce2g abc quantify --ubiquitous-genes`; `sc.predict_groups` takes `chrom_sizes`,
  `exclusion_list`, `qnorm` and `ubiquitous_genes`, and `sc.write_tracks` takes `chrom_sizes`.
- Gene files built with `ref: gencode` are named after the GTF and the gene types, so changing
  `gene_types` builds new files.
- The `[sc]` extra no longer installs anndata, which the package does not use.

## 0.1.0 (2026-10-23)

First release of the Python rewrite of the ABC pipeline, compatible with legacy commit `92ac503`: with the shims in `tests/golden/legacy.py`, it reproduces the legacy outputs exactly. Fixes for this version go to the `legacy` branch.

- Python API (`sce2g.abc.io`, `regions`, `activity`, `contact`, `predict`, `score`, `sc`) and the
  `abc-model` command line, replacing the Snakemake workflow.
- Peak calling with MACS3, in-process (in a child process from notebooks, see {doc}`performance`).
- BAM files decoded with libdeflate and numba on threads; tables written by numba kernels on
  threads, with the same text as pandas.
- Gene annotation from a GENCODE release or GTF (`ref: gencode`), recorded in `parameters.json`.
- Peaks from narrowPeak or BED files (`.gz` too); BED peaks use their centers as summits.
- Single-cell peak calling runs all groups in one MACS3 process.
- "Blocklist" is now "exclusion list" (`exclusion_list`, `regions_exclusion_list`); the legacy
  config key `regions_blocklist` is still read.
- Pseudobulk single-cell ATAC-seq from fragment files, with counting flavors.
- Legacy bugs fixed, see {doc}`legacy-differences`.
