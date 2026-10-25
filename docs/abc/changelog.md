# Changelog

## Unreleased

Breaking changes; results differ from 0.1 and the legacy pipeline.

- Genes are identified by Ensembl ID (version removed), which must be unique in the gene
  table; names need not be. Scores, Hi-C fallbacks, gene statistics and `sc.link_matrix` group
  by `TargetGeneEnsembl_ID`. Expression tables and the ubiquitous-gene list match Ensembl IDs,
  else gene names.
- Reference files are no longer part of the package; they are read from a reference
  directory (`$ABCMODEL_DATA`, see {doc}`install`). The default gene list is scE2G's GENCODE v43
  list (20,531 genes, unique Ensembl IDs) instead of the legacy RefSeq list, in which some
  genes share an Ensembl ID.
- hg19 is no longer supported.
- `abcmodel.datasets.k562_chr22()` reads the example data from `examples/chr22` in the reference
  directory instead of downloading it, and no longer returns the legacy RefSeq `genes` and `tss`
  files; the quickstart and tutorial use the reference genes and promoters restricted to chr22.
- `activity.prepare_genes` no longer takes `name_fields` and `primary`; `name` is the gene symbol
  and the gene table has no `symbol` column.
- `qnorm_K562.tsv` and `abc_thresholds.tsv` are only needed when used (`use_qnorm: true`, no
  explicit threshold).
- `abc-model quantify --ubiquitous-genes`; `sc.predict_groups` takes `chrom_sizes`,
  `exclusion_list`, `qnorm` and `ubiquitous_genes`, and `sc.write_tracks` takes `chrom_sizes`.
- Gene files built with `ref: gencode` are named after the GTF and the gene types, so changing
  `gene_types` builds new files.
- The `[sc]` extra no longer installs anndata, which the package does not use.

## 0.1.0 (2026-10-23)

First release of the Python rewrite of the ABC pipeline, compatible with legacy commit `92ac503`: with the shims in `tests/golden/legacy.py`, it reproduces the legacy outputs exactly. Fixes for this version go to the `legacy` branch.

- Python API (`abcmodel.io`, `regions`, `activity`, `contact`, `predict`, `score`, `sc`) and the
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
