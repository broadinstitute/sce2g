# Changelog

## 0.1.0 (unreleased)

First release of the Python rewrite of the ABC pipeline (legacy commit `92ac503`).

- Python API (`abcmodel.io`, `regions`, `activity`, `contact`, `predict`, `score`, `sc`) and the
  `abc-model` command line, replacing the Snakemake workflow.
- Peak calling with MACS3, in-process (in a child process from notebooks, see {doc}`performance`).
- BAM files decoded with libdeflate and numba on threads.
- Pseudobulk single-cell ATAC-seq from fragment files, with counting flavors.
- Legacy bugs fixed, see {doc}`legacy-differences`.
