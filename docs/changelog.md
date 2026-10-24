# Changelog

## 0.1.1 (2026-10-23)

- Reference files and models are no longer part of the package. They are read from
  `$SCE2G_DATA`, else from `/scratch/$USER/reference/sce2g-0.1`, else from `~/.cache/sce2g-0.1`
  (`genes.intGENCODEv43.bed.gz`, `tss500bp.intGENCODEv43.bed.gz`, `gene_classes.tsv.gz`,
  `gene_names.gencode43.tsv.gz`, `models/`). Results are unchanged.
- Requires abc-model 0.1.1 (reference files outside abc-model too).

## 0.1.0 (2026-10-23)

Legacy-compatible release of the Python rewrite of scE2G (commit `b76d206`, with ENCODE_rE2G
`5930e746` and ABC `9574a53`). With the shims in `tests/golden/legacy.py`, thresholded predictions
are identical to legacy scE2G on the chr22 example clusters (powerlaw and Hi-C models); see
{doc}`legacy-differences`.

- Prediction for scATAC and multiome clusters on top of abc-model 0.1: Kendall correlations,
  ARC-E2G, rE2G features and the four v3 models; no R, Snakemake or ENCODE_rE2G.
- `sce2g run` reads the legacy config and cluster table and writes the legacy results layout;
  `sce2g predict`, `sce2g train` and {func}`sce2g.predict.groups` for notebooks.
- Training: CRISPR overlap, leave-one-chromosome-out logistic regression, metrics, thresholds.
- Two chr22 clusters on 8 CPUs: 147 s, against 24 min for legacy scE2G.
