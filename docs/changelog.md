# Changelog

## Unreleased

Breaking changes; results, files and names differ from 0.1 and legacy scE2G. {doc}`from-legacy`
lists every change for users of legacy scE2G and ABC.

- New predictor `ctcf_motif` (`element_ctcf_motif_odds`), from the reference genome
  (`hg38/genome.fa` in the reference directory); {doc}`predictors`.
- {mod}`sce2g.encode`: ENCODE histone marks, CTCF and EP300 of a store's elements, streamed
  from the portal and added as precomputed scores with the H3K27ac ABC; {doc}`predictors`.
- Feature stores write their files under a temporary name and rename them into place, and lock
  `provenance.json` while changing it, so several processes can add features to one store at once.
- snake_case names everywhere: columns (one name per quantity, e.g. `gene_id`, `element_class`,
  `abc_score`, `n_tss_between`, `e2g_score_qnorm`), files, config keys and sample-table columns.
  {mod}`sce2g.legacy` maps the legacy names and converts legacy tables and model directories.
- Results folders ({doc}`pipeline`): `peaks.narrowPeak.gz`, `elements.parquet`,
  `genes.parquet`, `pairs.parquet`, `kendall.parquet`, `features/`, `scores/<model>.parquet`,
  `links/<model>.tsv.gz` and `.bedpe.gz`, `qc.tsv.gz`, `provenance.json`, for both `sce2g run`
  and `sce2g abc run`. Files that repeated the pairs are gone (a chr22 cluster: 140 MB instead
  of 470 MB); `sce2g export` makes the predictions, features, gene statistics, variant-overlap
  table and BED files on demand. Text files are gzipped; Parquet keeps full precision except
  the scores (3 significant digits).
- Config files and sample tables in a new format, paths relative to the file;
  `sce2g convert-config` converts legacy scE2G and ABC configs. `sce2g run --root` is gone.
- `abc_denominator` is the sum of the ABC numerators of the gene (legacy `ABC.Denominator` was
  its inverse, and {mod}`sce2g.legacy` drops it); `E2G.Score.qnorm.ignoreTPM`, `CellType`, per-file signal columns and derivable
  contact columns are not written.
- `sce2g train -f` takes results folders.
- Each model is scored on its own feature table, so models whose features share a name but not an
  input (scATAC megamap and powerlaw) run together, and `links/<model>.tsv.gz` holds only that
  model's features; `sce2g export predictions` applies the TPM threshold as the pipeline does.
- The results folder keeps the Kendall correlations (`kendall.parquet`); the Kendall, ARC-E2G
  and RNA features are computed from it and the gene table, so they survive predictor updates.
  Predictors read `inputs.kendall` instead of the ARC table.
- The `kendall` predictor computes only `kendall`; `arc_e2g` computes `arc_e2g_score` from the
  `abc_score` and `kendall` columns. Predictors list the columns of other predictors they read
  in `USES`; the feature store recomputes them when those change.
- RNA metrics come from the RNA matrix for every gene; legacy scE2G gave genes without a Kendall
  correlation RNA metrics of 0 ({doc}`legacy-differences`). `expression` predictor version 4.
- Elements and promoters without reads have activity 0 and RPM/RPKM quantile 0 (legacy quantile
  normalization gave them an activity above 0); self-promoters without activity score 0, not 1
  ({doc}`abc/legacy-differences`).
- `sce2g abc run` writes a feature store: `tss.parquet`, `features/`, chromosome sizes in
  `provenance.json`, links in `links/abc.*`; provenance is only rewritten when a step ran.
- bedpe links are named `<gene_name>|<element_id>` in both pipelines; `qc.tsv.gz` columns are
  renamed (`n_distal_links`, `n_fragments`, `sample`, ...).
- `score_column: e2g_score_cv_qnorm` computes the held-out-chromosome scores; config `models`
  accept a comma-separated string and model folders relative to the config.

- Predictors ({doc}`predictors`): features are plain modules in `sce2g.predictors`, listed in an
  explicit registry; a template, a "write a predictor" guide, `AGENTS.md` and an `add-predictor`
  skill for AI agents.
- Feature store (`sce2g.store`): each cluster's pairs, predictor inputs and columns, with
  provenance; new predictors and added score tables (by pair, element or gene) compute only their
  own columns. The results folder of each cluster is its store.
- Evaluation (`sce2g.evaluate`, `sce2g evaluate`): feature sets compared on CRISPR pairs, held-out
  AUPRC and precision at 70 % recall with bootstrap intervals and paired differences.
- abc-model is merged into sce2g as {mod}`sce2g.abc` (history kept); its commands are
  `sce2g abc ...`. One reference directory (`$SCE2G_DATA`, else `/scratch/$USER/reference/sce2g`,
  else `$XDG_CACHE_HOME/sce2g`; see {doc}`install`) holds all reference files and models;
  `ABCMODEL_DATA` is gone.
- The CRISPR benchmark of the scE2G paper ({doc}`training`): `evaluate.crispr_scores` (its pairs
  and overlap) and `evaluate.benchmark` (AUPRC and precision at 70 % recall as CRISPR_comparison
  computes them, with bootstrap intervals and paired differences) reproduce its K562 Xu numbers.

- Genes are matched by Ensembl ID everywhere (peak-gene pairs, RNA matrices, ARC-E2G,
  features, gene classes, the CRISPR overlap, gene lists and statistics); gene names are only
  shown. RNA matrices with Ensembl IDs (10x `.h5` and directories, AnnData `var["gene_ids"]`)
  are matched by ID; others by name through the GENCODE v43 names (or `gtf=`).
- Gene class tables are keyed by `gene_id`: `predict.cluster` refuses a table by gene name or
  with repeated IDs, and `sce2g.legacy.convert_table(..., "gene_classes", genes)` converts the
  legacy table (by name and chromosome).
- Models record the predictor parameters they were trained with (`params` in `model.json`,
  written by `sce2g train` and {func}`sce2g.legacy.convert_model`); `predict.cluster` computes
  the features with them and has no `tss_anchor` argument. `n_tss_between` (legacy
  `numTSSEnhGene`) counts from the far edge of the element, as the v3 models were trained.
- Feature stores compute columns with the given parameters, else the predictor defaults, and
  recompute columns recorded with other ones; they reused the recorded parameters (e.g.
  `n_tss_between` with `anchor="midpoint"`, the default from 2026-10-23 to 2026-10-27).
- Fragments are `sce2g.abc.signal.Fragments` (integer chromosome and barcode codes;
  `sce2g.elements.Fragments` is the same class); `#` header lines of Cell Ranger fragment files
  are skipped. `elements.abc` takes a `Fragments` instead of three arrays, MACS3 gets the reads
  in memory, and `ABC.reads` is gone.
- Kendall correlations use `threads` CPUs, by default all available ones (they ran on one).
- `predict.groups` gives each group only its own RNA cells when `rna` is a `Counts` object or a
  file (it gave every group the whole matrix); a file is read once.
- 10x `.h5` files and matrix directories keep only `Gene Expression` features (Cell Ranger ARC
  matrices also hold `Peaks`).
- ARC-E2G is the ABC score, with a warning, when fewer than two pairs have an ABC score and a
  Kendall correlation or either is constant (it raised an error or gave NaN).
- `e2g_score_cv` of chromosomes without a held-out model (e.g. chrY) is the full model's score
  (it raised KeyError).
- `train.fit` on one chromosome, or with every fold skipped, leaves `e2g_score` NaN, and
  `Fit.model` asks for `score_threshold` (it raised KeyError).
- `sce2g train` reads only the model features and the pair columns of the feature tables.
- The pixi environment has snapatac2, with its MACS3 requirement overridden to MACS3 3.1.
- `score_column` (legacy `final_score_col`) now also selects the score that pairs are thresholded on,
  as in legacy scE2G; `predict.cluster` has a `score_column` argument.
- Hi-C must be a `.hic` file or a cache of one; `ClusterSpec.hic_type` is removed.
- {class}`sce2g.abc.contact.HiC` reads a Hi-C cache directory (backend `"table"`, chosen for a
  directory): the normalized contacts of a `.hic` file within 5 Mb, one Parquet table per
  chromosome, and a manifest, written by `validation/hic/cache_hic.py` ({doc}`abc/methods`).
  It gives the same contacts and powerlaw fit as the `.hic` file without reading it again.
- A URL in the `hic` column of a `sce2g run` sample table stays a URL (it was read as a path).
- Models need RNA counts when they use any of `rna_mean_log_norm`, `rna_tpm`, `rna_pct_cells`,
  `kendall` or `arc_e2g_score` (`features.uses_rna`).
- `Model.load` of an unknown model names the reference model directory and the available
  models.
- `Reference.gtf()` is removed.
- RNA matrices named `.csv` or `.csv.gz` are read whether gzipped or not (detected from the
  content).
- `sce2g.train` is loaded lazily like the other submodules.
- Kendall background ({mod}`sce2g.background`, {doc}`methods`): `predict.cluster(kendall_null=)`
  and the `sce2g run` key `kendall_null` (`trans`, `far_cis` or `both`; default none) correlate
  each gene with peaks of other chromosomes or of its own at least 10 Mb away, and add the mean,
  standard deviation, call rate and call cutoff of these background correlations to
  `genes.parquet`. New predictors `kendall_z_trans`, `kendall_z_far_cis`, `arc_z_trans` and
  `arc_z_far_cis`. `specificity=True` (key `specificity`) also writes the specificity report,
  `specificity/distance.tsv.gz` and `specificity/peaks.parquet`. Results without these options
  are unchanged.
- `kendall_z_*` floor the gene's background standard deviation at the median over genes
  (parameter `sd_floor`: `"median"`, the default; `"none"` keeps the gene's own, as before).
  `kendall_z` version 2, so feature stores recompute `kendall_z_*` and the `arc_z_*` that use
  them.
- `kendall.expression_tests` also returns the matrices the correlations come from, and
  `kendall.tau` correlates their columns; `predict.cluster` frees the accessibility matrix after
  the Kendall correlations.

- ABC options, off by default ({doc}`abc/methods`):
  - `split_summits` cuts candidate elements halfway between their summits, and each read
    counts in the element holding its midpoint (`signal.Reads.midpoints`), so reads crossing a
    cut count once;
  - `qnorm_method="quantile"` matches elements to the qnorm reference by quantile within their
    class instead of by rank; `None` skips quantile normalization. Split elements refuse the
    rank method, whose extrapolation gives 0 beyond the reference's ranks;
  - `accessibility_measure="density"` normalizes the smoothed Tn5 cut-site density at the
    element's peak ({func}`sce2g.abc.signal.density`, `element_atac_density`) instead of the
    RPM.

  They are keywords of `elements.abc`, `predict.cluster` (recorded in the store's provenance,
  `source.abc`) and `abc.sc.predict_groups`, and an `abc:` section of the `sce2g run` config.
  `sce2g abc run` takes `activity.qnorm_method`, checked when the config is read;
  `sce2g abc candidates --split-summits` and `sce2g abc quantify --qnorm-method`.
  `sce2g abc quantify` counts reads by overlap, split elements too, and refuses the rank method
  for book-ended elements.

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
