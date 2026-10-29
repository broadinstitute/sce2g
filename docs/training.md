# Training

`sce2g train` fits a model on CRISPR-tested element-gene pairs (the EPCrisprBenchmark K562 table
of legacy scE2G) from the results folders of one or more clusters (or feature tables made
elsewhere, one row per pair):

```bash
sce2g train -f results/K562 -t feature_table.tsv \
    --crispr EPCrisprBenchmark_ensemble_data_GRCh38.intGENCODEv43.tsv.gz -n my_model -o models
```

It writes a model directory (`model.json`, `feature_table.tsv`, `qnorm_reference.tsv.gz`) that
`predict` and `run` accept, with the held-out predictions and per-chromosome metrics.
`model.json` records the predictor parameters of the features (`params`, the predictor
defaults; results folders are recomputed with them, and feature tables made elsewhere are taken
to use them); predictions compute the features with the same parameters.

Steps ({mod}`sce2g.train`):

1. **Overlap** ({func}`~sce2g.train.crispr_overlap`): each CRISPR pair takes the features of the
   predicted pairs of the same gene overlapping its element, aggregated with the feature table's
   `aggregate` column; missing values get its `fill`. Pairs of genes outside the TSS
   annotation and pairs without a known outcome are dropped.
2. **Fit** ({func}`~sce2g.train.fit`): unpenalized logistic regression on `log(|x| + 0.01)`, on
   all pairs and once without each chromosome. `e2g_score` of a pair comes from the model trained
   without its chromosome.
3. **Threshold**: the held-out score at 70 % recall ({func}`~sce2g.train.threshold_at_recall`).
4. **Quantile reference**: 10,001 quantiles of the full model's scores of all pairs of the
   `--features` tables (genome-wide), or a file (`--qnorm-reference`). Quantile normalization
   then maps another cluster's genome-wide score distribution onto the training clusters'. As
   normalization against the training clusters' own distribution is close to the identity, the
   threshold on raw held-out scores is approximately the threshold on their normalized scores.

## Benchmark

{func}`sce2g.evaluate.crispr_scores` and {func}`sce2g.evaluate.benchmark` score predictions as the
CRISPR benchmark of the scE2G paper (the CRISPR_comparison pipeline) does: CRISPR pairs with an
outcome and a TSS, the element midpoint within 1 Mb of the TSS, genes in the annotation; each
pair takes the largest score of the predicted pairs overlapping its element (0 without one).
Genes are matched by ID and overlaps are half-open (CRISPR_comparison: by symbol, closed), which
changes no K562 Xu pair.
AUPRC counts one point per distinct score, without the lowest score's point, with trapezoids
between points and a rectangle from recall 0 to the first point; precision is taken at the
highest score cutoff reaching 70 % recall. Intervals come from bootstrap samples of the pairs
(samples with one outcome only are left out), with precision at the cutoff found on all pairs.
On the paper's K562 Xu predictions this gives its numbers exactly (multiome 0.6255, ATAC 0.5870;
`validation/paper/k562_xu/benchmark.py`).

Training metrics ({func}`~sce2g.train.auprc`, {func}`~sce2g.train.precision_at_recall`, used by
`sce2g train` and {mod}`sce2g.evaluate`'s feature-set comparisons) keep the legacy ENCODE_rE2G
definitions: scikit-learn's curve (ending at recall 0 with precision 1), and precision at the
point closest to 70 % recall, above or below it, found again in each bootstrap sample. AUPRC
differs from the benchmark's when tied scores open the curve.

## Differences from legacy ENCODE_rE2G

- The fit is the exact likelihood maximum (Newton's method). Legacy used scikit-learn's lbfgs
  with `tol=1e-4`, which stops earlier; on a test table of 10,356 pairs the coefficients agree to
  1e-4 (held-out models to 1e-3) and the exact fit has the higher likelihood. scikit-learn's
  lbfgs also changed between versions (1.2 to 1.8), so legacy fits depended on the version.
- CRISPR elements and predicted elements are overlapped as half-open intervals (legacy: closed,
  as for the external features).
- A held-out chromosome whose remaining pairs have one outcome is skipped with a warning
  (legacy failed); this is the case of the chr22 example data.
- The CRISPR overlap is identical to legacy with the legacy overlap shims (`tests/golden`).
