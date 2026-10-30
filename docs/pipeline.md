# Pipeline outputs

`sce2g run` writes one folder per cluster, `results_dir/<cluster>/`:

| File | Content |
|---|---|
| `peaks.narrowPeak.gz` | MACS3 peaks (or the given ones) |
| `elements.parquet` | candidate elements with their signal, class and activity |
| `genes.parquet` | genes with their promoter signal, classes and, with RNA, RNA metrics (and with `kendall_null`, the Kendall background statistics) |
| `pairs.parquet` | element-gene pairs of expressed genes with distance, contact and ABC score |
| `kendall.parquet` | peak-gene Kendall correlations (RNA models) |
| `tss.parquet` | TSS regions used by the predictors |
| `features/<predictor>.parquet` | predictor columns, in the row order of `pairs.parquet` |
| `scores/<model>.parquet` | `e2g_score` and `e2g_score_qnorm` of each pair |
| `links/<model>.tsv.gz` | pairs at or above the model threshold, with features and scores |
| `links/<model>.bedpe.gz` | the same links for genome browsers (IGV) |
| `qc.tsv.gz` | one row of statistics per model, with fragment, cell and UMI counts |
| `specificity/distance.tsv.gz` | with `specificity`: links above the Kendall background by distance, per null ({doc}`methods`) |
| `specificity/peaks.parquet` | with `specificity`: element-side tests, calls, p-value and broad flag of each peak, per null |
| `provenance.json` | sce2g version, inputs, chromosome sizes, predictor versions and parameters, model thresholds |

The folder is also the cluster's feature store ({mod}`sce2g.store`, {doc}`predictors`): new
predictors and added scores are computed from its files without recomputing peaks, ABC or
Kendall correlations.

Parquet tables keep full precision, except the scores, which have 3 significant digits (they are
computed and thresholded at full precision). Text files are gzipped, tab-separated, with floats
in their shortest exact form and missing values as empty fields. Column names are described in
{doc}`from-legacy`.

## Derived tables

Tables that the legacy pipeline wrote and that repeat the pairs are made on demand:

```bash
sce2g export results/T_cells predictions -m multiome_powerlaw_v3 -o T_predictions.parquet
```

| Table | Content |
|---|---|
| `predictions` | all pairs with the features and scores of a model (`-m`) |
| `features` | all pairs with the features of a model (`-m`) |
| `gene-stats` | per gene: expression flag, elements and distal links at `--threshold` |
| `variant-overlap` | lenient ABC predictions with elements shrunk by 150 bp |
| `elements-bed`, `genes-bed` | BED files of the elements and gene bodies |

From Python: {mod}`sce2g.export`.
