# Pipeline outputs

`sce2g run` writes, for each cluster, under `results_dir/<cluster>/`:

| File | Content |
|---|---|
| `Peaks/macs2_peaks.narrowPeak.sorted` | MACS3 peaks (or the given ones) |
| `Peaks/macs2_peaks.narrowPeak.sorted.candidateRegions.bed` | candidate elements |
| `Neighborhoods/EnhancerList.txt`, `GeneList.txt` | element and gene activity (abc-model) |
| `Predictions/EnhancerPredictionsAllPutative.parquet` | ABC pairs of expressed genes |
| `Predictions/EnhancerPredictionsAllPutativeNonExpressedGenes.parquet` | the other ABC pairs |
| `Kendall/Pairs.Kendall.parquet` | peak-gene Kendall correlations (RNA models) |
| `Kendall/gene_expression_metrics.tsv.gz` | per-gene RNA metrics |
| `ARC/EnhancerPredictionsAllPutative_ARC.parquet` | ABC pairs with Kendall and ARC-E2G |
| `genomewide_features.parquet` | model features of all pairs |
| `<model>/scE2G_predictions.parquet` | scores of all pairs |
| `<model>/scE2G_predictions_threshold<t>.tsv.gz` | pairs at or above the model threshold |
| `<model>/scE2G_predictions_threshold<t>_stats.tsv` | prediction statistics |
| `<model>/scE2G_gene_list.tsv.gz`, `scE2G_element_list.tsv.gz` | genes and elements with features |
| `fragment_count.txt`, `cell_count.txt`, `umi_count.txt` | input counts |
| `store/` | feature store: pairs, predictor inputs and columns at full precision, provenance (see {mod}`sce2g.store`) |

With `make_IGV_tracks: True`, thresholded links are also written as
`IGV_dir/<cluster>/<model>/scE2G_predictions_threshold<t>.bedpe`.

Tables of all pairs (`.parquet`) have floats rounded to 3 significant digits, which makes them
about 7 times smaller than gzipped text with full precision; scores are computed and thresholded
at full precision. Read them with `pandas.read_parquet`. The other tables are tab-separated text,
floats in their shortest exact form and missing values as empty fields; `EnhancerList.txt` and
`GeneList.txt` are written by abc-model (floats at 6 decimals).
