# Pipeline outputs

`sce2g run` writes, for each cluster, under `results_dir/<cluster>/`:

| File | Content |
|---|---|
| `Peaks/macs2_peaks.narrowPeak.sorted` | MACS3 peaks (or the given ones) |
| `Peaks/macs2_peaks.narrowPeak.sorted.candidateRegions.bed` | candidate elements |
| `Neighborhoods/EnhancerList.txt`, `GeneList.txt` | element and gene activity (abc-model) |
| `Predictions/EnhancerPredictionsAllPutative.tsv.gz` | ABC pairs of expressed genes |
| `Predictions/EnhancerPredictionsAllPutativeNonExpressedGenes.tsv.gz` | the other ABC pairs |
| `Kendall/Pairs.Kendall.tsv.gz` | peak-gene Kendall correlations (RNA models) |
| `Kendall/gene_expression_metrics.tsv.gz` | per-gene RNA metrics |
| `ARC/EnhancerPredictionsAllPutative_ARC.tsv.gz` | ABC pairs with Kendall and ARC-E2G |
| `genomewide_features.tsv.gz` | model features of all pairs |
| `<model>/scE2G_predictions.tsv.gz` | scores of all pairs |
| `<model>/scE2G_predictions_threshold<t>.tsv.gz` | pairs at or above the model threshold |
| `<model>/scE2G_predictions_threshold<t>_stats.tsv` | prediction statistics |
| `<model>/scE2G_gene_list.tsv.gz`, `scE2G_element_list.tsv.gz` | genes and elements with features |
| `fragment_count.txt`, `cell_count.txt`, `umi_count.txt` | input counts |

With `make_IGV_tracks: True`, thresholded links are also written as
`IGV_dir/<cluster>/<model>/scE2G_predictions_threshold<t>.bedpe`.

ABC tables are written as by abc-model (floats at 6 decimals); the others with floats in their
shortest exact form and empty fields for missing values. Legacy files had floats at 15 significant
digits (R) or 17 (pandas) and `NA` for missing values in the R steps.
