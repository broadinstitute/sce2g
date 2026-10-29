# From legacy scE2G and ABC

What changes when moving from legacy scE2G (commit `b76d206`, with ENCODE_rE2G `5930e746` and
ABC `9574a53`) or the legacy ABC pipeline (commit `92ac503`) to sce2g. Version 0.1 (the `legacy`
branch) reproduces the legacy outputs; this page describes the current version, whose results
and files differ by design.

## At a glance

| | Legacy | sce2g |
|---|---|---|
| Software | Snakemake, R (Signac, Seurat, GenomicRanges), Python, shell tools | one Python package and command line (`sce2g`, `sce2g abc`); no R or Snakemake |
| ABC | separate repository, submodule of ENCODE_rE2G | {mod}`sce2g.abc`, `sce2g abc run` |
| Peaks | MACS2 on tagAlign files | MACS3 3.1, reads passed in memory ({doc}`abc/legacy-differences`) |
| Genes | matched by name in several steps | matched by Ensembl ID (`gene_id`) everywhere; names only shown |
| ABC gene list | RefSeq-based list (some genes share an Ensembl ID) | scE2G's GENCODE v43 list (20,531 genes, unique IDs) |
| Genome | hg38, hg19 | hg38 |
| Bugs | | fixed; listed below |
| Config | legacy `config.yaml` and cluster or biosample table | snake_case config and sample table; `sce2g convert-config` converts legacy ones |
| Outputs | one file per step, many repeating all pairs | one results folder per sample, no repeated tables ({doc}`pipeline`) |
| Column names | mixed (`TargetGene`, `ABC.Score`, `numTSSEnhGene`, ...) | snake_case, one name per quantity (below) |
| Models | pickled scikit-learn models | plain-text coefficients; the v3 models are converted |

## Bug fixes

Each fix is described with the problem, its effect on the example data and the fix in
{doc}`legacy-differences` (scE2G) and {doc}`abc/legacy-differences` (ABC). In short:

- **Expression of the wrong gene in ARC-E2G.** R's partial name matching gave genes without RNA
  data the expression of another gene; 10,660 chr22 pairs of 69 genes, and all 51 multiome links
  of legacy that sce2g does not make.
- **RNA metrics only for genes with a Kendall correlation.** Expressed genes without one got RNA
  metrics of 0 and lost their links to the TPM threshold; the RNA metrics now come from the RNA
  matrix for every gene.
- **Closed-interval overlaps.** Touching intervals counted as overlapping in peak-gene pairing,
  the largest Kendall correlation and the external-feature merge; now half-open.
- **Fragments outside the peak in the ATAC matrix.** Signac queried from the base before the peak.
- **`isSelfGenic` was never true.** Swapped gene coordinates; `is_self_genic` is now true when a
  genic element overlaps its own gene.
- **Missing values in aggregated external features.** R's `mean`/`max` returned `NA` when any
  value was missing; now aggregates of the available values.
- **`ABC.Denominator` was the inverse of the denominator.** `abc_denominator` is now the sum of
  the ABC numerators of the gene (not used by the v3 models); legacy tables lose `ABC.Denominator`
  when renamed, and legacy models using it are not converted.
- **Activity without reads.** Quantile normalization gave elements and promoters without reads
  an activity above 0, and self-promoters scored 1 even without activity; both are now 0. Few
  peaks have no reads (genome-wide K562 scATAC: 1 of 109,401 links changes).
- **ABC steps**: the first ubiquitously expressed gene was dropped, tagAlign and bigWig library
  sizes, `sort -nr` peak ranking, chromosome-end clipping, gene statistics computed on thresholded
  pairs, threshold lookups, and the other fixes in {doc}`abc/legacy-differences`.

## Changed defaults and behaviour

- Peaks are called with MACS3 3.1 instead of MACS2; on the chr22 example this changes most
  candidate elements.
- Models record the predictor parameters they were trained with (`params` in `model.json`), and
  predictions compute the features with them. The v3 models count TSSs from the far edge of the
  element, as legacy (`anchor="far"`).
- RNA matrices are matched to genes by Ensembl ID when they have them, otherwise by name through
  the GENCODE v43 name table.
- `E2G.Score.qnorm.ignoreTPM` is not written: it is `e2g_score_qnorm` before the TPM filter,
  available from {func}`sce2g.model.Model.qnorm`.
- `predict.groups` uses all fragments of a group for ABC; the RNA cells are only used for the
  Kendall correlations.
- Thresholded links are always written as bedpe (`links/<model>.bedpe.gz`); `IGV_dir` and
  `make_IGV_tracks` are gone. Links are named `<gene_name>|<element_id>` in both pipelines
  (legacy scE2G: `<gene>_<element>`, legacy ABC: `<gene>|<chr>:<start>-<end>`).
- `overlapping_promoters` and `overlapping_genes` (legacy `promoterSymbol`, `genicSymbol`) list
  Ensembl IDs, not gene symbols.
- `qc.tsv.gz` columns follow the naming rules: `sample`, `model`, `n_fragments`, `n_cells`,
  `n_umis`, and `n_distal_links`, `n_distal_elements`, `n_distal_genes`,
  `mean_genes_per_distal_element`, `mean_distal_elements_per_gene`, `mean_distal_distance`,
  `mean_distal_element_width` for the links without promoters (legacy `n_enh_gene_links`,
  `n_enh_elements`, `n_genes_with_enh`, `mean_genes_per_enh`, `mean_enh_per_gene`,
  `mean_dist_to_tss`, `mean_enh_width`).

## Files

scE2G, per cluster:

| Legacy | sce2g |
|---|---|
| `Peaks/macs2_peaks.narrowPeak.sorted` | `peaks.narrowPeak.gz` |
| `Peaks/...candidateRegions.bed` | coordinates of `elements.parquet`; `sce2g export ... elements-bed` |
| `Neighborhoods/EnhancerList.txt`, `GeneList.txt` | `elements.parquet`, `genes.parquet` |
| `Predictions/EnhancerPredictionsAllPutative*.tsv.gz` | `pairs.parquet` |
| `Kendall/Pairs.Kendall.tsv.gz` | `kendall.parquet` (RNA metrics in `genes.parquet`) |
| `Kendall/gene_expression_metrics.tsv.gz` | `genes.parquet` |
| `ARC/EnhancerPredictionsAllPutative_ARC.tsv.gz` | `pairs.parquet` and `features/kendall.parquet` and `features/arc_e2g.parquet` (computed from `kendall.parquet`) |
| `genomewide_features.tsv.gz` | `features/`; `sce2g export ... features -m <model>` |
| `<model>/scE2G_predictions.tsv.gz` | `scores/<model>.parquet`; `sce2g export ... predictions -m <model>` |
| `<model>/scE2G_predictions_threshold<t>.tsv.gz` | `links/<model>.tsv.gz` |
| `<model>/..._stats.tsv`, `fragment_count.txt`, `cell_count.txt`, `umi_count.txt` | `qc.tsv.gz` |
| `<model>/scE2G_gene_list.tsv.gz`, `scE2G_element_list.tsv.gz` | `genes.parquet`, `elements.parquet` and `features/` |
| `IGV_dir/.../*.bedpe` | `links/<model>.bedpe.gz` |

ABC, per biosample:

| Legacy | sce2g |
|---|---|
| `Peaks/macs2_peaks.narrowPeak(.sorted)`, `macs2_summits.bed`, `macs2_peaks.xls` | `peaks.narrowPeak.gz` (summits in column 10) |
| `Peaks/...candidateRegions.bed` | coordinates of `elements.parquet` |
| `Neighborhoods/EnhancerList.txt`, `GeneList.txt` | `elements.parquet`, `genes.parquet` |
| `Neighborhoods/*.bed` | `sce2g export ... elements-bed`, `genes-bed` |
| `Predictions/EnhancerPredictionsAllPutative*.tsv.gz` | `pairs.parquet` (`gene_is_expressed` marks the expressed genes) |
| `Predictions/EnhancerPredictionsFull_<label>.tsv`, `EnhancerPredictions_<label>.tsv` | `links/abc.tsv.gz` |
| `Predictions/EnhancerPredictionsFull_<label>.bedpe.gz` | `links/abc.bedpe.gz` |
| `Predictions/GenePredictionStats_<label>.tsv` | `sce2g export ... gene-stats --threshold <t>` |
| `Predictions/...ForVariantOverlap.shrunk150bp.tsv.gz` | `sce2g export ... variant-overlap` |
| `Metrics/QCSummary_<label>.tsv` and per-gene tables | `qc.tsv.gz` |
| `Metrics/QCPlots_<label>.pdf` | {func}`sce2g.abc.pl.qc_report` |
| `parameters.json` | `provenance.json` |

## Columns

Column names are snake_case with one name per quantity in every table: columns about the element,
gene or promoter start with `element_`, `gene_` or `promoter_`, booleans with `is_` and counts
with `n_`. Signal columns are `<entity>_<assay>_<measure>`, e.g. `element_dhs_rpm`,
`gene_atac_rpkm_quantile`, `promoter_h3k27ac_reads` (legacy `DHS.RPM`, `ATAC.RPKM.quantile`,
`...readCount.TSS1Kb`). Per-file signal columns and per-file expression columns are not kept
(the assay columns average the files; reads are summed). {mod}`sce2g.legacy` holds the mapping
below and renames legacy tables ({func}`sce2g.legacy.rename`).

### Pair tables (ABC predictions, features, scE2G predictions)

| Legacy | sce2g |
|---|---|
| `name` | `element_id` |
| `class` | `element_class` |
| `activity_base` | `element_activity` |
| `activity_base_enh` | not kept |
| `activity_base_squared_enh` | not kept |
| `normalized_dhs_enh` | `element_dhs_normalized` |
| `normalized_atac_enh` | `element_atac_normalized` |
| `normalized_h3k27ac_enh` | `element_h3k27ac_normalized` |
| `TargetGene` | `gene_name` |
| `TargetGeneEnsembl_ID` | `gene_id` |
| `TargetGeneTSS` | `gene_tss` |
| `TargetGeneExpression` | `gene_expression` |
| `TargetGeneIsExpressed` | `gene_is_expressed` |
| `TargetGenePromoterActivityQuantile` | `promoter_activity_quantile` |
| `normalized_dhs_prom` | `promoter_dhs_rpkm_quantile` |
| `normalized_atac_prom` | `promoter_atac_rpkm_quantile` |
| `normalized_h3k27ac_prom` | `promoter_h3k27ac_rpkm_quantile` |
| `isSelfPromoter` | `is_self_promoter` |
| `isSelfGenic` | `is_self_genic` |
| `powerlaw_contact` | not kept |
| `powerlaw_contact_reference` | not kept |
| `hic_contact` | `hic_contact` |
| `hic_contact_pl_scaled` | not kept |
| `hic_pseudocount` | not kept |
| `hic_contact_pl_scaled_adj` | `contact` |
| `hic_contact_squared` | not kept |
| `ABC.Score.Numerator` | `abc_numerator` |
| `ABC.Score` | `abc_score` |
| `powerlaw.Score.Numerator` | not kept |
| `powerlaw.Score` | `powerlaw_abc_score` |
| `CellType` | not kept |

### Element table (`EnhancerList.txt`)

| Legacy | sce2g |
|---|---|
| `name` | `element_id` |
| `class` | `element_class` |
| `isPromoterElement` | not kept |
| `isGenicElement` | not kept |
| `isIntergenicElement` | not kept |
| `promoterSymbol` | `overlapping_promoters` |
| `genicSymbol` | `overlapping_genes` |
| `normalized_dhs` | `element_dhs_normalized` |
| `normalized_atac` | `element_atac_normalized` |
| `normalized_h3K27ac` | `element_h3k27ac_normalized` |
| `activity_base` | `element_activity` |
| `activity_base_no_qnorm` | not kept |
| `cellType` | not kept |

### Gene table (`GeneList.txt`)

| Legacy | sce2g |
|---|---|
| `name` | `gene_name` |
| `score` | not kept |
| `Ensembl_ID` | `gene_id` |
| `tss` | `gene_tss` |
| `Expression` | `gene_expression` |
| `Expression.quantile` | `gene_expression_quantile` |
| `is_ue` | `gene_is_ubiquitous` |
| `cellType` | not kept |
| `PromoterActivityQuantile` | `promoter_activity_quantile` |
| `isExpressed` | `gene_is_expressed` |
| `symbol` | not kept |

### scE2G features, scores and other tables

| Legacy | sce2g |
|---|---|
| `numCandidateEnhGene` | `n_elements_between` |
| `numTSSEnhGene` | `n_tss_between` |
| `numNearbyEnhancers` | `n_nearby_elements` |
| `sumNearbyEnhancers` | `nearby_activity` |
| `is_ubiquitous_uniform` | `gene_is_ubiquitous_uniform` |
| `ubiqExpressed` | `gene_is_ubiquitous_uniform` |
| `P2PromoterClass` | `promoter_is_p2` |
| `ABC.Numerator` | `abc_numerator` |
| `ABC.Denominator` | not kept (1 / `abc_denominator`) |
| `normalizedATAC_prom` | `promoter_atac_rpkm_quantile` |
| `normalizedATAC_enh` | `element_atac_normalized` |
| `contactFrequency` | `contact` |
| `Kendall` | `kendall` |
| `ARC.E2G.Score` | `arc_e2g_score` |
| `RNA_meanLogNorm` | `rna_mean_log_norm` |
| `mean_log_normalized_rna` | `rna_mean_log_norm` |
| `RNA_pseudobulkTPM` | `rna_tpm` |
| `RnaPseudobulkTPM` | `rna_tpm` |
| `RNA_percentCellsDetected` | `rna_pct_cells` |
| `RnaDetectedPercent` | `rna_pct_cells` |
| `E2G.Score` | `e2g_score` |
| `E2G.Score.qnorm` | `e2g_score_qnorm` |
| `E2G.Score.qnorm.ignoreTPM` | not kept |
| `E2G.Score.cv` | `e2g_score_cv` |
| `E2G.Score.cv.qnorm` | `e2g_score_cv_qnorm` |
| `E2G.Score.cv.qnorm.ignoreTPM` | not kept |
| `PeakName` | `peak_id` |
| `PairName` | not kept |
| `in_RNA_matrix` | `gene_is_in_rna` |
| `removed_by_TPM` | not kept |
| `removed_by_promoter_activity` | not kept |
| `considered_for_predictions` | not kept |
| `geneIsExpressed` | `gene_is_expressed` |
| `geneFailed` | `gene_is_unscored` |
| `nEnhancersConsidered` | `n_elements` |
| `nDistalEnhancersPredicted` | `n_distal_links` |

### Gene classes and quantile-normalization reference

| Legacy | sce2g |
|---|---|
| `TargetGene` | `gene_name` |
| `gene_chr` | `chr` |
| `gene_tss500bp` | not kept |
| `enh_class` | `element_class` |
| `DHS.RPM` | `dhs_rpm` |
| `ATAC.RPM` | `atac_rpm` |
| `H3K27ac.RPM` | `h3k27ac_rpm` |
| `gene_ref_name` | `gene_name` |
| `Ensembl_ID` | `gene_id` |

## Config

`sce2g convert-config legacy/config.yaml [--root DIR] -o config.yaml` writes the new config and
`samples.tsv` with absolute paths; legacy model directories and quantile-normalization references
it points to are converted next to them.

scE2G:

| Legacy | sce2g |
|---|---|
| `cell_clusters` | `samples` |
| `results_dir`, `threads` | same |
| `max_cell_count` | `max_cells` |
| `RNA_matrix_filtered` | `rna_filtered` |
| `final_score_col` | `score_column` |
| `genes`, `gene_TSS500`, `gene_annotations` | `reference: genes, tss, gtf` |
| `IGV_dir`, `make_IGV_tracks`, `encode_re2g_dir`, `model_dir`, `benchmark_performance`, `fragments_preprocessed`, `max_memory_allocation_mb`, `reference_features`, `crispr_dataset`, `qc_reference` | not used |
| cluster table: `cluster`, `atac_frag_file`, `rna_matrix_file`, `HiC_file`, `HiC_resolution`, `alt_TSS`, `alt_genes`, `model_dir` | `sample`, `fragments`, `rna`, `hic`, `hic_resolution`, `tss`, `genes`, `models` |

ABC:

| Legacy | sce2g |
|---|---|
| `biosamplesTable` | `samples` |
| `ref: chrom_sizes, regions_exclusion_list/regions_blocklist, genes, genome_tss, gencode, gene_types, ubiquitous_genes, qnorm, abc_thresholds` | `reference: chrom_sizes, exclusion_list, genes, tss, gencode, gene_types, ubiquitous_genes, qnorm, abc_thresholds` |
| `params_macs: pval, genome_size, executable, threads` | `peaks: pvalue, genome_size, executable`; `threads` |
| `params_candidate: peakExtendFromSummit, nStrongestPeaks` | `peaks: extend, n_strongest` |
| `params_neighborhoods: use_qnorm` | `activity: use_qnorm` |
| `params_predict: hic_gamma, hic_scale, hic_pseudocount_distance, include_chrY, flags` | `contact: gamma, scale, pseudocount_distance, include_chry, scale_hic_using_powerlaw` |
| `params_filter_predictions` | `links` |
| `genome`, `parquet` | not used (hg38 only; Parquet always) |
| biosample table: `biosample`, `DHS`, `ATAC`, `H3K27ac`, `HiC_file`, `HiC_resolution`, `alt_TSS`, `alt_genes`, `expression`, `peaks` | `sample`, `dhs`, `atac`, `h3k27ac`, `hic`, `hic_resolution`, `tss`, `genes`, `expression`, `peaks` (`default_accessibility_feature` and `HiC_type` are implied) |

## Models

The four v3 models are provided with sce2g names (`feature_table.tsv` columns `feature`, `input`,
`second_input`, `aggregate`, `fill`, `label`). Other legacy model directories convert with
{func}`sce2g.legacy.convert_model`, or through `sce2g convert-config` (reading the legacy pickles
needs scikit-learn, `pip install sce2g[train]`).
