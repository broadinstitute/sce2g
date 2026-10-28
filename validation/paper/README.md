# scE2G paper data

Inputs, processed outputs, models and CRISPR benchmark of the scE2G paper (Sheth, Qiu *et al.*,
bioRxiv 2024.11.23.624931) on Sherlock, for reproducing its results with sce2g. The paper ran
legacy scE2G; files and columns use the legacy names. Paths checked on 2026-10-28.

```bash
DATA=/oak/stanford/groups/engreitz/Projects/scE2G/data
SHETH=/oak/stanford/groups/engreitz/Users/sheth
```

## K562 inputs

`$DATA/K562_260122/{K562_Xu,K562_Wang,K562_IGVF}/`: `atac_fragments.tsv.gz` (with `.tbi`) and
`rna_count_matrix.csv.gz`; K562 Xu has 2.95 GB of fragments and a 0.98 GB RNA matrix.
The legacy cluster tables (`$SHETH/sc-E2G/config/archived/config_cell_clusters_K562*.tsv`) point
to `$DATA/K562_240513/`, which no longer exists.

## Processed K562 run

`$SHETH/scE2G_temp/scE2G/results/2025_0318_5x_K562_fix_gene_matching/`, clusters `K562_Xu_pl`,
`K562_Wang_pl`, `K562_IGVF_pl` and `K562_Xu_megamap` (2025-03-18; configs in
`$SHETH/scE2G_temp/scE2G/config/mine/`). For `K562_Xu_pl`:

| Folder | Files |
|---|---|
| `Peaks/` | MACS2 peaks, candidate regions, counts, `params.txt` |
| `Kendall/` | `Pairs.tsv.gz`, `Pairs.Kendall.tsv.gz`, `atac_matrix.rds` |
| `ARC/` | empty |
| `multiome_powerlaw_v3/`, `scATAC_powerlaw_v3/` | `encode_e2g_predictions.tsv.gz` (genome-wide, with `E2G.Score.cv.qnorm`), thresholded predictions, `EPCrisprBenchmark_ensemble_data_GRCh38.K562_features_NAfilled.tsv.gz`, element and gene lists |

`crispr_benchmarking_performance_summary.tsv` in the run folder gives the AUPRC of each cluster
and model. Other runs of the same period are in the same `results/` folder (e.g.
`2025_0314_new_retrain_multiome_models`, `2025_0318_all_clusters`, `2025_0319_downsample_*`).

## CRISPR benchmark

The paper's K562 numbers come from the CRISPR_comparison pipeline (copy in
`$SHETH/CRISPR_comparison_v3/CRISPR_comparison`), run on the predictions above:
`$DATA/CRISPR_benchmarking/sc.250425_2.K562.Xu.cv` (and the earlier `sc.250407.K562.Xu.cv`).

| Predictor (K562 Xu) | AUPRC | Precision at 70 % recall |
|---|---|---|
| scE2G multiome (`E2G.Score.cv.qnorm`) | 0.626 | 0.55 |
| scE2G ATAC (`E2G.Score.cv.qnorm`) | 0.587 | 0.52 |
| ARC-E2G | 0.564 | 0.49 |
| ABC (scATAC, power law) | 0.492 | 0.44 |
| distance to TSS | 0.440 | 0.32 |

Settings (`config.250407.K562.Xu.cv.yml`): experiment
`EPCrisprBenchmark_ensemble_data_GRCh38.1Mb.tsv.gz`, gene universe `CollapsedGeneBounds.hg38.bed`,
TSS universe `CollapsedGeneBounds.hg38.TSS500bp.bed`, aggregate `max`, fill 0. sce2g training
and evaluation use the intGENCODEv43 TSS annotation instead, so their metrics are not directly
comparable with these.

## Models

`$SHETH/sc-E2G/models/`: v2 and v3 models (`model.pkl`, `cv_models/`, `feature_table.tsv`,
`qnorm_reference.tsv.gz`, threshold marker files). The v3 models are identical to those of legacy
scE2G at `a91b8fe`. `multiome_powerlaw_v3` is dated 2025-03-26, after the predictions above;
whether it is the model that made them is not yet checked.

## Other paper data

- Analyses (downsampling, feature analysis, cell-type-specific predictions, validation cell
  lines, CRISPR comparison, global properties): `$SHETH/scE2G_analysis/`.
- Predictions of the other methods (ArchR, Cicero, DIRECTNET, FigR, SCENIC+, SCENT, Signac,
  SnapATAC, STARE): `$DATA/Genome_wide_1Mb_prediction_250405/<cluster>/`.
- Other inputs: `$DATA/` (10x BMMC, GM12878, Islets, PBMC, ...).
