# scE2G paper data

Inputs, processed outputs, models and CRISPR benchmark of the scE2G paper (Sheth, Qiu *et al.*,
bioRxiv 2024.11.23.624931; published in Nature Genetics, doi 10.1038/s41588-026-02695-8) on
Sherlock, for reproducing its results with sce2g (plan in `PLAN.md` at the repository root). The
paper ran legacy scE2G; files and columns use the legacy names. Paths checked on 2026-10-28.

```bash
DATA=/oak/stanford/groups/engreitz/Projects/scE2G/data
SHETH=/oak/stanford/groups/engreitz/Users/sheth
RUN=$SHETH/scE2G_temp/scE2G/results/2025_0318_5x_K562_fix_gene_matching
```

## K562 inputs

`$DATA/K562_260122/{K562_Xu,K562_Wang,K562_IGVF}/`: `atac_fragments.tsv.gz` (with `.tbi`) and
`rna_count_matrix.csv.gz`. The RNA matrices are plain-text CSV despite the `.gz` name.

| Dataset | RNA cells | Fragment barcodes | Fragments | UMIs |
|---|---|---|---|---|
| K562_Xu | 7,821 | 7,821 | 260,716,465 | 140,474,092 |
| K562_Wang | 4,574 | 4,574 | 92,525,032 | 75,562,035 |
| K562_IGVF | 4,459 | 8,882 | 85,967,339 | 43,302,156 |

These are the inputs of the paper run: the counts equal its `qc_plots/all_qc_stats.tsv`, whose
`cell_count` is the number of fragment barcodes (checked 2026-10-29). In K562_IGVF the fragments
of each pool were apparently filtered with the cell barcodes of both pools, hence 8,882 barcodes
for 4,459 cells; the run, like sce2g, used all fragments for peaks and activity and the RNA cells
for Kendall. The legacy cluster tables (`$SHETH/sc-E2G/config/archived/config_cell_clusters_K562*.tsv`)
point to `$DATA/K562_240513/`, which no longer exists.

## Processed K562 run

`$RUN` (2025-03-18), clusters `K562_Xu_pl`, `K562_Wang_pl`, `K562_IGVF_pl` and `K562_Xu_megamap`.
These are the K562 predictions of the paper. For `K562_Xu_pl`:

| Folder | Files |
|---|---|
| `Peaks/` | MACS2 peaks, candidate regions, counts, `params.txt` |
| `Kendall/` | `Pairs.tsv.gz`, `Pairs.Kendall.tsv.gz`, `atac_matrix.rds` |
| `ARC/` | empty |
| `multiome_powerlaw_v3/`, `scATAC_powerlaw_v3/` | `encode_e2g_predictions.tsv.gz` (genome-wide, 11.4 million pairs, with `E2G.Score.cv.qnorm`), thresholded predictions, `EPCrisprBenchmark_ensemble_data_GRCh38.K562_features_NAfilled.tsv.gz`, element and gene lists |

The ABC intermediates (tagAlign, candidate element and gene lists, ABC predictions) were not kept.
`K562_Xu_megamap` of this run used the power-law models; the megamap predictions are in
`$SHETH/scE2G_temp/scE2G/results/2025_0411_K562_megamap`. `qc_plots/all_qc_stats.tsv` has the
fragment, cell and UMI counts of each cluster.

Code: scE2G branch `fix_gene_mapping` (merge `0545893`, 2025-03-18) with ENCODE_rE2G `64dcb0c`,
in `$SHETH/scE2G_temp/scE2G`. sce2g reproduces scE2G `b76d206` with ENCODE_rE2G `5930e74`, 33
ENCODE_rE2G commits later. The run's config was not kept; the cluster tables in
`$SHETH/scE2G_temp/scE2G/config/mine/` were edited after the run.

## CRISPR benchmark

The paper's K562 numbers come from the CRISPR_comparison pipeline (copy in
`$SHETH/CRISPR_comparison_v3/CRISPR_comparison`), run on another cluster on the predictions above:
`$DATA/CRISPR_benchmarking/sc.250425_2.K562.Xu.cv`. 9,686 CRISPR pairs, 461 positive.

| Predictor (K562 Xu) | AUPRC | Precision at 70 % recall |
|---|---|---|
| scE2G multiome (`E2G.Score.cv.qnorm`) | 0.6255 | 0.550 |
| scE2G ATAC (`E2G.Score.cv.qnorm`) | 0.5870 | 0.518 |
| ARC-E2G | 0.5642 | 0.490 |
| ABC (scATAC, power law) | 0.4923 | 0.439 |
| distance to TSS | 0.4400 | 0.315 |

The experiment file was `EPCrisprBenchmark_ensemble_data_GRCh38.intGENCODEv43.1Mb.tsv.gz` (9,781
rows, intGENCODEv43 genes, as sce2g). It and the run's config are not on Sherlock; the merged
pairs are in `expt_pred_merged_annot.txt.gz` of the run folder. Aggregate `max`, fill 0
(`sc.250407.K562.Xu.cv/pred_config.250407.K562.cv.txt`). The earlier `sc.250407.K562.Xu.cv`
(0.619, 0.581) used `EPCrisprBenchmark_ensemble_data_GRCh38.1Mb.tsv.gz` and the hg38 genes.

## Models

`$SHETH/sc-E2G/models/`: v3 models (`model.pkl`, `cv_models/`, `feature_table.tsv`,
`qnorm_reference.tsv.gz`, threshold marker files); the v2 folders hold only quantile references.
`multiome_powerlaw_v3/model.pkl` (md5 `2a1c1884`) is the model trained on 2025-03-15
(`results/2025_0314_new_retrain_multiome_models`) that made the predictions above; the copies of
legacy scE2G (`a91b8fe`) are identical. `multiome_megamap_v3` has threshold 0.177 here and 0.173
in `scE2G_temp` and scE2G `a91b8fe` (used by the 2025-04-11 megamap run). All v3 models were
trained on `EPCrisprBenchmark_ensemble_data_GRCh38.intGENCODEv43.tsv.gz` (10,356 pairs, 471
positive).

## Copy

`fetch.sh` copies these folders from Sherlock's data-transfer node to `$DEST` (default
`/scratch/$USER/sce2g/sherlock`), under their paths relative to `/oak/stanford/groups/engreitz`,
through one shared SSH connection (one Duo prompt; the command is in the script):
`sbatch validation/paper/fetch.sh k562 code k562_other training validation downsampling analyses clusters`.
Rerunning it copies only what changed. All groups take 397 GB (2026-10-29). Not copied: the
genome-wide tables of the downsampling runs (288 GB) and of `2025_0318_all_clusters` (110 GB), the
CAD and MI/HF analyses (680 GB), the ENCODE 10x run (164 GB, its inputs are gone),
and other runs and analyses (`2025_0209_all_clusters` 111 GB, `2025_0321_Stitziel_HF` 51 GB,
`2026_0210_WTC11_EC` 31 GB, the stability analysis 18 GB, small tests).

## Other paper data

- Analyses (downsampling, feature analysis, cell-type-specific predictions, validation cell
  lines, CRISPR comparison, global properties): `$SHETH/scE2G_analysis/`.
- Predictions of the other methods (ArchR, Cicero, DIRECTNET, FigR, SCENIC+, SCENT, Signac,
  SnapATAC, STARE): `$DATA/Genome_wide_1Mb_prediction_250405/<cluster>/`.
- Other inputs: `$DATA/` (10x BMMC, GM12878, Islets, PBMC, ...).
- The bioRxiv v1 numbers (2024) came from v2 models whose K562 predictions are not on Sherlock.
