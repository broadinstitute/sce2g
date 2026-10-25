# Pipeline

`abc-model run` runs every step for each biosample. It reads the config and biosample table of
the legacy ABC pipeline and writes the same files.

```bash
abc-model run --config config.yaml                 # all biosamples
abc-model run --config config.yaml -b K562         # one biosample
abc-model run --config config.yaml --steps predictions,filter --force
```

Steps skip outputs that already exist; `--force` recomputes them.

## Biosample table

| Column | Content |
|---|---|
| `biosample` | Name, used for the output directory and the `CellType` column. |
| `DHS` / `ATAC` | Accessibility files, comma-separated: BAM, tagAlign, bigWig, or one fragment file (`*fragments*.tsv.gz`, read as in the legacy scATAC-seq conversion). Give exactly one of the two. |
| `H3K27ac` | Optional H3K27ac files. |
| `default_accessibility_feature` | `DHS` or `ATAC`, matching the column used. |
| `HiC_file`, `HiC_type`, `HiC_resolution` | Optional `.hic` file or URL, `hic`, `5000`. Without them contact is the powerlaw. |
| `alt_TSS`, `alt_genes` | Optional promoter regions and gene annotation replacing the defaults. |
| `expression` | Optional expression tables (gene, value; no header), comma-separated. |
| `peaks` | Optional peak file used instead of calling peaks (needed for bigWig inputs): narrowPeak with summits, or BED, whose peak centers are used as summits. |

## Config

All keys are optional except `biosamplesTable`.

```yaml
biosamplesTable: biosamples.tsv
results_dir: results
genome: hg38                     # the only supported build
parquet: false                   # also write all pairs to EnhancerPredictionsAllPutative.parquet (read by the filter step)

ref:                             # replace files of the reference directory
  chrom_sizes: ...
  regions_exclusion_list: ...     # legacy key regions_blocklist also accepted
  genes: ...                     # gene BED; or instead:
  genome_tss: ...
  gencode: 44                    # GENCODE release, or a GTF path or URL
  gene_types: [protein_coding, lncRNA]
  ubiquitous_genes: ...
  qnorm: ...
  abc_thresholds: ...

params_macs:
  pval: 0.1
  genome_size: hs
  threads: 8
  executable: macs3              # or macs2 for legacy peaks (not for fragment files)

params_candidate:
  peakExtendFromSummit: 250
  nStrongestPeaks: 150000

params_neighborhoods:
  use_qnorm: true

params_predict:
  flags: "--scale_hic_using_powerlaw"
  hic_gamma: 1.024238616787792
  hic_scale: 5.9594510043736655
  hic_pseudocount_distance: 5000
  include_chrY: false            # score chrY (male samples)

params_filter_predictions:
  score_column: ABC.Score
  threshold: null                # null: recommended threshold for the inputs
  include_self_promoter: true
  only_expressed_genes: false
```

## Gene annotation

By default genes come from the reference directory (see {doc}`install`): scE2G's GENCODE v43
gene list (`CollapsedGeneBounds.hg38.intGENCODEv43`, 20,531 genes, one Ensembl ID each), the
legacy gene set with GENCODE v43 identifiers.

`gencode` builds the gene and TSS files from a GENCODE basic annotation instead, written once to
`<results_dir>/Reference/`. Each gene of `gene_types` spans its Ensembl canonical transcript (the
MANE Select transcript for protein-coding genes), or its gene record when it has none, and its TSS
is that transcript's first base. Of genes with the same name, a protein-coding gene and a gene off
chrY are kept. GENCODE v44 gives 38,854 genes; of the 20,540 genes shared with the legacy RefSeq list,
11% have the same TSS and 91% a TSS within 1 kb.

The source, its sha256, the gene types and the number of genes are recorded under `annotation` in
`parameters.json`. From Python: `abcmodel.reference.genes_from_gtf` and
`abcmodel.reference.tss_regions`.

## Outputs

```
results/<biosample>/
  Peaks/          macs2_peaks.narrowPeak(.sorted)
                  macs2_summits.bed, macs2_peaks.xls                 MACS files (BAM, tagAlign inputs)
                  macs2_peaks.narrowPeak.sorted.candidateRegions.bed
  Neighborhoods/  EnhancerList.txt/.bed, GeneList.txt/.bed, GeneList.TSS1kb.bed
  Predictions/    EnhancerPredictionsAllPutative.tsv.gz              all pairs, expressed genes
                  EnhancerPredictionsAllPutativeNonExpressedGenes.tsv.gz
                  EnhancerPredictionsAllPutative.parquet             all pairs (parquet: true)
                  EnhancerPredictionsFull_<label>.tsv                thresholded pairs
                  EnhancerPredictions_<label>.tsv                    thresholded, main columns
                  EnhancerPredictionsFull_<label>.bedpe.gz
                  GenePredictionStats_<label>.tsv
                  EnhancerPredictionsAllPutative.ForVariantOverlap.shrunk150bp.tsv.gz
  Metrics/        QCSummary_<label>.tsv, QCPlots_<label>.pdf (with matplotlib)
                  EnhancerPerGene.tsv, GenesPerEnhancer.tsv, EnhancerGenePairsPerChrom.txt
  parameters.json
results/Reference/                                                   gene files built from gencode
```

`<label>` is `threshold<value>`, then `_` and the flags joined by `__`: `self_promoter`
(`include_self_promoter: true`) and `only_expr_genes` (`only_expressed_genes: true`). For example
`threshold0.02`, `threshold0.02_self_promoter` or `threshold0.02_self_promoter__only_expr_genes`.

## Slurm

Run biosamples in parallel with a job array:

```bash
#!/bin/bash
#SBATCH -J abc
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --array=1-12%4
#SBATCH -o logs/%x-%A_%a.out
name=$(awk -v n=$((SLURM_ARRAY_TASK_ID + 1)) 'NR == n {print $1}' biosamples.tsv)
abc-model run --config config.yaml -b "$name" --threads "$SLURM_CPUS_PER_TASK"
```
