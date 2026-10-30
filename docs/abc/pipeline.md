# Pipeline

`sce2g abc run` runs every step for each sample of a config file and sample table.

```bash
sce2g abc run --config config.yaml                 # all samples
sce2g abc run --config config.yaml -b K562         # one sample
sce2g abc run --config config.yaml --steps pairs,links --force
```

Steps (`peaks`, `elements`, `pairs`, `links`, `qc`) skip outputs that already exist; `--force`
recomputes them. A legacy ABC config and biosample table convert with
`sce2g convert-config legacy/config.yaml -o config.yaml`.

## Sample table

Relative paths are read from the table's folder.

| Column | Content |
|---|---|
| `sample` | Name, used for the output folder. |
| `dhs` / `atac` | Accessibility files, comma-separated: BAM, tagAlign, bigWig, or one fragment file (`*fragments*.tsv.gz`, read as in the legacy scATAC-seq conversion). Give exactly one of the two. |
| `h3k27ac` | Optional H3K27ac files. |
| `hic`, `hic_resolution` | Optional `.hic` file, URL or Hi-C cache directory ({doc}`methods`), `5000`. Without them contact is the powerlaw. |
| `tss`, `genes` | Optional promoter regions and gene annotation replacing the defaults. |
| `expression` | Optional expression tables (gene, value; no header), comma-separated. |
| `peaks` | Optional peak file used instead of calling peaks (needed for bigWig inputs): narrowPeak with summits, or BED, whose peak centers are used as summits. |

## Config

All keys are optional except `samples`; relative paths are read from the config's folder.

```yaml
samples: samples.tsv
results_dir: results
threads: 8
reference:                       # replace files of the reference directory
  chrom_sizes: ...
  exclusion_list: ...
  genes: ...                     # gene BED; or instead:
  tss: ...
  gencode: 44                    # GENCODE release, or a GTF path or URL
  gene_types: [protein_coding, lncRNA]
  ubiquitous_genes: ...
  qnorm: ...
  abc_thresholds: ...
peaks:
  pvalue: 0.1
  genome_size: hs
  executable: macs3              # or macs2 for legacy peaks (not for fragment files)
  extend: 250                    # bp around each summit
  n_strongest: 150000
activity:
  use_qnorm: true
  qnorm_method: rank             # or quantile: match the reference by quantile, not rank
contact:
  gamma: 1.024238616787792
  scale: 5.9594510043736655
  pseudocount_distance: 5000
  scale_hic_using_powerlaw: true
  include_chry: false            # score chrY (male samples)
links:
  score_column: abc_score
  threshold: null                # null: recommended threshold for the inputs
  include_self_promoter: true
  only_expressed_genes: false
```

## Gene annotation

By default genes come from the reference directory (see {doc}`/install`): scE2G's GENCODE v43
gene list (`CollapsedGeneBounds.hg38.intGENCODEv43`, 20,531 genes, one Ensembl ID each), the
legacy gene set with GENCODE v43 identifiers.

`gencode` builds the gene and TSS files from a GENCODE basic annotation instead, written once to
`<results_dir>/Reference/`. Each gene of `gene_types` spans its Ensembl canonical transcript (the
MANE Select transcript for protein-coding genes), or its gene record when it has none, and its TSS
is that transcript's first base. Of genes with the same name, a protein-coding gene and a gene off
chrY are kept. GENCODE v44 gives 38,854 genes; of the 20,540 genes shared with the legacy RefSeq list,
11% have the same TSS and 91% a TSS within 1 kb.

The source, its sha256, the gene types and the number of genes are recorded in
`<results_dir>/Reference/<name>.json` and under `config.annotation` in `provenance.json`. From Python: `sce2g.reference.genes_from_gtf` and
`sce2g.reference.tss_regions`.

## Outputs

```
results/<sample>/
  peaks.narrowPeak.gz      peaks within the genome, sorted
  elements.parquet         candidate elements with signal, class and activity
  genes.parquet            genes with gene-body and promoter signal and expression
  pairs.parquet            all element-gene pairs within 5 Mb with distance, contact, ABC score
  tss.parquet              TSS regions, for predictors
  features/                predictor columns (feature store)
  links/abc.tsv.gz         pairs above the threshold
  links/abc.bedpe.gz       the same links for genome browsers
  qc.tsv.gz                peak, element, read and link statistics
  provenance.json          sce2g version, inputs, settings, threshold, chromosome sizes
results/Reference/         gene files built from gencode
```

`pairs.parquet` holds every pair once, expressed or not (`gene_is_expressed`). The folder is a
feature store like those of `sce2g run` ({doc}`/predictors`): predictors and added scores are
computed from it. The legacy
variant-overlap table, gene statistics and BED files are made with `sce2g export` (see
{doc}`/pipeline`), and the QC plots with {func}`sce2g.abc.pl.qc_report`.

## Slurm

Run samples in parallel with a job array:

```bash
#!/bin/bash
#SBATCH -J abc
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --array=1-12%4
#SBATCH -o logs/%x-%A_%a.out
name=$(awk -v n=$((SLURM_ARRAY_TASK_ID + 1)) 'NR == n {print $1}' samples.tsv)
sce2g abc run --config config.yaml -b "$name" --threads "$SLURM_CPUS_PER_TASK"
```
