# Quickstart

## Command line

Describe the samples in a biosample table (the legacy ABC format):

| biosample | DHS | ATAC | H3K27ac | default_accessibility_feature | HiC_file | HiC_type | HiC_resolution | alt_TSS | alt_genes |
|---|---|---|---|---|---|---|---|---|---|
| K562 | dnase.bam | | h3k27ac.bam | DHS | K562.hic | hic | 5000 | | |

and point a config file to it:

```yaml
biosamplesTable: biosamples.tsv
results_dir: results
```

Then run every step:

```bash
sce2g abc run --config config.yaml
```

Predictions are written to `results/<biosample>/Predictions/`. See {doc}`pipeline` for all settings.

## Python

The same steps from Python, on the chr22 example data:

```python
from sce2g import abc, reference

data = abc.datasets.k562_chr22()
ref = reference.load("hg38")
sizes = {"chr22": abc.io.read_chrom_sizes(ref.chrom_sizes)["chr22"]}  # chr22 only

signals = abc.activity.load_signals({"DHS": [data.dhs], "H3K27ac": [data.h3k27ac]})
peaks = abc.peaks.call([data.dhs], "peaks")
regions = abc.regions.candidates(
    peaks, signals["DHS"], sizes, exclusion_list=ref.exclusion_list, include=ref.tss
)

genes = abc.activity.prepare_genes(abc.io.read_genes(ref.genes), sizes)
gene_table = abc.activity.genes(genes, signals, sizes, accessibility="DHS")
elements = abc.activity.enhancers(
    regions, signals, genes, sizes, accessibility="DHS", qnorm=ref.qnorm
)

pred = abc.predict.run(elements, gene_table, accessibility="DHS")
hits = abc.score.filter_predictions(pred, abc.score.default_threshold("DHS", True, "powerlaw"))
```

Add Hi-C contacts with `hic=abc.contact.HiC("K562.hic")` in {func}`sce2g.abc.predict.run`.
For single-cell data see {doc}`single-cell`.
