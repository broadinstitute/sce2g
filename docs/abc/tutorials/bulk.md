---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Bulk ABC on chr22

This tutorial runs ABC on K562 DNase-seq and H3K27ac ChIP-seq reads from chromosome 22, with the
powerlaw as contact. The example reads and the reference files come from the reference directory
(see {doc}`/install`); genes, promoters and peaks are restricted to chr22 through the chromosome
sizes.

```{code-cell} python
from sce2g import abc, reference

data = abc.datasets.k562_chr22()
ref = reference.load("hg38")
sizes = {"chr22": abc.io.read_chrom_sizes(ref.chrom_sizes)["chr22"]}  # chr22 only
```

## Candidate elements

Peaks are called on the DNase-seq reads, and the 150,000 strongest are resized around their summits.

```{code-cell} python
import tempfile

signals = abc.activity.load_signals({"DHS": [data.dhs], "H3K27ac": [data.h3k27ac]})
with tempfile.TemporaryDirectory() as tmp:
    peaks = abc.peaks.call([data.dhs], tmp)
regions = abc.regions.candidates(peaks, signals["DHS"], sizes, exclusion_list=ref.exclusion_list, include=ref.tss)
regions.head()
```

## Activity

```{code-cell} python
genes = abc.activity.prepare_genes(abc.io.read_genes(ref.genes), sizes)
gene_table = abc.activity.genes(genes, signals, sizes, accessibility="DHS")
elements = abc.activity.enhancers(regions, signals, genes, sizes, accessibility="DHS", qnorm=ref.qnorm)
elements[["chr", "start", "end", "element_class", "element_activity"]].head()
```

## Predictions

```{code-cell} python
pred = abc.predict.run(elements, gene_table, accessibility="DHS")
threshold = abc.score.default_threshold("DHS", h3k27ac=True, contact="powerlaw")
hits = abc.score.filter_predictions(pred, threshold)
print(f"{len(pred):,} pairs scored, {len(hits):,} predicted (threshold {threshold})")
hits.sort_values("abc_score", ascending=False)[["element_id", "gene_name", "distance", "abc_score"]].head(10)
```

Predictions per gene:

```{code-cell} python
distal = hits[hits["element_class"] != "promoter"]
distal.groupby("gene_id").size().describe()
```
