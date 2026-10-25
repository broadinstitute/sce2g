# Installation

```bash
pip install abc-model
```

Python 3.12 or later. MACS3 3.1 is distributed as source on PyPI, so `pip install` needs a C
compiler. The pixi environment of this repository includes the compilers (`c-compiler`,
`cxx-compiler`); in a conda environment, install those packages first.

Optional extras:

| Extra | Adds |
|---|---|
| `abc-model[hic]` | local `.hic` files (hictkpy) |
| `abc-model[hic-url]` | `.hic` files streamed over HTTP (hic-straw, built from source) |
| `abc-model[plot]` | QC plots (matplotlib) |
| `abc-model[sc]` | bigWig tracks for single-cell data (figwig) |

hic-straw is also available from bioconda (`hic-straw`); both read the same normalized contacts.

## Reference files

Reference files are not part of the package and are never downloaded by it. They are read from
`$ABCMODEL_DATA`, else from `/scratch/$USER/reference/abcmodel` when it exists, else from
`~/.cache/abcmodel`. A set-up script will follow; until then, copy the files below into that
directory. "Legacy" is the [ABC repository](https://github.com/broadinstitute/ABC-Enhancer-Gene-Prediction)
at commit `92ac503`, "scE2G" the [scE2G repository](https://github.com/EngreitzLab/scE2G) at
commit `b76d206`.

| File | Content | Source |
|---|---|---|
| `hg38/chrom_sizes.tsv` | chromosome sizes | legacy `reference/hg38/GRCh38_EBV.no_alt.chrom.sizes.tsv` |
| `hg38/genes.bed.gz` | gene bodies (BED with Ensembl IDs and gene types) | scE2G `resources/genome_annotations/CollapsedGeneBounds.hg38.intGENCODEv43.bed`, gzipped |
| `hg38/tss500bp.bed.gz` | TSS ± 250 bp | scE2G `resources/genome_annotations/CollapsedGeneBounds.hg38.intGENCODEv43.TSS500bp.bed`, gzipped |
| `hg38/exclusion_list.bed.gz` | regions excluded from candidate elements | legacy `reference/hg38/GRCh38_unified_blacklist.bed`, gzipped |
| `qnorm_K562.tsv` | quantile-normalization reference of element signal | legacy `reference/EnhancersQNormRef.K562.txt` |
| `ubiquitous_genes.txt` | ubiquitously expressed genes | legacy `reference/UbiquitouslyExpressedGenes.txt` |
| `abc_thresholds.tsv` | recommended score thresholds | legacy `reference/abc_thresholds.tsv` |
| `examples/chr22/` | example data of {func}`abcmodel.datasets.k562_chr22` | legacy `example_chr/chr22/` (BAMs, tagAlign and their indexes) |

Each file except the examples can also be given in the config (`ref:`) or as an argument. A file
is only needed when it is used: `qnorm_K562.tsv` not with `use_qnorm: false`, `abc_thresholds.tsv`
not with an explicit threshold.

## Development

The repository uses [pixi](https://pixi.sh):

```bash
pixi install
pixi run test
pixi run lint
pixi run docs
```

`pixi run lint` runs the pre-commit hooks: ruff, formatting, and a 512 KB limit on committed files.
Install the git hook once with `pixi run pre-commit install`. See {doc}`development`.
