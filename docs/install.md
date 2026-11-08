# Installation

```bash
pixi install            # from a clone: the default environment has scanpy and snapatac2
pip install sce2g       # or with uv; extras: hic, hic-url, sc, train, plot
```

Python 3.12 or later. MACS3 3.1 is distributed as source on PyPI, so `pip install` needs a C
compiler; the pixi environment includes the compilers.

| Extra | Adds |
|---|---|
| `sce2g[hic]` | local `.hic` files (hictkpy) |
| `sce2g[hic-url]` | `.hic` files streamed over HTTP (hic-straw, built from source) |
| `sce2g[sc]` | scanpy, and bigWig tracks for single-cell data (figwig) |
| `sce2g[train]` | metrics for model training (scikit-learn) |
| `sce2g[plot]` | QC plots (matplotlib) |

sce2g calls peaks with MACS3 3.1. snapatac2 requires `macs3<3.1`, although it works with 3.1
(`snap.tl.macs3` included). The pixi environment overrides that requirement
(`[pypi-options.dependency-overrides]` in `pixi.toml`). With uv, add the same override:

```toml
[tool.uv]
override-dependencies = ["macs3>=3.1"]
```

pip cannot override it, so snapatac2 and sce2g cannot be installed together with pip.

## Reference files

Reference files and models are not part of the package and are not downloaded by it, except a
GENCODE release given to `sce2g abc run` (`reference: gencode`), which is downloaded once into
`downloads/` of the reference directory. They are
read from `$SCE2G_DATA`, else from `/scratch/$USER/reference/sce2g` when it exists, else from
`$XDG_CACHE_HOME/sce2g` (default `~/.cache/sce2g`). A set-up script will follow; until then, copy
the files below into that directory. "Legacy" is the
[ABC repository](https://github.com/broadinstitute/ABC-Enhancer-Gene-Prediction) at commit
`92ac503`, "scE2G" the [scE2G repository](https://github.com/EngreitzLab/scE2G) at commit
`b76d206`.

| File | Content | Source |
|---|---|---|
| `hg38/chrom_sizes.tsv` | chromosome sizes | legacy `reference/hg38/GRCh38_EBV.no_alt.chrom.sizes.tsv` |
| `hg38/genes.bed.gz` | gene bodies (BED with Ensembl IDs and gene types) | scE2G `resources/genome_annotations/CollapsedGeneBounds.hg38.intGENCODEv43.bed`, gzipped |
| `hg38/tss500bp.bed.gz` | TSS ± 250 bp | scE2G `resources/genome_annotations/CollapsedGeneBounds.hg38.intGENCODEv43.TSS500bp.bed`, gzipped |
| `hg38/exclusion_list.bed.gz` | regions excluded from candidate elements | legacy `reference/hg38/GRCh38_unified_blacklist.bed`, gzipped |
| `hg38/genome.fa` | genome sequence with its index `genome.fa.fai` (`samtools faidx`), for the `ctcf_motif` predictor | the GRCh38 no-alt analysis set of the IGVF portal (`IGVFFI0653VCGH.fasta.gz`), decompressed |
| `qnorm_K562.tsv` | quantile-normalization reference of element signal | legacy `reference/EnhancersQNormRef.K562.txt` |
| `ubiquitous_genes.txt` | ubiquitously expressed genes | legacy `reference/UbiquitouslyExpressedGenes.txt` |
| `abc_thresholds.tsv` | recommended score thresholds | legacy `reference/abc_thresholds.tsv` |
| `examples/chr22/` | example data of {func}`sce2g.abc.datasets.k562_chr22` | legacy `example_chr/chr22/` (BAMs, tagAlign and their indexes) |
| `gene_classes.tsv.gz` | gene classes (ubiquitously expressed genes, promoter class) by `gene_id` | scE2G ENCODE_rE2G `resources/external_features/gene_promoter_class_RefSeqCurated.170308.bed.CollapsedGeneBounds.hg38.TSS500bp.tsv`, with the IDs of `hg38/genes.bed.gz` |
| `gene_names.gencode43.tsv.gz` | GENCODE v43 gene names and Ensembl IDs | built from the GENCODE v43 GTF (`gene_name`, `gene_id` without version) |
| `models/<name>/` | E2G models: `model.json`, `feature_table.tsv`, `qnorm_reference.tsv.gz` | scE2G `models/` (coefficients exported from the pickled models) |

`qnorm_K562.tsv`, `gene_classes.tsv.gz`, `gene_names.gencode43.tsv.gz` and the models use
sce2g column names; the legacy files convert with {func}`sce2g.legacy.convert_table` (tables
`qnorm`, `gene_classes`, `gene_names`; gene classes also take the gene table, for their IDs) and
{func}`sce2g.legacy.convert_model`.

Each file except the examples and models can also be given in the config or as an argument. A
file is only needed when it is used: `qnorm_K562.tsv` not with `use_qnorm: false` (or
`qnorm_method: null` in `sce2g run`), `abc_thresholds.tsv` not with an explicit threshold.

## Development

The repository uses [pixi](https://pixi.sh):

```bash
pixi install
pixi run test           # unit tests
pixi run test-golden    # comparisons with legacy ABC and scE2G outputs (needs the goldens)
pixi run lint
pixi run docs
```

`pixi run lint` runs the pre-commit hooks: ruff, formatting, and a 512 KB limit on committed files.
Install the git hook once with `pixi run pre-commit install`. See {doc}`abc/development`.
