# Installation

```bash
pixi install            # from a clone: the default environment has scanpy and snapatac2
pip install sce2g       # or with uv; extras: hic, sc (scanpy), train (scikit-learn), plot
```

sce2g calls peaks with MACS3 3.1 (through abc-model). snapatac2 requires `macs3<3.1`, although
it works with 3.1 (`snap.tl.macs3` included). The pixi environment overrides that requirement
(`[pypi-options.dependency-overrides]` in `pixi.toml`). With uv, add the same override:

```toml
[tool.uv]
override-dependencies = ["macs3>=3.1"]
```

pip cannot override it, so snapatac2 and sce2g cannot be installed together with pip.

## Reference files

Reference files and models are not part of the package. sce2g reads them from `$SCE2G_DATA`,
else from `/scratch/$USER/reference/sce2g` when it exists, else from `$XDG_CACHE_HOME/sce2g`
(default `~/.cache/sce2g`):

| File | Content |
|---|---|
| `gene_classes.tsv.gz` | gene classes (ubiquitously expressed genes, promoter class) |
| `gene_names.gencode43.tsv.gz` | GENCODE v43 gene names and Ensembl IDs |
| `models/<name>/` | scE2G models: `model.json`, `feature_table.tsv`, `qnorm_reference.tsv.gz` |

Gene bodies, TSS regions, chromosome sizes and the exclusion list come from abc-model's
reference directory (`$ABCMODEL_DATA`, see abc-model's documentation).
