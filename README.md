# sce2g

Enhancer-gene predictions from single-cell chromatin accessibility (scATAC-seq) and, for multiome
data, gene expression: a Python rewrite of [scE2G](https://github.com/EngreitzLab/scE2G), including
the [Activity-by-Contact](https://github.com/broadinstitute/ABC-Enhancer-Gene-Prediction) model
(`sce2g.abc`, formerly abc-model).

Each cell cluster gets Activity-by-Contact (ABC) scores, ARC-E2G scores from the correlation of
element accessibility with gene expression, and an E2G score from a logistic-regression model.

## Usage

```bash
sce2g convert-config legacy/config.yaml -o config.yaml   # once, from a legacy scE2G or ABC config
sce2g run --config config.yaml          # config and sample table (docs/quickstart.md)
sce2g predict -f fragments.tsv.gz -r rna.h5ad -n T_cells -o results
sce2g abc run --config config.yaml      # bulk ABC (config and sample table, docs/abc/pipeline.md)
```

Reference files and models live in a local directory (`$SCE2G_DATA`); see `docs/install.md`.

```python
import sce2g.predict

for name, result in sce2g.predict.groups("fragments.tsv.gz", "cell_type", rna=adata):
    result.thresholded["multiome_powerlaw_v3"]
```

Version 0.1 reproduces legacy scE2G (`legacy` branch for 0.1.x fixes), and abc-model 0.1 legacy ABC;
the current version fixes legacy behaviours (see `docs/legacy-differences.md`).

## Development

```bash
pixi install && pixi run pre-commit install
pixi run test && pixi run lint && pixi run docs
```

## Citation

Sheth MU, Qiu WL *et al.* scE2G preprint, bioRxiv 2024.11.23.624931. See `CITATION.cff`.
