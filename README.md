# sce2g

Enhancer-gene predictions from single-cell chromatin accessibility (scATAC-seq) and, for multiome
data, gene expression: a Python rewrite of [scE2G](https://github.com/EngreitzLab/scE2G) built on
[abc-model](https://github.com/broadinstitute/abc-model).

Each cell cluster gets Activity-by-Contact (ABC) scores, ARC-E2G scores from the correlation of
element accessibility with gene expression, and an E2G score from a logistic-regression model.

## Usage

```bash
sce2g run --config config.yaml          # legacy scE2G config and cluster table
sce2g predict -f fragments.tsv.gz -r rna.h5ad -n T_cells -o results
```

```python
import sce2g.predict

for name, result in sce2g.predict.groups("fragments.tsv.gz", "cell_type", rna=adata):
    result.thresholded["multiome_powerlaw_v3"]
```

Version 0.1 reproduces legacy scE2G (`legacy` branch for 0.1.x fixes); see
`docs/legacy-differences.md`.

## Development

```bash
pixi install && pixi run pre-commit install
pixi run test && pixi run lint && pixi run docs
```

## Citation

Sheth MU, Qiu WL *et al.* scE2G preprint, bioRxiv 2024.11.23.624931. See `CITATION.cff`.
