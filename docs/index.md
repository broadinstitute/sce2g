# sce2g

`sce2g` predicts enhancer-gene links for each cell cluster of a single-cell ATAC-seq or multiome
experiment. It is a Python rewrite of [scE2G](https://github.com/EngreitzLab/scE2G) and includes the
Activity-by-Contact model ({doc}`abc/index`, formerly the separate package abc-model). Version 0.1
reproduces the legacy outputs; later versions fix legacy behaviours (see {doc}`legacy-differences`).

```{toctree}
:maxdepth: 2
:caption: Guide

install
quickstart
pipeline
training
predictors
methods
from-legacy
legacy-differences
performance
abc/index
```

```{toctree}
:maxdepth: 2
:caption: Reference

api
changelog
```
