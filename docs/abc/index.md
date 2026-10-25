# abc-model

The Activity-by-Contact (ABC) model predicts which enhancers regulate which genes in a given cell type.
For an element $E$ and a gene $G$ within 5 Mb:

$$
\mathrm{ABC}(E, G) = \frac{A_E \, C_{E,G}}{\sum_{e} A_e \, C_{e,G}}
$$

where $A$ is the activity of an element (chromatin accessibility and H3K27ac) and $C$ is its contact
frequency with the gene promoter (Hi-C or a powerlaw of distance).

`abc-model` is a Python rewrite of the [ABC pipeline](https://github.com/broadinstitute/ABC-Enhancer-Gene-Prediction).
It runs from the command line or from a notebook, alongside scanpy and SnapATAC2. Version 0.1 (the
`legacy` branch) reproduces the legacy outputs (see {doc}`legacy-differences`); later versions have
breaking changes and their results differ (see {doc}`changelog`).

```{toctree}
:maxdepth: 2
:caption: Usage

install
quickstart
pipeline
single-cell
tutorials/bulk
methods
conventions
```

```{toctree}
:maxdepth: 2
:caption: Reference

api
legacy-differences
performance
development
changelog
```

## Citation

Fulco CP *et al.* Activity-by-contact model of enhancer–promoter regulation from thousands of CRISPR perturbations.
*Nat. Genet.* 51, 1664–1669 (2019). [doi:10.1038/s41588-019-0538-0](https://doi.org/10.1038/s41588-019-0538-0)

Nasser J *et al.* Genome-wide enhancer maps link risk variants to disease genes. *Nature* 593, 238–243 (2021).
[doi:10.1038/s41586-021-03446-x](https://doi.org/10.1038/s41586-021-03446-x)

Gschwind AR *et al.* An encyclopedia of enhancer-gene regulatory interactions in the human genome. *bioRxiv* (2023).
[doi:10.1101/2023.11.09.563812](https://doi.org/10.1101/2023.11.09.563812)
