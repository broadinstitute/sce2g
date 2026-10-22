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
| `abc-model[sc]` | AnnData and bigWig tracks for single-cell data (anndata, figwig) |

hic-straw is also available from bioconda (`hic-straw`); both read the same normalized contacts.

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
