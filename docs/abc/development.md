# Development

The repository uses [pixi](https://pixi.sh) for environments.

Environments: `default` (Python 3.12), `pandas2` (pandas 2.2) and `py313` (Python 3.13). All
read local `.hic` files with hictkpy; `default` and `pandas2` also have hic-straw for URLs, which
has no Python 3.13 build.

```bash
pixi install
pixi run pre-commit install   # once
pixi run lint                 # ruff, formatting, 512 KB file limit
pixi run test                 # unit tests and legacy comparisons on tests/data/mini
pixi run docs                 # build the documentation
```

## Comparison with the legacy pipeline

`validation/` holds a separate pixi environment with the pinned versions of the legacy pipeline and
the scripts that run it on the chr22 example data:

```bash
cd validation
sbatch make_goldens.sbatch    # legacy outputs in /scratch/$USER/abc-model/golden/92ac503
```

Then compare `abc-model` against them:

```bash
pixi run test-golden
pixi run python -m tests.golden.check c_dhs_k27             # per-file report
pixi run python -m tests.golden.check c_dhs_k27 --no-shims  # without legacy behaviours
```

`tests/golden/legacy.py` re-creates the legacy behaviours listed in {doc}`legacy-differences`,
so with these shims every output must be identical.

## Release

Versions come from git tags (`hatch-vcs`). Tagging `vX.Y.Z` on GitHub builds the sdist and wheel
(`.github/workflows/release.yml`); they are published to PyPI through trusted publishing only when
the repository variable `PUBLISH_TO_PYPI` is `true`.

The `legacy` branch holds the 0.1 series, which reproduces the legacy pipeline (commit `92ac503`);
fixes for it are tagged `v0.1.x` from that branch.
