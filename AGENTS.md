# Instructions for AI agents

sce2g predicts enhancer-gene links: per cell cluster it builds element-gene pairs (ABC, in
`src/sce2g/abc/`), computes predictor columns (`src/sce2g/predictors/`), and scores them with
logistic-regression models (`src/sce2g/model.py`, `src/sce2g/train.py`).

## Layout

- `src/sce2g/predictors/`: one module per predictor, listed in `MODULES` (contract in
  `predictors/__init__.py`, example in `_template.py`, docs in `docs/predictors.md`).
- `src/sce2g/store.py`: feature store of a cluster, which is its results folder (pairs,
  predictor inputs, cached columns, provenance); `add_features` adds precomputed scores.
- `src/sce2g/outputs.py`, `src/sce2g/export.py`: the results folder and tables derived from it.
- `src/sce2g/legacy.py`: legacy column names, and converters for legacy tables, models and
  configs.
- `src/sce2g/evaluate.py`: compares feature sets on CRISPR-tested pairs (`evaluate`,
  `from_stores`) and scores predictions as the scE2G paper's CRISPR benchmark (`crispr_scores`,
  `benchmark`).
- `src/sce2g/abc/`: ABC model (peaks, candidate elements, activity, contact, scores).
- Reference files and models are not in the repository: `sce2g.reference.data_dir()`
  (`$SCE2G_DATA`). Never commit data files.

## Commands

```bash
pixi run test          # unit tests (seconds)
pixi run test-golden   # comparisons with legacy outputs (needs the goldens; minutes)
pixi run lint          # ruff and pre-commit hooks
pixi run docs
```

On a shared cluster run heavy work through the scheduler (e.g. `srun -c 4 --mem=16G`). Do not name
scratch scripts after standard-library modules (`inspect.py`, `io.py`, ...): they shadow them.

## Rules

- Genes are matched by Ensembl ID (`gene_id`), never by name.
- Names are snake_case, one name per quantity in every table (`element_`, `gene_`, `promoter_`
  prefixes, `is_` booleans, `n_` counts); legacy names appear only in `sce2g.legacy` and the
  golden harnesses.
- Intervals are half-open (BED).
- Plain, readable code: functions and arrays; no decorators, registries or abstraction layers
  without a measured speed or memory benefit. Less is more.
- Comments are short and say what the code does; rationale goes in `docs/`.
- Every change comes with a test; results of existing models must not change unless intended
  (run the golden tests).

## Adding a predictor or a score

Use the `add-predictor` skill (`.claude/skills/add-predictor/SKILL.md`): it covers precomputed
scores (no code) and new predictor modules, and the evaluation against the baseline.
