# Instructions for AI agents

sce2g predicts enhancer-gene links: per cell cluster it builds element-gene pairs (ABC, in
`src/sce2g/abc/`), computes predictor columns (`src/sce2g/predictors/`), and scores them with
logistic-regression models (`src/sce2g/model.py`, `src/sce2g/train.py`).

## Layout

- `src/sce2g/predictors/`: one module per predictor, listed in `MODULES` (contract in
  `predictors/__init__.py`, example in `_template.py`, docs in `docs/predictors.md`).
- `src/sce2g/store.py`: feature store of a cluster (pairs, predictor inputs, cached columns,
  provenance); `add_features` adds precomputed scores.
- `src/sce2g/evaluate.py`: compares feature sets on CRISPR-tested pairs.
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

- Genes are matched by Ensembl ID (`TargetGeneEnsembl_ID`), never by name.
- Intervals are half-open (BED).
- Plain, readable code: functions and arrays; no decorators, registries or abstraction layers
  without a measured speed or memory benefit. Less is more.
- Comments are short and say what the code does; rationale goes in `docs/`.
- Every change comes with a test; results of existing models must not change unless intended
  (run the golden tests).

## Adding a predictor or a score

Use the `add-predictor` skill (`.claude/skills/add-predictor/SKILL.md`): it covers precomputed
scores (no code) and new predictor modules, and the evaluation against the baseline.
