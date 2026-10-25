---
name: add-predictor
description: Add a new score or predictor to sce2g and test whether it improves enhancer-gene predictions. Use when someone asks to "add my score as a predictor", "test this feature in sce2g", or to compare feature sets on CRISPR data.
---

# Add a predictor to sce2g and evaluate it

Read `docs/predictors.md` and `AGENTS.md` first.

## 1. Understand the score

- Load the user's file and find its key: pair (`chr`, `start`, `end`, gene), element (`chr`,
  `start`, `end`) or gene. Genes must be Ensembl IDs without version (`TargetGeneEnsembl_ID`);
  map symbols through the reference gene list (`sce2g.reference.load().genes`, columns `name`
  and `Ensembl_ID`) and report how many could not be mapped.
- Check the coordinates are hg38 and half-open, and report coverage: the fraction of a store's
  pairs (and of CRISPR pairs) the score reaches.
- Decide how overlapping rows combine (`aggregate`: max, mean, sum) and the value for pairs with
  no score (`fill`); ask the user when it is not obvious.

## 2. Add it

- Precomputed scores (a table): no code. Use `Store(path).add_features(table, name,
  aggregate=..., fill=..., source=path)` on each cluster's feature store.
- A score computed from the cluster's inputs (pairs, elements, TSS regions, gene classes, ARC
  table): copy `src/sce2g/predictors/_template.py` to a new module, fill the constants and
  `compute`, list it in `MODULES`, add a small test in `tests/test_predictors.py`, and run
  `pixi run test`. Keep it plain (see AGENTS.md).

If no feature store exists yet, build one with `sce2g run` or
`sce2g.predict.cluster(..., store=path)` on the user's data (on a cluster, through the scheduler;
genome-wide clusters take minutes and about 20 GB).

## 3. Evaluate

Compare the baseline model's features with the baseline plus the new column(s):

```python
from sce2g import evaluate, reference, train
from sce2g.abc import io
from sce2g.store import Store

base = [
    "numTSSEnhGene",
    "normalized_atac_prom",
    "numNearbyEnhancers",
    "is_ubiquitous_uniform",
    "numCandidateEnhGene",
    "ABC.Score",
]  # scATAC model; add ARC.E2G.Score for multiome
table = evaluate.from_stores(
    [Store(p) for p in stores],
    train.read_crispr(crispr_path),
    io.read_genes(reference.load().tss),
    {"baseline": base, "+ new": [*base, *new_columns]},
)
```

The CRISPR benchmark is K562 data: the stores must be K562 (or cells matching the CRISPR data).

## 4. Report

- AUPRC and precision at 70 % recall of each set with 95 % intervals, and the paired differences
  from the baseline with their intervals: an interval that excludes 0 is a real change.
- The new column's coefficient, its coverage, and caveats (one dataset, K562 only, and how the
  score was mapped).
- If the user wants to contribute it: a branch with the module, its test, the `MODULES` line and
  a short entry in `docs/predictors.md` and `docs/changelog.md`, plus the evaluation table.
