---
name: add-predictor
description: Add a new score or predictor to sce2g and test whether it improves enhancer-gene predictions. Use when someone asks to "add my score as a predictor", "test this feature in sce2g", or to compare feature sets on CRISPR data.
---

# Add a predictor to sce2g and evaluate it

Read `docs/predictors.md` and `AGENTS.md` first.

## 1. Understand the score

- Load the user's file and find its key: pair (`chr`, `start`, `end`, gene), element (`chr`,
  `start`, `end`) or gene. Genes must be Ensembl IDs without version (`gene_id`).
  Map symbols through the reference gene list:
  `genes = sce2g.abc.io.read_genes(sce2g.reference.load().genes)` (columns `gene_name`, `gene_id`),
  and report how many symbols could not be mapped.
- For gene-keyed tables, keep only `gene_id` and the value columns (drop the symbol
  column) and one row per gene (deduplicate after mapping). For pair and element tables, check
  the coordinates are hg38 and half-open (BED); this check does not apply to gene tables.
- Check whether sce2g can already compute the score: compare it with what the reference and the
  store have, e.g. gene length (`end - start` of the gene list), `distance`, `n_tss_between`,
  `abc_score` (Spearman correlation on shared pairs or genes). Report a near-perfect match.
- Report coverage at three levels: the fraction of the store's pairs with a value; the fraction of
  CRISPR rows whose gene has a value (`sce2g.train.with_gene_ids(crispr, genes)` maps the CRISPR
  genes to IDs); and the number of CRISPR pairs that end up in the evaluation (those overlapping
  the store's pairs, the same for every feature set).
- Decide how overlapping rows combine (`aggregate`: max, mean, sum; irrelevant for gene keys) and
  the value for pairs with no score (`fill`). Models fit `log(|x| + 0.01)`, so a fill of 0 is
  extreme for positive scores such as lengths. Ask the user when it is not obvious; when you cannot
  ask, use `max` for pair and element tables and the median of the score as fill, and say so in
  the report.

## 2. Add it

- Precomputed scores (a table): no code. Use `Store(path).add_features(table, name,
  aggregate=..., fill=..., source=path)` on each cluster's feature store (its results folder). This writes into the
  store (a parquet file and a provenance entry); a table with the same name is replaced, and
  `store.remove_features(name)` removes it. Tell the user what was written.
- A score computed from the cluster's inputs (pairs, elements, TSS regions, genes, Kendall correlations): copy `src/sce2g/predictors/_template.py` to a new module, fill the constants and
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
    "n_tss_between",
    "promoter_atac_rpkm_quantile",
    "n_nearby_elements",
    "gene_is_ubiquitous_uniform",
    "n_elements_between",
    "abc_score",
]  # scATAC model; add arc_e2g_score for multiome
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
- The new column's coefficient (on `log(|x| + 0.01)`, so it describes the effect of a fold
  change), its coverage, and caveats (one dataset, K562 only, how the score was mapped, and the
  fill and aggregation used).
- If the user wants to contribute it: a branch with the module, its test, the `MODULES` line and
  a short entry in `docs/predictors.md` and `docs/changelog.md`, plus the evaluation table.
