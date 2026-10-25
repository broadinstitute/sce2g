# Predictors

A predictor computes one or more feature columns for every element-gene pair of a cluster. The
E2G models are logistic regressions over such columns, and new predictors can be added and tested
against the existing models in a few lines.

## The predictors

| Module | Columns |
|---|---|
| `abc_scores` | `ABC.Score`, `powerlaw.Score`, contacts, `distance`, element and promoter activity |
| `num_tss_enh_gene` | `numTSSEnhGene`: TSS regions between element and gene (parameter `anchor`) |
| `num_candidate_enh_gene` | `numCandidateEnhGene`: candidate elements between element and gene |
| `nearby_elements` | `numNearbyEnhancers`, `sumNearbyEnhancers`: elements within 5 kb (parameter `distance`) |
| `gene_classes` | `is_ubiquitous_uniform`, `P2PromoterClass` |
| `expression` | RNA metrics of the gene (multiome) |
| `arc_e2g` | `Kendall`, `ARC.E2G.Score` (multiome) |

`sce2g.predictors.REGISTRY` maps each column to its module.

## Write a predictor

A predictor is a module in `src/sce2g/predictors/`. Copy `_template.py`:

```python
COLUMNS = ("my_score",)  # columns it computes (unique names)
NEEDS = ("pairs",)  # Inputs fields it reads
VERSION = 1  # increase when results change
AGGREGATE = {"my_score": "max"}  # combining several pairs that overlap one CRISPR element
FILL = {"my_score": 0}  # value for pairs without one
PARAMS = {}  # parameters and defaults


def compute(inputs) -> pd.DataFrame:
    """One row per pair of inputs.pairs, with the columns of COLUMNS."""
```

`inputs` ({class}`sce2g.predictors.Inputs`) holds the cluster's `pairs` (element-gene pairs
with their ABC columns, element coordinates, `TargetGeneEnsembl_ID` and `TargetGeneTSS`),
`elements`, `tss` regions, `chrom_sizes`, `gene_classes` and, for multiome data, `arc` (Kendall,
ARC-E2G and RNA metrics per pair). Genes are always matched by Ensembl ID.

Then list the module in `MODULES` in `predictors/__init__.py` and add a test with a small input
in `tests/test_predictors.py` (the contract test checks the constants and runs `compute`).

## Add precomputed scores

Scores computed elsewhere need no code. Add them to a cluster's feature store
({mod}`sce2g.store`), keyed by pair (`chr`, `start`, `end`, `TargetGeneEnsembl_ID`), by element
(`chr`, `start`, `end`) or by gene (`TargetGeneEnsembl_ID`):

```python
from sce2g.store import Store

store = Store("results/K562/store")
store.add_features(scores, "my_tool", aggregate="max", fill=0, source="my_scores.tsv")
```

Pair and element tables are matched by overlap (half-open intervals), several overlapping rows
combined with `aggregate`; gene tables need one row per gene and only the ID and value columns.
Pairs without a value get `fill` (left missing without one; the evaluation then uses 0 unless
given another value). The table is saved in the store with the source file's checksum; adding a
table with the same name replaces it, and `store.remove_features(name)` removes it.

The models fit `log(|x| + 0.01)` of each feature, so a coefficient describes the effect of a fold
change of the feature, and a fill value of 0 is far below any positive score (for lengths or
counts, a typical value such as the median is often a better fill).

## Evaluate

{func}`sce2g.evaluate.from_stores` fits each feature set leaving out one chromosome at a time on
the CRISPR-tested pairs, and reports the held-out AUPRC and precision at 70 % recall with
bootstrap intervals, and their differences from the first set:

```python
from sce2g import evaluate, reference, train
from sce2g.abc import io

base = [
    "numTSSEnhGene",
    "normalized_atac_prom",
    "numNearbyEnhancers",
    "is_ubiquitous_uniform",
    "numCandidateEnhGene",
    "ABC.Score",
]
table = evaluate.from_stores(
    [store],
    train.read_crispr("EPCrisprBenchmark.tsv.gz"),
    io.read_genes(reference.load().tss),
    {"baseline": base, "+ my_tool": [*base, "my_score"]},
)
```

or from the command line:

```bash
sce2g evaluate -s results/K562/store --crispr EPCrisprBenchmark.tsv.gz \
    --set baseline=numTSSEnhGene,normalized_atac_prom,numNearbyEnhancers,is_ubiquitous_uniform,numCandidateEnhGene,ABC.Score \
    --set mine=numTSSEnhGene,normalized_atac_prom,numNearbyEnhancers,is_ubiquitous_uniform,numCandidateEnhGene,ABC.Score,my_score
```

`from_stores` takes `aggregate=` and `fill=` overrides per column. A feature matrix made
elsewhere, one row per CRISPR pair, works too:
`evaluate.evaluate(x.assign(Regulated=y, chr=chroms), {"mine": list(x.columns)})`.

## Feature stores are additive

`sce2g run` and `predict.cluster(store=...)` write each cluster's feature store: the pairs, the
inputs of the predictors (so peaks, ABC and Kendall are not recomputed), each predictor's columns
at full precision, and `provenance.json` with the source of the pairs and each predictor's
version and parameters. Asking a store for features computes only the columns that are missing or
whose predictor version or parameters changed; a new predictor therefore costs one column.
