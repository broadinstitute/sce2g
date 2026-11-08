# Predictors

A predictor computes one or more feature columns for every element-gene pair of a cluster. The
E2G models are logistic regressions over such columns, and new predictors can be added and tested
against the existing models in a few lines.

## The predictors

| Module | Columns |
|---|---|
| `abc_scores` | `abc_score`, `powerlaw_abc_score`, `abc_numerator`, `abc_denominator`, contacts, `distance`, element and promoter activity |
| `n_tss_between` | TSS regions between element and gene (parameter `anchor`) |
| `n_elements_between` | candidate elements between element and gene |
| `nearby_elements` | `n_nearby_elements`, `nearby_activity`: other elements within 5 kb (parameter `distance`) |
| `gene_classes` | `gene_is_ubiquitous_uniform`, `promoter_is_p2` |
| `expression` | `rna_mean_log_norm`, `rna_tpm`, `rna_pct_cells` of the gene (multiome) |
| `kendall` | `kendall`: largest Kendall correlation of the element's peaks with the gene's expression (multiome) |
| `arc_e2g` | `arc_e2g_score`: `abc_score` combined with `kendall` (multiome) |
| `kendall_z` | `kendall_z_trans`, `kendall_z_far_cis`: `kendall` as a z-score against the gene's Kendall background, its standard deviation floored at the median over genes (parameter `sd_floor`; multiome, with `kendall_null`; {doc}`methods`) |
| `arc_z` | `arc_z_trans`, `arc_z_far_cis`: `abc_score` combined with `kendall_z_*` (multiome, with `kendall_null`) |
| `ctcf_motif` | `element_ctcf_motif_odds`: best match of the CTCF motif in the element's sequence (needs `hg38/genome.fa`) |

`sce2g.predictors.REGISTRY` maps each column to its module.

`element_ctcf_motif_odds` is 2 to the power of the best log2-odds score of the JASPAR CTCF matrix
MA0139.1 (counts plus a pseudocount of 1 per position spread evenly over the bases, background 0.25
per base) over the 19 bp windows inside the element, on both strands; windows with N are skipped
and elements without a window get the fill, 0. It is odds rather than bits so that the models'
`log(|x| + 0.01)` keeps the order of the scores. Held out on the scE2G paper's 9,686 K562 CRISPR
pairs (models trained on K562 Xu), adding it to the multiome v3 features gave +0.016 / +0.018 /
+0.017 AUPRC on Xu / Wang / IGVF (95 % intervals above 0) and +0.029 on the K562 screens of the
validation file; on the validation cell lines it gained in GM12878 (+0.026) and HCT116 (+0.038)
and lost in WTC11 (-0.034, -0.051), where true links have higher CTCF scores than in K562.

## Write a predictor

A predictor is a module in `src/sce2g/predictors/`. Copy `_template.py`:

```python
COLUMNS = ("my_score",)  # columns it computes (unique names)
NEEDS = ("pairs",)  # Inputs fields it reads
VERSION = 1  # increase when results change
AGGREGATE = {"my_score": "max"}  # combining several pairs that overlap one CRISPR element
FILL = {"my_score": 0}  # value for pairs without one
PARAMS = {}  # parameters and defaults
USES = ()  # optional: columns of other predictors it reads (added to inputs.pairs)


def compute(inputs) -> pd.DataFrame:
    """One row per pair of inputs.pairs, with the columns of COLUMNS."""
```

`inputs` ({class}`sce2g.predictors.Inputs`) holds the cluster's `pairs` (element-gene pairs
with their ABC columns, element coordinates, `gene_id` and `gene_tss`), `elements`, `tss`
regions, `chrom_sizes`, `genes` (with their classes and, for multiome data, their RNA metrics)
and, for multiome data, `kendall` (the peak-gene Kendall correlations). All of them are kept in
the results folder, so a new predictor runs on existing results. Genes are always matched by Ensembl ID (`gene_id`).

A predictor that combines other predictors' columns lists them in `USES`: they are computed
first and added to `inputs.pairs`, and the feature store recomputes it when one of them
changes. `arc_e2g` is an example: it reads `abc_score` and `kendall`.

Parameters (`PARAMS`) are passed to `compute` by name. A trained model records the values its
features were computed with (`params` in `model.json`), and predictions use the same ones.

Then list the module in `MODULES` in `predictors/__init__.py` and add a test with a small input
in `tests/test_predictors.py` (the contract test checks the constants and runs `compute`).

## Add precomputed scores

Scores computed elsewhere need no code. Add them to a cluster's feature store
({mod}`sce2g.store`, the cluster's results folder), keyed by pair (`chr`, `start`, `end`,
`gene_id`), by element (`chr`, `start`, `end`) or by gene (`gene_id`):

```python
from sce2g.store import Store

store = Store("results/K562")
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

## ENCODE chromatin marks

For a cell type with ENCODE ChIP-seq, {mod}`sce2g.encode` measures histone marks (H3K27ac,
H3K4me1, H3K4me3, H3K27me3), CTCF and EP300 over a store's elements, streamed from the portal (never
on disk), and adds them as precomputed scores:

```python
from sce2g import encode
from sce2g.store import Store

if __name__ == "__main__":  # the bigWigs are read in worker processes
    store = Store("results/K562")
    table = encode.tracks("K562")  # the files used; keep it as the manifest
    marks = encode.element_marks(store.inputs().elements, table, workers=8)
    encode.add_marks(store, marks)
```

`element_h3k27ac`, `element_h3k4me1`, `element_h3k4me3`, `element_h3k27me3` and
`element_ctcf_signal` are the mean fold change over control across the element's bases;
`element_ctcf_peak` and `element_ep300_peak` the largest signalValue of the conservative IDR peaks
overlapping it. With H3K27ac, {func}`~sce2g.encode.add_marks` also adds `abc_h3k27ac` (ABC with
activity sqrt(element activity x H3K27ac), as bulk ABC defines it) and, with RNA, `arc_h3k27ac`
(its ARC-E2G with the Kendall correlation). pyBigWig must read URLs (`pyBigWig.remote`), as the
bioconda build of the pixi environment does; a genome-wide cluster took about 2 hours and
16 GB with 8 workers.

The marks come from the cell type's own ChIP, so they are an experiment's input rather than part of
the default models. Held out on the scE2G paper's 9,686 K562 CRISPR pairs (models trained on K562
Xu), the v3 multiome features with `arc_h3k27ac` in place of `arc_e2g_score` and the seven marks
gained +0.053 / +0.047 / +0.062 AUPRC on Xu / Wang / IGVF over the v3 features, and +0.058 on the
K562 screens of the validation file. On the validation cell lines the same K562-trained model
(without EP300, which HCT116 and WTC11 lack) gained in GM12878 (+0.019) and HCT116 (+0.192) and lost
in WTC11 (-0.064, -0.060), whose marks are Mint-ChIP-seq on another scale.
{func}`~sce2g.encode.to_reference_scale` maps a cell type's marks onto those of the training cell
type (here K562 Xu's elements) before {func}`~sce2g.encode.add_marks`; it narrowed the WTC11 loss
(0.21 and 0.20 against 0.25 and 0.23 AUPRC for v3) without closing it.

## Evaluate

{func}`sce2g.evaluate.from_stores` fits each feature set leaving out one chromosome at a time on
the CRISPR-tested pairs, and reports the held-out AUPRC and precision at 70 % recall with
bootstrap intervals, and their differences from the first set. Features are computed with the
predictor defaults unless `params` are given; stored columns computed with other parameters are
recomputed:

```python
from sce2g import evaluate, reference, train
from sce2g.abc import io

base = [
    "n_tss_between",
    "promoter_atac_rpkm_quantile",
    "n_nearby_elements",
    "gene_is_ubiquitous_uniform",
    "n_elements_between",
    "abc_score",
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
sce2g evaluate -s results/K562 --crispr EPCrisprBenchmark.tsv.gz \
    --set baseline=n_tss_between,promoter_atac_rpkm_quantile,n_nearby_elements,gene_is_ubiquitous_uniform,n_elements_between,abc_score \
    --set mine=n_tss_between,promoter_atac_rpkm_quantile,n_nearby_elements,gene_is_ubiquitous_uniform,n_elements_between,abc_score,my_score
```

`from_stores` takes `aggregate=` and `fill=` overrides per column. A feature matrix made
elsewhere, one row per CRISPR pair, works too:
`evaluate.evaluate(x.assign(Regulated=y, chr=chroms), {"mine": list(x.columns)})`.

## Feature stores are additive

`sce2g run` and `predict.cluster(store=...)` write each cluster's feature store, which is its
results folder ({doc}`pipeline`): the pairs, the inputs of the predictors (so peaks, ABC and
Kendall are not recomputed), each predictor's columns at full precision, and `provenance.json`
with the source of the pairs and each predictor's version and parameters. Asking a store for features computes only the columns that are missing or
whose predictor version or parameters changed; a new predictor therefore costs one column.
