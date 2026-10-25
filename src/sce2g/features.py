"""Element-gene features for the E2G model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from sce2g import _intervals as _gene_intervals

GENE = "TargetGeneEnsembl_ID"
CORE = [
    "chr", "start", "end", "name", "class", "TargetGene", "TargetGeneTSS", "TargetGeneEnsembl_ID",
    "isSelfPromoter", "isSelfGenic", "CellType", "distance",
]  # fmt: skip
# features added for models that use RNA; the first five need RNA counts
RNA_FEATURES = pd.DataFrame(
    {
        "feature": ["RNA_meanLogNorm", "RNA_pseudobulkTPM", "RNA_percentCellsDetected", "Kendall",
                    "ARC.E2G.Score", "ABC.Score", "normalizedATAC_enh"],
        "input_col": ["mean_log_normalized_rna", "RnaPseudobulkTPM", "RnaDetectedPercent", "Kendall",
                      "ARC.E2G.Score", "ABC.Score", "normalized_atac_enh"],
        "second_input": [np.nan] * 7,
        "aggregate_function": ["mean", "mean", "mean", "max", "mean", "sum", "mean"],
        "fill_value": [0] * 7,
        "nice_name": ["Mean log normalized RNA expression", "RNA pseudobulk TPM",
                      "RNA percent cells detected", "Kendall correlation", "ARC-E2G score",
                      "ABC score", "ATAC signal at E"],
    }
)  # fmt: skip


def uses_rna(features: Sequence[str]) -> bool:
    """Whether any of these features needs RNA counts."""
    return bool(np.isin(features, RNA_FEATURES["feature"].iloc[:5]).any())


def combine_feature_tables(tables: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Union of model feature tables, with the scRNA features when a model uses them."""
    out = pd.concat(tables, ignore_index=True)
    if uses_rna(out["feature"]):
        extra = RNA_FEATURES
        if "ABC.Score" in out["feature"].to_numpy():
            extra = extra[extra["feature"] != "ABC.Score"]
        out = pd.concat([out, extra], ignore_index=True)
    return out.drop_duplicates(ignore_index=True)


def input_columns(feature_table: pd.DataFrame) -> list[str]:
    """Columns the features are computed from."""
    cols = pd.concat([feature_table["input_col"], feature_table["second_input"]]).dropna()
    return list(dict.fromkeys(c for c in cols if c))


def self_genic(pred: pd.DataFrame, genes: pd.DataFrame) -> np.ndarray:
    """Whether each genic element overlaps the body of its own target gene.

    ``genes`` has the gene ``Ensembl_ID`` with its body ``start`` and ``end``.
    """
    bounds = genes.drop_duplicates("Ensembl_ID").set_index("Ensembl_ID")[["start", "end"]]
    gene_start = bounds["start"].reindex(pred[GENE]).to_numpy()
    gene_end = bounds["end"].reindex(pred[GENE]).to_numpy()
    return (
        (pred["class"].to_numpy() == "genic")
        & (pred["start"].to_numpy() < gene_end)
        & (pred["end"].to_numpy() > gene_start)
    )


def table(
    inputs,
    feature_table: pd.DataFrame,
    params: Mapping[str, object] | None = None,
) -> pd.DataFrame:
    """Pairs with the core columns and the features of ``feature_table``, from the predictors.

    ``inputs`` is a :class:`sce2g.predictors.Inputs`; ``params`` are passed to the predictors
    (e.g. ``anchor`` of ``numTSSEnhGene``).
    """
    return final_features(
        _inputs_table(inputs, input_columns(feature_table), params), feature_table
    )


def activity_only(
    pred: pd.DataFrame,
    feature_table: pd.DataFrame,
    *,
    tss_regions: pd.DataFrame | None = None,
    elements: pd.DataFrame | None = None,
    chrom_sizes: Mapping[str, int] | None = None,
    gene_classes: pd.DataFrame | None = None,
    tss_anchor: str = "midpoint",
) -> pd.DataFrame:
    """Pairs with the core columns and the inputs of ``feature_table`` that need no RNA."""
    from sce2g import predictors

    inputs = predictors.Inputs(
        pred, elements=elements, tss=tss_regions, chrom_sizes=chrom_sizes,
        gene_classes=gene_classes,
    )  # fmt: skip
    cols = [
        c for c in input_columns(feature_table)
        if c in predictors.REGISTRY and "arc" not in predictors.REGISTRY[c].NEEDS
    ]  # fmt: skip
    return _inputs_table(inputs, cols, {"anchor": tss_anchor})


def _inputs_table(inputs, columns, params) -> pd.DataFrame:
    from sce2g import predictors

    pairs = inputs.pairs.reset_index(drop=True)
    core = [c for c in CORE if c in pairs and c not in columns]
    computed = predictors.compute(
        predictors.Inputs(**{**inputs.__dict__, "pairs": pairs}), columns, params
    )
    return pd.concat([pairs[core], computed], axis=1)


def add_external(
    pred: pd.DataFrame,
    source: pd.DataFrame,
    columns: Mapping[str, str],
    aggregate: Mapping[str, str],
) -> pd.DataFrame:
    """Add columns of ``source``, a table of element-gene pairs, to the overlapping pairs.

    ``columns`` maps source columns to output names and ``aggregate`` gives the function of each
    output column (``mean``, ``max``, ``min`` or ``sum``) over the source pairs of the same gene
    whose element overlaps. Pairs without one get NaN.
    """
    keys = ["chr", "start", "end", GENE]
    src = source[keys + list(columns)].rename(columns=dict(columns)).reset_index(drop=True)
    ia, ib = _overlap_by_gene(pred[keys].reset_index(drop=True), src)
    hits = pd.DataFrame({"_row": ia})
    for col in columns.values():
        hits[col] = src[col].to_numpy()[ib]
    agg = aggregate_hits(hits, aggregate)
    out = pred.copy(deep=False)
    rows = agg.index.to_numpy()
    for col in columns.values():
        values = np.full(len(out), np.nan)
        values[rows] = agg[col].to_numpy(np.float64)
        out[col] = values
    return out


def aggregate_hits(hits: pd.DataFrame, aggregate: Mapping[str, str]) -> pd.DataFrame:
    """Columns of ``hits`` aggregated per ``_row`` by their functions in ``aggregate``."""
    return hits.groupby("_row").agg({c: aggregate[c] for c in hits.columns if c != "_row"})


def gene_classes_by_id(gene_classes: pd.DataFrame, genes: pd.DataFrame) -> pd.DataFrame:
    """Gene classes keyed by Ensembl ID; classes given by gene name are matched to ``genes``."""
    if GENE in gene_classes:
        return gene_classes
    ids = genes.drop_duplicates("name").set_index("name")["Ensembl_ID"]
    out = gene_classes.assign(**{GENE: ids.reindex(gene_classes["TargetGene"]).to_numpy()})
    return out[out[GENE].notna()].drop_duplicates(GENE)


def final_features(df: pd.DataFrame, feature_table: pd.DataFrame) -> pd.DataFrame:
    """Interaction terms, final feature names and fill values for missing values."""
    missing = [c for c in input_columns(feature_table) if c not in df]
    if missing:
        raise ValueError(f"required feature inputs are missing: {missing}")
    out = df.copy(deep=False)
    second = feature_table["second_input"]
    products = feature_table[second.notna() & (second != "")]
    for row in products.itertuples():
        out[row.feature] = out[row.input_col] * out[row.second_input]
    single = feature_table[~feature_table["feature"].isin(products["feature"])]
    out = out.rename(columns=dict(zip(single["input_col"], single["feature"], strict=True)))
    fills = {}
    for row in feature_table.drop_duplicates(["feature", "fill_value"]).itertuples():
        if row.feature not in out:
            continue
        if row.fill_value == "mean":
            values = out[row.feature].to_numpy(np.float64)
            fills[row.feature] = values[np.isfinite(values)].mean()
        else:
            fills[row.feature] = float(row.fill_value)
    return out.fillna(fills)


def _overlap_by_gene(a: pd.DataFrame, b: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return _gene_intervals.overlap_by_gene(a, b)
