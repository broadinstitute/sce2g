"""Element-gene features for the E2G model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from sce2g import _intervals as _gene_intervals

GENE = "gene_id"
CORE = [
    "chr", "start", "end", "element_id", "element_class", "gene_name", "gene_tss", "gene_id",
    "is_self_promoter", "is_self_genic", "distance",
]  # fmt: skip


def uses_rna(feature_table: pd.DataFrame) -> bool:
    """Whether any feature is computed from RNA counts (RNA metrics or Kendall correlations)."""
    from sce2g import predictors

    columns = [c for c in input_columns(feature_table) if c in predictors.REGISTRY]
    while columns:
        module = predictors.REGISTRY[columns.pop()]
        if module is predictors.expression or "kendall" in module.NEEDS:
            return True
        columns += predictors.uses(module)
    return False


def union(tables: Sequence[pd.DataFrame]) -> list[str]:
    """Input columns of several feature tables."""
    return list(dict.fromkeys(c for t in tables for c in input_columns(t)))


def input_columns(feature_table: pd.DataFrame) -> list[str]:
    """Columns the features are computed from."""
    cols = pd.concat([feature_table["input"], feature_table["second_input"]]).dropna()
    return list(dict.fromkeys(c for c in cols if c))


def self_genic(pred: pd.DataFrame, genes: pd.DataFrame) -> np.ndarray:
    """Whether each genic element overlaps the body of its own target gene.

    ``genes`` has the ``gene_id`` with its body ``start`` and ``end``.
    """
    bounds = genes.drop_duplicates("gene_id").set_index("gene_id")[["start", "end"]]
    gene_start = bounds["start"].reindex(pred[GENE]).to_numpy()
    gene_end = bounds["end"].reindex(pred[GENE]).to_numpy()
    return (
        (pred["element_class"].to_numpy() == "genic")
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
    (e.g. ``anchor`` of ``n_tss_between``).
    """
    return final_features(inputs_table(inputs, input_columns(feature_table), params), feature_table)


def inputs_table(inputs, columns: Sequence[str], params=None) -> pd.DataFrame:
    """Pairs with the core columns and the predictor ``columns``."""
    from sce2g import predictors

    pairs = inputs.pairs.reset_index(drop=True)
    core = [c for c in CORE if c in pairs and c not in columns]
    computed = predictors.compute(
        predictors.Inputs(**{**inputs.__dict__, "pairs": pairs}), columns, params
    )
    return pd.concat([pairs[core], computed], axis=1)


def aggregate_hits(hits: pd.DataFrame, aggregate: Mapping[str, str]) -> pd.DataFrame:
    """Columns of ``hits`` aggregated per ``_row`` by their functions in ``aggregate``."""
    return hits.groupby("_row").agg({c: aggregate[c] for c in hits.columns if c != "_row"})


def gene_classes_by_id(gene_classes: pd.DataFrame, genes: pd.DataFrame) -> pd.DataFrame:
    """Gene classes keyed by Ensembl ID; classes given by gene name are matched to ``genes``."""
    if GENE in gene_classes:
        return gene_classes
    ids = genes.drop_duplicates("gene_name").set_index("gene_name")["gene_id"]
    out = gene_classes.assign(**{GENE: ids.reindex(gene_classes["gene_name"]).to_numpy()})
    return out[out[GENE].notna()].drop_duplicates(GENE)


def final_features(df: pd.DataFrame, feature_table: pd.DataFrame) -> pd.DataFrame:
    """The core columns of ``df`` and the features of ``feature_table``, with fill values.

    Each feature is its ``input`` column, times its ``second_input`` column when it has one.
    """
    missing = [c for c in input_columns(feature_table) if c not in df]
    if missing:
        raise ValueError(f"required feature inputs are missing: {missing}")
    names = feature_table["feature"]
    if names.duplicated().any():
        raise ValueError(f"features defined twice: {sorted(set(names[names.duplicated()]))}")
    out = df[[c for c in CORE if c in df and c not in names.to_numpy()]].copy(deep=False)
    for row in feature_table.itertuples():
        values = df[row.input]
        if isinstance(row.second_input, str) and row.second_input:
            values = values * df[row.second_input]
        if row.fill == "mean":
            finite = values.to_numpy(np.float64)
            fill = finite[np.isfinite(finite)].mean()
        else:
            fill = float(row.fill)
        out[row.feature] = values.fillna(fill).to_numpy()
    return out


def _overlap_by_gene(a: pd.DataFrame, b: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return _gene_intervals.overlap_by_gene(a, b)
