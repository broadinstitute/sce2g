"""Element-gene features for the E2G model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from sce2g import _intervals as _gene_intervals
from sce2g.abc import _intervals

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


def num_candidate_enh_gene(pred: pd.DataFrame) -> np.ndarray:
    """Rank of each element among the elements of its gene, counted outward from the TSS.

    Elements whose midpoint is at the TSS get 0.
    """
    gene, _ = pd.factorize(pred[GENE])
    mid = ((pred["start"] + pred["end"]) / 2).astype("int").to_numpy()
    tss = pred["TargetGeneTSS"].to_numpy()
    order = np.lexsort((mid, gene))
    g, m, t = gene[order], mid[order], tss[order]
    first = np.r_[True, g[1:] != g[:-1]]
    group = np.cumsum(first) - 1
    starts = np.flatnonzero(first)
    down = (m > t).astype(np.int64)
    up = (m < t).astype(np.int64)
    down_rank = np.cumsum(down)
    down_rank -= np.r_[0, down_rank][starts][group]
    up_rank = np.cumsum(up[::-1])[::-1]
    up_rank -= np.r_[up_rank, 0][np.r_[starts[1:], len(g)]][group]
    out = np.zeros(len(g), np.int64)
    out[order] = np.where(down == 1, down_rank, np.where(up == 1, up_rank, 0))
    return out


ANCHORS = ("far", "near", "midpoint", "start", "end")


def num_tss_enh_gene(
    pred: pd.DataFrame, tss_regions: pd.DataFrame, *, anchor: str = "midpoint"
) -> np.ndarray:
    """Number of TSS regions overlapping the span between each element and its gene's TSS.

    ``anchor`` is the element position the span starts from: ``"midpoint"``, ``"near"`` (the
    element edge closer to the TSS), ``"start"``, ``"end"`` or ``"far"`` (legacy: the edge farther
    from the TSS, so TSS regions within the element count too).
    """
    if anchor not in ANCHORS:
        raise ValueError(f"anchor must be one of {ANCHORS}, not {anchor!r}")
    starts, ends = pred["start"].to_numpy(), pred["end"].to_numpy()
    mid = ((pred["start"] + pred["end"]) / 2).astype("int").to_numpy()
    tss = pred["TargetGeneTSS"].to_numpy()
    upstream_gene = tss < mid
    if anchor == "far":
        start = np.where(upstream_gene, tss, starts)
        end = np.where(upstream_gene, ends, (mid + pred["distance"].to_numpy()).astype("int"))
    else:
        position = {
            "near": np.where(upstream_gene, starts, ends),
            "midpoint": mid,
            "start": starts,
            "end": ends,
        }[anchor]
        start, end = np.minimum(position, tss), np.maximum(position, tss)
    spans = pd.DataFrame({"chr": pred["chr"].to_numpy(), "start": start, "end": end})
    return _count(spans, tss_regions)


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


def nearby_elements(
    elements: pd.DataFrame,
    pred: pd.DataFrame,
    chrom_sizes: Mapping[str, int],
    *,
    distance: int = 5000,
) -> pd.DataFrame:
    """Number and summed ``activity_base`` of other elements within ``distance`` of each midpoint.

    Elements with no others nearby are left out.
    """
    mid = ((elements["start"] + elements["end"]) / 2).apply(np.int64).to_numpy()
    windows = pd.DataFrame({"chr": elements["chr"].to_numpy(), "start": mid, "end": mid})
    windows = _intervals.slop(windows, distance, chrom_sizes)
    others = pred[["chr", "start", "end", "name", "activity_base"]].drop_duplicates()
    others = others.reset_index(drop=True)
    ia, ib = _intervals.overlap_pairs(windows, others)
    names = elements["name"].to_numpy()[ia]
    keep = names != others["name"].to_numpy()[ib]
    hits = pd.DataFrame(
        {"name": names[keep], "activity": others["activity_base"].to_numpy()[ib][keep]}
    )
    grouped = hits.groupby("name")["activity"]
    return pd.DataFrame(
        {"numNearbyEnhancers": grouped.size(), "sumNearbyEnhancers": grouped.sum()}
    ).reset_index()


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
    """ABC pairs with the core columns and the ABC-derived inputs of ``feature_table``.

    ``gene_classes`` are keyed by ``TargetGeneEnsembl_ID`` (see :func:`gene_classes_by_id`);
    ``tss_anchor`` is passed to :func:`num_tss_enh_gene`.
    """
    inputs = input_columns(feature_table)
    pred = pred.assign(
        **{
            "ABC.Numerator": pred["ABC.Score.Numerator"],
            "ABC.Denominator": pred["ABC.Score"] / pred["ABC.Score.Numerator"],
        }
    )
    core = [c for c in CORE if c in pred and c not in inputs]
    out = pred[core + [c for c in inputs if c in pred]].copy()
    if "numCandidateEnhGene" in inputs:
        out["numCandidateEnhGene"] = num_candidate_enh_gene(pred)
    if "numTSSEnhGene" in inputs:
        out["numTSSEnhGene"] = num_tss_enh_gene(pred, tss_regions, anchor=tss_anchor)
    nearby = [c for c in ("numNearbyEnhancers", "sumNearbyEnhancers") if c in inputs]
    if nearby:
        counts = nearby_elements(elements, pred, chrom_sizes)
        out = _left_join(out, counts, "name", nearby)
        if "numNearbyEnhancers" in nearby:
            values = out["numNearbyEnhancers"].to_numpy(np.float64)
            missing = np.isnan(values)
            out["numNearbyEnhancers"] = pd.arrays.IntegerArray(
                np.where(missing, 0, values).astype(np.int64), missing
            )
    if gene_classes is not None:
        cols = [c for c in gene_classes.columns if c in inputs and c not in ("TargetGene", GENE)]
        out = _left_join(out, gene_classes, GENE, cols)
    return out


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


def _left_join(df: pd.DataFrame, table: pd.DataFrame, key: str, cols) -> pd.DataFrame:
    """``df.merge(table[[key, *cols]], on=key, how="left")``."""
    if not table[key].is_unique:
        return df.merge(table[[key, *cols]], on=key, how="left")
    rows = pd.Index(table[key]).get_indexer(df[key])
    out = df.reset_index(drop=True)
    for col in cols:
        out[col] = table[col].reset_index(drop=True).reindex(rows).to_numpy()
    return out


def _count(spans: pd.DataFrame, regions: pd.DataFrame) -> np.ndarray:
    """Number of ``regions`` overlapping each span."""
    out = np.zeros(len(spans), np.int64)
    by_chrom = dict(_intervals.by_chrom(regions))
    for chrom, idx in _intervals.by_chrom(spans):
        if chrom in by_chrom:
            sub = regions.iloc[by_chrom[chrom]]
            starts, ends = _intervals._padded(
                spans["start"].to_numpy()[idx], spans["end"].to_numpy()[idx]
            )
            out[idx] = _intervals.count_overlaps(
                np.sort(sub["start"].to_numpy()), np.sort(sub["end"].to_numpy()), starts, ends
            )
    return out


def _overlap_by_gene(a: pd.DataFrame, b: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return _gene_intervals.overlap_by_gene(a, b)
