"""Element-gene features for the E2G model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from abcmodel import _intervals

CORE = [
    "chr", "start", "end", "name", "class", "TargetGene", "TargetGeneTSS", "TargetGeneEnsembl_ID",
    "isSelfPromoter", "isSelfGenic", "CellType", "distance",
]  # fmt: skip
# features added for models that use ARC-E2G or Kendall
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


def combine_feature_tables(tables: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Union of model feature tables, with the scRNA features when a model uses them."""
    out = pd.concat(tables, ignore_index=True)
    if out["feature"].isin(["ARC.E2G.Score", "Kendall"]).any():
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
    df = pd.DataFrame(
        {
            "TargetGene": pred["TargetGene"].to_numpy(),
            "midpoint": ((pred["start"] + pred["end"]) / 2).astype("int").to_numpy(),
            "tss": pred["TargetGeneTSS"].to_numpy(),
            "_row": np.arange(len(pred)),
        }
    )
    df = df.sort_values(by=["TargetGene", "midpoint"], ascending=[True, True])
    rank = pd.Series(0, index=df.index, dtype=np.int64)
    up = df["midpoint"] < df["tss"]
    down = df["midpoint"] > df["tss"]
    rank[up] = df[up].sort_values("midpoint", ascending=False).groupby("TargetGene").cumcount() + 1
    rank[down] = df[down].groupby("TargetGene").cumcount() + 1
    out = np.zeros(len(df), np.int64)
    out[df["_row"].to_numpy()] = rank.loc[df.index].to_numpy()
    return out


ANCHORS = ("far", "near", "midpoint", "start", "end")


def num_tss_enh_gene(
    pred: pd.DataFrame, tss_regions: pd.DataFrame, *, anchor: str = "far"
) -> np.ndarray:
    """Number of TSS regions overlapping the span between each element and its gene's TSS.

    ``anchor`` is the element position the span starts from: ``"far"`` (the element edge farther
    from the TSS, so the span covers the element), ``"near"``, ``"midpoint"``, ``"start"`` or
    ``"end"``.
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

    ``genes`` has the gene ``name`` with its body ``start`` and ``end``.
    """
    bounds = genes.drop_duplicates("name").set_index("name")[["start", "end"]]
    gene_start = bounds["start"].reindex(pred["TargetGene"]).to_numpy()
    gene_end = bounds["end"].reindex(pred["TargetGene"]).to_numpy()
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
) -> pd.DataFrame:
    """ABC pairs with the core columns and the ABC-derived inputs of ``feature_table``."""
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
        out["numTSSEnhGene"] = num_tss_enh_gene(pred, tss_regions)
    nearby = [c for c in ("numNearbyEnhancers", "sumNearbyEnhancers") if c in inputs]
    if nearby:
        counts = nearby_elements(elements, pred, chrom_sizes)
        out = out.merge(counts[["name", *nearby]], on="name", how="left")
    if gene_classes is not None:
        cols = [c for c in gene_classes.columns if c in inputs and c != "TargetGene"]
        out = out.merge(gene_classes[["TargetGene", *cols]], on="TargetGene", how="left")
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
    src = source.rename(columns=dict(columns)).reset_index(drop=True)
    ia, ib = _overlap_by_gene(pred.reset_index(drop=True), src)
    hits = pd.DataFrame({"_row": ia})
    for col in columns.values():
        hits[col] = src[col].to_numpy()[ib]
    agg = hits.groupby("_row").agg({c: aggregate[c] for c in columns.values()})
    out = pred.copy()
    rows = agg.index.to_numpy()
    for col in columns.values():
        values = np.full(len(out), np.nan)
        values[rows] = agg[col].to_numpy(np.float64)
        out[col] = values
    return out


def final_features(df: pd.DataFrame, feature_table: pd.DataFrame) -> pd.DataFrame:
    """Interaction terms, final feature names and fill values for missing values."""
    missing = [c for c in input_columns(feature_table) if c not in df]
    if missing:
        raise ValueError(f"required feature inputs are missing: {missing}")
    out = df.copy()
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
    """Row pairs of ``a`` and ``b`` on the same chromosome and gene whose intervals overlap."""
    key_a = a["chr"].astype(str) + ":" + a["TargetGene"].astype(str)
    key_b = b["chr"].astype(str) + ":" + b["TargetGene"].astype(str)
    left = pd.DataFrame(
        {"chr": key_a.to_numpy(), "start": a["start"].to_numpy(), "end": a["end"].to_numpy()}
    )
    right = pd.DataFrame(
        {"chr": key_b.to_numpy(), "start": b["start"].to_numpy(), "end": b["end"].to_numpy()}
    )
    return _intervals.overlap_pairs(left, right)
