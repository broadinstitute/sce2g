"""ABC scores, thresholds and filtering."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from abcmodel import io, reference

GENE_KEYS = ["TargetGene", "TargetGeneTSS"]


def compute(
    pred: pd.DataFrame,
    terms: Sequence[str],
    prefix: str = "ABC",
    *,
    adjust_self_promoters: bool = True,
) -> pd.DataFrame:
    """Add ``<prefix>.Score.Numerator`` (product of ``terms``) and ``<prefix>.Score``.

    The score is the numerator divided by its sum over all elements of the same gene TSS.
    Self-promoters are then set to 1.
    """
    out = pred.copy()
    numerator = np.column_stack([out[t].to_numpy(float) for t in terms]).prod(axis=1)
    out[f"{prefix}.Score.Numerator"] = numerator
    total = out.groupby(GENE_KEYS, sort=False)[f"{prefix}.Score.Numerator"].transform("sum")
    out[f"{prefix}.Score"] = out[f"{prefix}.Score.Numerator"] / total
    if adjust_self_promoters:
        out.loc[out["isSelfPromoter"].to_numpy(bool), f"{prefix}.Score"] = 1.0
    return out


def thresholds(path: io.PathLike | None = None) -> pd.DataFrame:
    """Recommended score thresholds by accessibility assay, H3K27ac and contact type."""
    path = reference.load().thresholds if path is None else path
    table = pd.read_csv(path, sep="\t")
    table["has_h3k27ac"] = table["has_h3k27ac"].astype(str).str.upper() == "TRUE"
    return table


def default_threshold(
    accessibility: str,
    h3k27ac: bool,
    contact: str,
    table: pd.DataFrame | None = None,
) -> float:
    """Threshold for ``accessibility`` (``DHS``/``ATAC``), H3K27ac use and contact type.

    ``contact`` is ``"hic"`` (a ``.hic`` file) or ``"powerlaw"``.
    """
    table = thresholds() if table is None else table
    kind = {"hic": "intact_hic", "powerlaw": "powerlaw", "avg": "avg"}.get(contact, contact)
    row = table[
        (table["accessibility"] == accessibility)
        & (table["has_h3k27ac"] == bool(h3k27ac))
        & (table["hic_type"] == kind)
    ]
    if row.empty:
        raise ValueError(f"no threshold for {accessibility}, H3K27ac={h3k27ac}, {contact}")
    return float(row["threshold"].iloc[0])


def filter_predictions(
    pred: pd.DataFrame,
    threshold: float,
    *,
    score_column: str = "ABC.Score",
    include_self_promoter: bool = True,
    only_expressed_genes: bool = False,
) -> pd.DataFrame:
    """Pairs scoring above ``threshold``; promoters are dropped unless they are self-promoters."""
    keep = pred[score_column].to_numpy(float) > threshold
    is_promoter = pred["class"].to_numpy() == "promoter"
    if include_self_promoter:
        keep &= ~is_promoter | pred["isSelfPromoter"].to_numpy(bool)
    else:
        keep &= ~is_promoter
    if only_expressed_genes:
        keep &= pred["TargetGeneIsExpressed"].to_numpy(bool)
    return pred[keep]


def gene_stats(
    pred: pd.DataFrame, threshold: float, score_column: str = "ABC.Score"
) -> pd.DataFrame:
    """Per gene: expression flag, missing scores, elements considered and distal predictions."""
    keys = ["chr", *GENE_KEYS]
    score = pred[score_column].astype(float)
    distal = (pred["class"] != "promoter") & (score > threshold)
    grouped = pred.assign(_failed=score.isna(), _distal=distal).groupby(keys, sort=False)
    stats = grouped.agg(
        geneIsExpressed=("TargetGeneIsExpressed", "first"),
        geneFailed=("_failed", "all"),
        nEnhancersConsidered=("name", "count"),
        nDistalEnhancersPredicted=("_distal", "sum"),
    )
    return stats.reset_index()


def to_bedpe(pred: pd.DataFrame, score_column: str = "ABC.Score") -> pd.DataFrame:
    """Element-gene links as bedpe rows (for genome browsers)."""
    pred = pred.drop_duplicates()
    name = (
        pred["TargetGene"]
        + "|"
        + pred["chr"]
        + ":"
        + pred["start"].astype(str)
        + "-"
        + pred["end"].astype(str)
    )
    return pd.DataFrame(
        {
            "chr1": pred["chr"],
            "x1": pred["start"],
            "x2": pred["end"],
            "chr2": pred["chr"],
            "y1": pred["TargetGeneTSS"],
            "y2": pred["TargetGeneTSS"],
            "name": name,
            "score": pred[score_column],
            "strand1": ".",
            "strand2": ".",
        }
    )


def variant_overlap(
    pred: pd.DataFrame,
    chrom_sizes: Mapping[str, int],
    *,
    score_column: str = "ABC.Score",
    max_distance: int = 2_000_000,
    shrink: int = 150,
) -> pd.DataFrame:
    """Lenient predictions for variant overlap, with elements shrunk by ``shrink`` bp per side.

    Keeps non-promoters scoring above 0.015 and promoters above 0.1, within ``max_distance``.
    """
    score = pred[score_column]
    is_promoter = pred["class"] == "promoter"
    keep = ((score > 0.015) & ~is_promoter) | (is_promoter & (score > 0.1))
    out = pred[keep & score.notna() & (pred["distance"] <= max_distance)].copy()
    size = out["chr"].map(chrom_sizes).to_numpy()
    out["start"] = np.clip(out["start"].to_numpy() + shrink, 0, size)
    out["end"] = np.clip(out["end"].to_numpy() - shrink, 0, size)
    return out
