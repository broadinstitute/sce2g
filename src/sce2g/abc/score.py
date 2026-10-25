"""ABC scores, thresholds and filtering."""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from sce2g import reference
from sce2g.abc import io

GENE = "gene_id"
GENE_KEYS = [GENE, "gene_tss"]


def compute(
    pred: pd.DataFrame, terms: Sequence[str], *, adjust_self_promoters: bool = True
) -> pd.DataFrame:
    """Add ``abc_numerator`` (product of ``terms``) and ``abc_score``.

    The score is the numerator divided by its sum over all elements of the same gene TSS.
    Self-promoters are then set to 1.
    """
    out = pred.copy(deep=False)
    numerator = out[terms[0]].to_numpy(float).copy()
    for term in terms[1:]:
        numerator *= out[term].to_numpy(float)
    self_promoter = out["is_self_promoter"].to_numpy(bool) if adjust_self_promoters else None
    out["abc_numerator"] = numerator
    out["abc_score"] = scores(numerator, gene_groups(out), self_promoter)
    return out


def gene_groups(table: pd.DataFrame) -> np.ndarray:
    """Group number of each row's ``(gene_id, gene_tss)``; -1 where one is missing."""
    gene = pd.factorize(table[GENE])[0]
    tss = pd.factorize(table["gene_tss"])[0]
    groups = np.full(len(table), -1, np.int64)
    found = (gene >= 0) & (tss >= 0)
    if found.any():
        groups[found] = pd.factorize(gene[found] * (tss.max() + 1) + tss[found])[0]
    return groups


def scores(
    numerator: np.ndarray, groups: np.ndarray, self_promoter: np.ndarray | None = None
) -> np.ndarray:
    """``numerator`` over its sum per group (NaN for group -1); 1 for self-promoters."""
    n_groups = groups.max() + 1 if len(groups) else 0
    sums = np.append(_group_sums()(numerator, groups, n_groups), np.nan)
    out = numerator / sums[groups]
    if self_promoter is not None:
        out[self_promoter] = 1.0
    return out


def _kahan_group_sums(values, groups, n_groups):
    """Sum per group as pandas ``groupby().sum()``: Kahan-compensated, in row order, skipping NaN."""
    sums = np.zeros(n_groups)
    compensation = np.zeros(n_groups)
    for i in range(len(values)):
        g = groups[i]
        if g < 0 or values[i] != values[i]:
            continue
        y = values[i] - compensation[g]
        t = sums[g] + y
        compensation[g] = t - sums[g] - y
        if compensation[g] != compensation[g]:
            compensation[g] = 0.0
        sums[g] = t
    return sums


@functools.cache
def _group_sums():
    from numba import njit

    return njit(cache=True)(_kahan_group_sums)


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
    score_column: str = "abc_score",
    include_self_promoter: bool = True,
    only_expressed_genes: bool = False,
) -> pd.DataFrame:
    """Pairs scoring above ``threshold``; promoters are dropped unless they are self-promoters."""
    keep = pred[score_column].to_numpy(float) > threshold
    is_promoter = (pred["element_class"] == "promoter").to_numpy(bool)
    if include_self_promoter:
        keep &= ~is_promoter | pred["is_self_promoter"].to_numpy(bool)
    else:
        keep &= ~is_promoter
    if only_expressed_genes:
        keep &= pred["gene_is_expressed"].to_numpy(bool)
    return pred[keep]


def gene_stats(
    pred: pd.DataFrame, threshold: float, score_column: str = "abc_score"
) -> pd.DataFrame:
    """Per gene: expression flag, missing scores, elements considered and distal predictions."""
    keys = ["chr", *GENE_KEYS]
    score = pred[score_column].astype(float)
    distal = (pred["element_class"] != "promoter") & (score > threshold)
    columns = pred[[*keys, "gene_name", "gene_is_expressed", "element_id"]]
    grouped = columns.assign(_failed=score.isna(), _distal=distal).groupby(keys, sort=False)
    stats = grouped.agg(
        gene_name=("gene_name", "first"),
        gene_is_expressed=("gene_is_expressed", "first"),
        gene_is_unscored=("_failed", "all"),
        n_elements=("element_id", "count"),
        n_distal_links=("_distal", "sum"),
    )
    return stats.reset_index()


def to_bedpe(pred: pd.DataFrame, score_column: str = "abc_score") -> pd.DataFrame:
    """Element-gene links as bedpe rows (for genome browsers)."""
    pred = pred.drop_duplicates()
    name = (
        pred["gene_name"]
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
            "y1": pred["gene_tss"],
            "y2": pred["gene_tss"],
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
    score_column: str = "abc_score",
    max_distance: int = 2_000_000,
    shrink: int = 150,
) -> pd.DataFrame:
    """Lenient predictions for variant overlap, with elements shrunk by ``shrink`` bp per side.

    Keeps non-promoters scoring above 0.015 and promoters above 0.1, within ``max_distance``.
    """
    score = pred[score_column]
    is_promoter = pred["element_class"] == "promoter"
    keep = ((score > 0.015) & ~is_promoter) | (is_promoter & (score > 0.1))
    out = pred[keep & score.notna() & (pred["distance"] <= max_distance)].copy()
    size = out["chr"].map(chrom_sizes).to_numpy()
    out["start"] = np.clip(out["start"].to_numpy() + shrink, 0, size)
    out["end"] = np.clip(out["end"].to_numpy() - shrink, 0, size)
    return out
