"""Enhancer-gene predictions."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from sce2g.abc import contact as _contact
from sce2g.abc import score as _score
from sce2g.abc.activity import ACCESSIBILITY, expressed

GENE_COLUMNS = {
    "chr": "chr",
    "name": "TargetGene",
    "tss": "TargetGeneTSS",
    "Expression": "TargetGeneExpression",
    "PromoterActivityQuantile": "TargetGenePromoterActivityQuantile",
    "isExpressed": "TargetGeneIsExpressed",
    "Ensembl_ID": "TargetGeneEnsembl_ID",
}


def element_table(enhancers: pd.DataFrame, accessibility: str) -> pd.DataFrame:
    """Element columns carried into the prediction table."""
    access = f"normalized_{accessibility.lower()}"
    out = enhancers[["chr", "start", "end", "name", "class", "activity_base"]].copy()
    out["activity_base_enh"] = enhancers["activity_base"]
    out["activity_base_squared_enh"] = out["activity_base_enh"] ** 2
    out[f"{access}_enh"] = enhancers[access]
    if "normalized_h3K27ac" in enhancers:
        out["normalized_h3k27ac_enh"] = enhancers["normalized_h3K27ac"]
    return out


def gene_table(
    genes: pd.DataFrame,
    accessibility: str,
    *,
    expression_cutoff: float = 1.0,
    activity_quantile_cutoff: float = 0.3,
) -> pd.DataFrame:
    """Gene columns carried into the prediction table."""
    genes = genes.assign(
        isExpressed=expressed(
            genes,
            expression_cutoff=expression_cutoff,
            activity_quantile_cutoff=activity_quantile_cutoff,
        )
    )
    columns = dict(GENE_COLUMNS)
    columns[f"{accessibility}.RPKM.quantile.TSS1Kb"] = f"normalized_{accessibility.lower()}_prom"
    if "H3K27ac.RPKM.quantile.TSS1Kb" in genes:
        columns["H3K27ac.RPKM.quantile.TSS1Kb"] = "normalized_h3k27ac_prom"
    return genes[list(columns)].rename(columns=columns)


def pairs(elements: pd.DataFrame, genes: pd.DataFrame, window: int = 5_000_000) -> pd.DataFrame:
    """All element-gene pairs on one chromosome with element midpoint within ``window`` of the TSS.

    Rows are ordered by element, then by TSS.
    """
    return _pair_table(elements, genes, *_pair_index(elements, genes, window))


def _pair_index(elements, genes, window):
    """Element and gene rows of each pair, and the element midpoint of each element."""
    mid = (elements["start"].to_numpy() + elements["end"].to_numpy()) / 2
    order = np.argsort(genes["TargetGeneTSS"].to_numpy(), kind="stable")
    tss = genes["TargetGeneTSS"].to_numpy()[order]
    lo = np.searchsorted(tss, mid - window, side="right")
    hi = np.searchsorted(tss, mid + window, side="left")
    n = np.maximum(hi - lo, 0)
    ie = np.repeat(np.arange(len(elements)), n)
    ig = order[lo[ie] + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)]
    return ie, ig, mid


def _pair_table(elements, genes, ie, ig, mid) -> pd.DataFrame:
    left = elements.iloc[ie].reset_index(drop=True)
    right = genes.drop(columns="chr").iloc[ig].reset_index(drop=True)
    out = pd.concat([left, right], axis=1)
    out["distance"] = np.abs(mid[ie] - out["TargetGeneTSS"].to_numpy())
    return out


def run(
    enhancers: pd.DataFrame,
    genes: pd.DataFrame,
    *,
    accessibility: str,
    hic: _contact.HiC | None = None,
    gamma: float = _contact.DEFAULT_GAMMA,
    scale: float = _contact.DEFAULT_SCALE,
    gamma_reference: float = _contact.REFERENCE_GAMMA,
    scale_hic_using_powerlaw: bool = True,
    pseudocount_distance: int = 5000,
    window: int = 5_000_000,
    tss_slop: int = 500,
    cell_type: str | None = None,
    chromosomes: Sequence[str] | None = None,
    include_chry: bool = False,
    expression_cutoff: float = 1.0,
    activity_quantile_cutoff: float = 0.3,
) -> pd.DataFrame:
    """Score all element-gene pairs within ``window``.

    Parameters
    ----------
    enhancers
        Element table from :func:`sce2g.abc.activity.enhancers`.
    genes
        Gene table from :func:`sce2g.abc.activity.genes`.
    accessibility
        ``"DHS"`` or ``"ATAC"``.
    hic
        Hi-C contacts; without it, contact is the powerlaw.
    gamma, scale
        Powerlaw of the sample, used for the powerlaw score, pseudocount and Hi-C rescaling.
    gamma_reference
        Reference powerlaw exponent Hi-C is rescaled to.
    scale_hic_using_powerlaw
        Rescale Hi-C contacts to the reference powerlaw.
    pseudocount_distance
        The Hi-C pseudocount is the powerlaw at this distance (or the pair distance, if larger).
    window
        Maximum element-TSS distance.
    tss_slop
        Promoter elements within this distance of their own TSS are self-promoters.
    cell_type
        Value of the ``CellType`` column.
    chromosomes
        Chromosomes to score; by default all with both genes and elements.
    include_chry
        Score chrY when ``chromosomes`` is not given.
    expression_cutoff, activity_quantile_cutoff
        Thresholds defining expressed genes, see :func:`sce2g.abc.activity.expressed`.

    Returns
    -------
    One row per element-gene pair, with contacts, ``ABC.Score`` and ``powerlaw.Score``.
    """
    if accessibility not in ACCESSIBILITY:
        raise ValueError(f"accessibility must be one of {ACCESSIBILITY}")
    elements = element_table(enhancers, accessibility)
    targets = gene_table(
        genes,
        accessibility,
        expression_cutoff=expression_cutoff,
        activity_quantile_cutoff=activity_quantile_cutoff,
    )
    if chromosomes is None:
        chromosomes = set(targets["chr"].unique()) & set(elements["chr"].unique())
        if not include_chry:
            chromosomes.discard("chrY")
    ie, ig, bounds, n = [], [], {}, 0
    for chrom in sorted(chromosomes):
        rows_e = np.flatnonzero(elements["chr"].to_numpy() == chrom)
        rows_g = np.flatnonzero(targets["chr"].to_numpy() == chrom)
        e, g, _ = _pair_index(elements.iloc[rows_e], targets.iloc[rows_g], window)
        ie.append(rows_e[e])
        ig.append(rows_g[g])
        bounds[chrom] = slice(n, n + len(e))
        n += len(e)
    ie = np.concatenate([np.empty(0, np.int64), *ie])
    ig = np.concatenate([np.empty(0, np.int64), *ig])
    mid = (elements["start"].to_numpy() + elements["end"].to_numpy()) / 2
    out = _annotate(_pair_table(elements, targets, ie, ig, mid), tss_slop)
    out = _add_contact(
        out,
        _score.gene_groups(targets)[ig],
        bounds,
        hic,
        gamma=gamma,
        scale=scale,
        gamma_reference=gamma_reference,
        scale_hic_using_powerlaw=scale_hic_using_powerlaw,
        pseudocount_distance=pseudocount_distance,
    )
    out["CellType"] = cell_type
    if hic is not None:
        out["hic_contact_squared"] = out["hic_contact"] ** 2
    return out


def _annotate(pred: pd.DataFrame, tss_slop: int) -> pd.DataFrame:
    tss = pred["TargetGeneTSS"]
    pred["isSelfPromoter"] = (
        (pred["class"] == "promoter")
        & (pred["start"] - tss_slop < tss)
        & (pred["end"] + tss_slop > tss)
    ).to_numpy()
    return pred


def _add_contact(
    pred: pd.DataFrame,
    groups: np.ndarray,
    bounds: dict[str, slice],
    hic: _contact.HiC | None,
    *,
    gamma: float,
    scale: float,
    gamma_reference: float,
    scale_hic_using_powerlaw: bool,
    pseudocount_distance: int,
) -> pd.DataFrame:
    distance = pred["distance"].to_numpy()
    pred["powerlaw_contact"] = _contact.powerlaw(distance, gamma, scale)
    pred["powerlaw_contact_reference"] = _contact.powerlaw(
        distance, gamma_reference, _contact.reference_scale(gamma_reference)
    )
    if hic is not None:
        res = hic.resolution
        mid = (pred["start"].to_numpy() + pred["end"].to_numpy()) / 2
        enh_bin = np.floor(mid / res).astype(np.int64)
        tss_bin = np.floor(pred["TargetGeneTSS"].to_numpy() / res).astype(np.int64)
        bin1, bin2 = np.minimum(enh_bin, tss_bin), np.maximum(enh_bin, tss_bin)
        contact = np.full(len(pred), np.nan)
        for chrom, rows in bounds.items():
            contact[rows] = hic.contacts(chrom, bin1[rows], bin2[rows])
        contact = _powerlaw_fallback(pred, contact, gamma, scale, res)
        pred["hic_contact"] = np.nan_to_num(contact, nan=0.0)
        if scale_hic_using_powerlaw:
            pred["hic_contact_pl_scaled"] = _contact.scale_to_reference(
                pred["hic_contact"], pred["powerlaw_contact"], pred["powerlaw_contact_reference"]
            )
        else:
            pred["hic_contact_pl_scaled"] = pred["hic_contact"]
        floor = _contact.powerlaw(pseudocount_distance, gamma, scale, pseudocount_distance)
        pred["hic_pseudocount"] = np.minimum(pred["powerlaw_contact"].to_numpy(), floor)
        pred["hic_contact_pl_scaled_adj"] = pred["hic_contact_pl_scaled"] + pred["hic_pseudocount"]
        terms = ["activity_base_enh", "hic_contact_pl_scaled_adj"]
    else:
        terms = ["activity_base_enh", "powerlaw_contact"]
    pred = _score._compute(pred, terms, "ABC", groups)
    return _score._compute(pred, ["activity_base_enh", "powerlaw_contact"], "powerlaw", groups)


def _powerlaw_fallback(
    pred: pd.DataFrame, contact: np.ndarray, gamma: float, scale: float, resolution: int
) -> np.ndarray:
    """Use the powerlaw for genes whose self-promoter contacts sum below 0.01."""
    self_promoter = pred["isSelfPromoter"].to_numpy(bool)
    totals = (
        pd.Series(contact[self_promoter]).groupby(pred[_score.GENE].to_numpy()[self_promoter]).sum()
    )
    bad = totals.index[totals < 0.01]
    rows = pred[_score.GENE].isin(bad).to_numpy()
    contact = contact.copy()
    contact[rows] = _contact.powerlaw(
        pred["distance"].to_numpy()[rows], gamma, scale, min_distance=resolution
    )
    return contact
