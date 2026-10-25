"""ARC-E2G scores from ABC scores and Kendall correlations."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from sce2g import _intervals
from sce2g.features import GENE

EXPRESSION = ["mean_log_normalized_rna", "RnaDetectedPercent", "RnaPseudobulkTPM"]


def max_kendall(pred: pd.DataFrame, kendall: pd.DataFrame) -> np.ndarray:
    """Largest Kendall correlation of the peaks overlapping each element, for the same gene."""
    kendall = kendall[kendall["Kendall"].notna()].reset_index(drop=True)
    ia, ib = _intervals.overlap_by_gene(pred.reset_index(drop=True), kendall)
    out = np.full(len(pred), np.nan)
    np.fmax.at(out, ia, kendall["Kendall"].to_numpy()[ib])
    return out


def integrate(abc: np.ndarray, kendall: np.ndarray) -> np.ndarray:
    """ARC-E2G: ``exp(log ABC + Kendall · sd(log ABC) / sd(Kendall) / beta)``.

    ``1 / beta`` is the slope of standardized log ABC on standardized Kendall over pairs with a
    positive ABC score and a Kendall correlation; other pairs keep their ABC score. With fewer
    than two such pairs, or constant ABC or Kendall, all pairs keep their ABC score.
    """
    abc = np.asarray(abc, dtype=np.float64)
    kendall = np.asarray(kendall, dtype=np.float64)
    use = ~np.isnan(abc) & (abc > 0) & ~np.isnan(kendall)
    out = abc.copy()
    if use.sum() < 2:
        warnings.warn("fewer than two pairs with ABC and Kendall; ARC-E2G is ABC", stacklevel=2)
        return out
    log_abc = np.log(abc[use])
    if np.ptp(log_abc) == 0 or np.ptp(kendall[use]) == 0:
        warnings.warn("constant ABC or Kendall; ARC-E2G is ABC", stacklevel=2)
        return out
    sd_log_abc = np.std(log_abc, ddof=1)
    sd_kendall = np.std(kendall[use], ddof=1)
    slope = _slope(_standardize(kendall[use]), _standardize(log_abc))
    out[use] = np.exp(log_abc + kendall[use] * sd_log_abc / sd_kendall * slope)
    return out


def arc_predictions(pred: pd.DataFrame, kendall: pd.DataFrame, abc_column: str) -> pd.DataFrame:
    """ABC predictions with ``Kendall``, ``ARC.E2G.Score`` and the gene expression metrics."""
    out = pred.copy(deep=False)
    out["Kendall"] = max_kendall(out, kendall)
    out["ARC.E2G.Score"] = integrate(out[abc_column].to_numpy(), out["Kendall"].to_numpy())
    genes = kendall[kendall["Kendall"].notna()].drop_duplicates(GENE)
    values = gene_values(genes.set_index(GENE)[EXPRESSION], out[GENE].to_numpy())
    for col in EXPRESSION:
        out[col] = values[col].to_numpy()
    return out


def gene_values(table: pd.DataFrame, genes) -> pd.DataFrame:
    """Rows of ``table`` (indexed by Ensembl ID) for ``genes``; NaN for genes not in it."""
    return table.reindex(genes)


def _standardize(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / np.std(x, ddof=1)


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    design = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return float(coef[1])
