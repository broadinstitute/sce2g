"""ARC-E2G scores from ABC scores and Kendall correlations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from abcmodel import _intervals

EXPRESSION = ["mean_log_normalized_rna", "RnaDetectedPercent", "RnaPseudobulkTPM"]


def max_kendall(pred: pd.DataFrame, kendall: pd.DataFrame) -> np.ndarray:
    """Largest Kendall correlation of the peaks overlapping each element, for the same gene."""
    kendall = kendall[kendall["Kendall"].notna()].reset_index(drop=True)
    key_a = pred["chr"].astype(str) + "_" + pred["TargetGene"].astype(str)
    key_b = kendall["chr"].astype(str) + "_" + kendall["TargetGene"].astype(str)
    a = pd.DataFrame(
        {"chr": key_a.to_numpy(), "start": pred["start"].to_numpy(), "end": pred["end"].to_numpy()}
    )
    b = pd.DataFrame(
        {
            "chr": key_b.to_numpy(),
            "start": kendall["start"].to_numpy(),
            "end": kendall["end"].to_numpy(),
        }
    )
    ia, ib = _intervals.overlap_pairs(a, b)
    out = np.full(len(pred), np.nan)
    np.fmax.at(out, ia, kendall["Kendall"].to_numpy()[ib])
    return out


def integrate(abc: np.ndarray, kendall: np.ndarray) -> np.ndarray:
    """ARC-E2G: ``exp(log ABC + Kendall · sd(log ABC) / sd(Kendall) / beta)``.

    ``1 / beta`` is the slope of standardized log ABC on standardized Kendall over pairs with a
    positive ABC score and a Kendall correlation; other pairs keep their ABC score.
    """
    abc = np.asarray(abc, dtype=np.float64)
    kendall = np.asarray(kendall, dtype=np.float64)
    use = ~np.isnan(abc) & (abc > 0) & ~np.isnan(kendall)
    log_abc = np.log(abc[use])
    sd_log_abc = np.std(log_abc, ddof=1)
    sd_kendall = np.std(kendall[use], ddof=1)
    slope = _slope(_standardize(kendall[use]), _standardize(log_abc))
    out = abc.copy()
    out[use] = np.exp(log_abc + kendall[use] * sd_log_abc / sd_kendall / (1 / slope))
    return out


def arc_predictions(pred: pd.DataFrame, kendall: pd.DataFrame, abc_column: str) -> pd.DataFrame:
    """ABC predictions with ``Kendall``, ``ARC.E2G.Score`` and the gene expression metrics."""
    out = pred.copy()
    out["Kendall"] = max_kendall(out, kendall)
    out["ARC.E2G.Score"] = integrate(out[abc_column].to_numpy(), out["Kendall"].to_numpy())
    genes = (
        kendall[kendall["Kendall"].notna()].drop_duplicates("TargetGene").set_index("TargetGene")
    )
    for col in EXPRESSION:
        out[col] = genes[col].reindex(out["TargetGene"]).to_numpy()
    return out


def _standardize(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / np.std(x, ddof=1)


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    design = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return float(coef[1])
