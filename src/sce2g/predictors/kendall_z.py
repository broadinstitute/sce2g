"""Kendall correlation calibrated by the gene's background: a z-score per Kendall null."""

import numpy as np
import pandas as pd

from sce2g.features import GENE

COLUMNS = ("kendall_z_trans", "kendall_z_far_cis")
NEEDS = ("pairs", "genes")
USES = ("kendall",)
VERSION = 2
AGGREGATE = dict.fromkeys(COLUMNS, "max")
FILL = dict.fromkeys(COLUMNS, 0)
PARAMS = {"sd_floor": "median"}
SD_FLOORS = ("median", "none")


def compute(inputs, sd_floor: str = "median") -> pd.DataFrame:
    """``(kendall - mean) / sd`` of each pair, with its gene's background correlations.

    The mean and standard deviation are the gene's ``kendall_null_*`` statistics (see
    :func:`sce2g.background.nulls`). With ``sd_floor="median"``, standard deviations below the
    median over the genes are raised to it; ``"none"`` keeps them. As z grows with Kendall
    within a gene, this is the largest z of the peaks overlapping the element. NaN without a
    Kendall correlation or a background (with ``sd_floor="none"``, also without a spread);
    nulls without statistics are left out (RNA data only).
    """
    if sd_floor not in SD_FLOORS:
        raise ValueError(f"sd_floor must be one of {SD_FLOORS}, not {sd_floor!r}")
    pairs = inputs.pairs
    out = pd.DataFrame(index=pd.RangeIndex(len(pairs)))
    if "kendall" not in pairs or inputs.genes is None:
        return out
    genes = inputs.genes.drop_duplicates(GENE).set_index(GENE)
    for column in COLUMNS:
        null = column.removeprefix("kendall_z_")
        mean, sd = f"kendall_null_mean_{null}", f"kendall_null_sd_{null}"
        if mean not in genes:
            continue
        stats = genes[[mean, sd]].reindex(pairs[GENE].to_numpy())
        spread = stats[sd].to_numpy()
        if sd_floor == "median":
            spread = np.maximum(spread, genes[sd].median())  # NaN stays NaN
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (pairs["kendall"].to_numpy() - stats[mean].to_numpy()) / spread
        out[column] = np.where(spread > 0, z, np.nan)
    return out
