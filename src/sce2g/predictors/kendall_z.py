"""Kendall correlation calibrated by the gene's background: a z-score per Kendall null."""

import numpy as np
import pandas as pd

from sce2g.features import GENE

COLUMNS = ("kendall_z_trans", "kendall_z_far_cis")
NEEDS = ("pairs", "genes")
USES = ("kendall",)
VERSION = 1
AGGREGATE = dict.fromkeys(COLUMNS, "max")
FILL = dict.fromkeys(COLUMNS, 0)
PARAMS = {}


def compute(inputs) -> pd.DataFrame:
    """``(kendall - mean) / sd`` of each pair, with its gene's background correlations.

    The mean and standard deviation are the gene's ``kendall_null_*`` statistics (see
    :func:`sce2g.background.nulls`); as z grows with Kendall within a gene, this is the largest z
    of the peaks overlapping the element. NaN without a Kendall correlation or a background;
    nulls without statistics are left out (RNA data only).
    """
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
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (pairs["kendall"].to_numpy() - stats[mean].to_numpy()) / spread
        out[column] = np.where(spread > 0, z, np.nan)
    return out
