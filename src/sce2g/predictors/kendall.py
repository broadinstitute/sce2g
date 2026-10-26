"""Kendall correlation of element accessibility with gene expression."""

import pandas as pd

from sce2g import arc

COLUMNS = ("kendall",)
NEEDS = ("pairs", "kendall")
VERSION = 4
AGGREGATE = {"kendall": "max"}
FILL = {"kendall": 0}
PARAMS = {}


def compute(inputs) -> pd.DataFrame:
    """Largest Kendall correlation of the peaks overlapping each element (RNA data only)."""
    if inputs.kendall is None:
        return pd.DataFrame(index=pd.RangeIndex(len(inputs.pairs)))
    pairs = inputs.pairs.reset_index(drop=True)
    return pd.DataFrame({"kendall": arc.max_kendall(pairs, inputs.kendall)})
