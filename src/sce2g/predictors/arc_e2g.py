"""ARC-E2G: the ABC score combined with the Kendall correlation."""

import pandas as pd

from sce2g import arc

COLUMNS = ("arc_e2g_score",)
NEEDS = ("pairs",)
USES = ("abc_score", "kendall")
VERSION = 4
AGGREGATE = {"arc_e2g_score": "mean"}
FILL = {"arc_e2g_score": 0}
PARAMS = {}


def compute(inputs) -> pd.DataFrame:
    """ARC-E2G of each pair from its ``abc_score`` and ``kendall`` (RNA data only)."""
    pairs = inputs.pairs
    if "kendall" not in pairs:
        return pd.DataFrame(index=pd.RangeIndex(len(pairs)))
    score = arc.integrate(pairs["abc_score"].to_numpy(), pairs["kendall"].to_numpy())
    return pd.DataFrame({"arc_e2g_score": score})
