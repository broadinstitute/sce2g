"""ARC-E2G with the calibrated Kendall: the ABC score combined with ``kendall_z_*``."""

import pandas as pd

from sce2g import arc

COLUMNS = ("arc_z_trans", "arc_z_far_cis")
NEEDS = ("pairs",)
USES = ("abc_score", "kendall_z_trans", "kendall_z_far_cis")
VERSION = 1
AGGREGATE = dict.fromkeys(COLUMNS, "mean")
FILL = dict.fromkeys(COLUMNS, 0)
PARAMS = {}


def compute(inputs) -> pd.DataFrame:
    """ARC-E2G of each pair from its ``abc_score`` and ``kendall_z_<null>`` (RNA data only)."""
    pairs = inputs.pairs
    out = pd.DataFrame(index=pd.RangeIndex(len(pairs)))
    for column in COLUMNS:
        z = column.replace("arc_z", "kendall_z")
        if z in pairs:
            out[column] = arc.integrate(pairs["abc_score"].to_numpy(), pairs[z].to_numpy())
    return out
