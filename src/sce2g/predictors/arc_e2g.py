"""Kendall correlation of element accessibility with gene expression, and the ARC-E2G score."""

import pandas as pd

from sce2g.features import GENE

COLUMNS = ("Kendall", "ARC.E2G.Score")
NEEDS = ("pairs", "arc")
VERSION = 1
AGGREGATE = {"Kendall": "max", "ARC.E2G.Score": "mean"}
FILL = {"Kendall": 0, "ARC.E2G.Score": 0}
PARAMS = {}
CACHE = False  # read from the stored inputs; caching would only copy them


def compute(inputs) -> pd.DataFrame:
    """Kendall correlation and ARC-E2G score of each pair (RNA data only)."""
    return from_arc(inputs, COLUMNS)


def from_arc(inputs, columns) -> pd.DataFrame:
    """``columns`` of ``inputs.arc`` for each pair, matched on element name and gene."""
    if inputs.arc is None:
        return pd.DataFrame(index=pd.RangeIndex(len(inputs.pairs)))
    key = ["name", GENE]
    arc = inputs.arc.set_index(key)
    rows = arc.index.get_indexer(pd.MultiIndex.from_frame(inputs.pairs[key]))
    return pd.DataFrame(
        {c: arc[c].reset_index(drop=True).reindex(rows).to_numpy() for c in columns}
    )
