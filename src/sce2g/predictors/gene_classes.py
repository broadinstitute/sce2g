"""Gene classes of each pair's gene: ubiquitous expression and promoter class."""

import pandas as pd

from sce2g.features import GENE

COLUMNS = ("is_ubiquitous_uniform", "P2PromoterClass")
NEEDS = ("pairs", "gene_classes")
VERSION = 1
AGGREGATE = dict.fromkeys(COLUMNS, "max")
FILL = dict.fromkeys(COLUMNS, 0)
PARAMS = {}


def compute(inputs) -> pd.DataFrame:
    """Gene classes of each pair's gene."""
    classes = inputs.gene_classes
    if classes is None:
        return pd.DataFrame(index=pd.RangeIndex(len(inputs.pairs)))
    rows = pd.Index(classes[GENE]).get_indexer(inputs.pairs[GENE])
    return pd.DataFrame(
        {
            c: classes[c].reset_index(drop=True).reindex(rows).to_numpy()
            for c in COLUMNS
            if c in classes
        }
    )
