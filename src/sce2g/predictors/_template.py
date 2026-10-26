"""Template predictor: copy this file to start a new one (see docs/predictors.md).

This example computes the distance from each element to its gene's TSS in kb. Replace the
constants and ``compute``, list the module in ``MODULES`` in ``predictors/__init__.py`` and add a
test in ``tests/test_predictors.py``.
"""

import numpy as np
import pandas as pd

COLUMNS = ("template_distance_kb",)  # the columns this predictor computes; unique names
NEEDS = ("pairs",)  # Inputs fields it reads: pairs, elements, tss, chrom_sizes, genes, kendall
VERSION = 1  # increase when the results change, so feature stores recompute them
AGGREGATE = {"template_distance_kb": "mean"}  # how CRISPR overlaps combine several pairs
FILL = {"template_distance_kb": 0}  # value for pairs without one (a number or "mean")
PARAMS = {"scale": 1000}  # parameters and their defaults; recorded in the feature store
USES = ()  # optional: columns of other predictors it reads, added to inputs.pairs


def compute(inputs, scale: int = 1000) -> pd.DataFrame:
    """Distance from each element's midpoint to its gene's TSS, in units of ``scale`` bp."""
    pairs = inputs.pairs
    mid = (pairs["start"].to_numpy() + pairs["end"].to_numpy()) / 2
    return pd.DataFrame(
        {"template_distance_kb": np.abs(mid - pairs["gene_tss"].to_numpy()) / scale}
    )
