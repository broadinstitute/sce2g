"""RNA expression of each pair's gene: mean log-normalized expression, pseudobulk TPM, detection."""

import pandas as pd

from sce2g.predictors import arc_e2g

COLUMNS = ("rna_mean_log_norm", "rna_tpm", "rna_pct_cells")
NEEDS = ("pairs", "arc")
VERSION = 2
AGGREGATE = dict.fromkeys(COLUMNS, "mean")
FILL = dict.fromkeys(COLUMNS, 0)
PARAMS = {}
CACHE = False  # read from the stored inputs; caching would only copy them


def compute(inputs) -> pd.DataFrame:
    """RNA metrics of each pair's gene (RNA data only)."""
    return arc_e2g.from_arc(inputs, COLUMNS)
