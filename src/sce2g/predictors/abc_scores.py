"""ABC model columns of each pair: scores, contact, distance and activity."""

import numpy as np
import pandas as pd

from sce2g.abc import score

COLUMNS = (
    "abc_score", "abc_numerator", "abc_denominator", "powerlaw_abc_score", "distance",
    "element_activity", "promoter_atac_rpkm_quantile", "element_atac_normalized", "promoter_dhs_rpkm_quantile",
    "element_dhs_normalized", "promoter_h3k27ac_rpkm_quantile", "element_h3k27ac_normalized",
    "promoter_activity_quantile", "hic_contact",
    "contact",
)  # fmt: skip
NEEDS = ("pairs",)
VERSION = 3
AGGREGATE = dict.fromkeys(COLUMNS, "mean") | {"abc_score": "sum"}
FILL = dict.fromkeys(COLUMNS, 0)
PARAMS = {}
CACHE = False  # read from the stored inputs; caching would only copy them


def compute(inputs) -> pd.DataFrame:
    """The ABC columns present in the pairs table, with the numerator and denominator.

    Without Hi-C, ``powerlaw_abc_score`` is ``abc_score``.
    """
    pairs = inputs.pairs
    out = pd.DataFrame({c: pairs[c].to_numpy() for c in COLUMNS if c in pairs})
    if "abc_score" in pairs and "powerlaw_abc_score" not in pairs:
        out["powerlaw_abc_score"] = pairs["abc_score"].to_numpy()
    if "contact" in pairs:
        numerator = pairs["element_activity"].to_numpy(float) * pairs["contact"].to_numpy(float)
        groups = score.gene_groups(pairs)
        n_groups = groups.max() + 1 if len(groups) else 0
        sums = np.append(score._group_sums()(numerator, groups, n_groups), np.nan)
        out["abc_numerator"] = numerator
        out["abc_denominator"] = sums[groups]
    return out
