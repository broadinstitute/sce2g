"""ABC model columns of each pair: scores, contact, distance and activity."""

import pandas as pd

COLUMNS = (
    "ABC.Score", "ABC.Numerator", "ABC.Denominator", "powerlaw.Score", "distance",
    "activity_base", "normalized_atac_prom", "normalized_atac_enh", "normalized_dhs_prom",
    "normalized_dhs_enh", "normalized_h3k27ac_prom", "normalized_h3k27ac_enh",
    "TargetGenePromoterActivityQuantile", "powerlaw_contact", "hic_contact",
    "hic_contact_pl_scaled_adj",
)  # fmt: skip
NEEDS = ("pairs",)
VERSION = 1
AGGREGATE = dict.fromkeys(COLUMNS, "mean") | {"ABC.Score": "sum"}
FILL = dict.fromkeys(COLUMNS, 0)
PARAMS = {}
CACHE = False  # read from the stored inputs; caching would only copy them


def compute(inputs) -> pd.DataFrame:
    """The ABC columns present in the pairs table."""
    pairs = inputs.pairs
    out = pd.DataFrame({c: pairs[c].to_numpy() for c in COLUMNS if c in pairs})
    if "ABC.Score.Numerator" in pairs:
        out["ABC.Numerator"] = pairs["ABC.Score.Numerator"].to_numpy()
        out["ABC.Denominator"] = (pairs["ABC.Score"] / pairs["ABC.Score.Numerator"]).to_numpy()
    return out
