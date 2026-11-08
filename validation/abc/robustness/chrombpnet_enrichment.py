"""Motif clusters and attributions of functional vs other CRISPR elements (chrombpnet_plan.md, step 2).

python chrombpnet_enrichment.py PAIRS_PARQUET CONTRIBUTIONS INSTANCES

Exploratory: it uses the evaluation labels. The CRISPR elements of PAIRS_PARQUET (accuracy.py's
pairs, one store) are functional when one of their pairs is positive. For each motif cluster of
INSTANCES (positive and negative patterns, without the non-canonical classes) and each family of
chrombpnet_features.FAMILIES: the share of functional and of other elements with a hit, and the
log2 odds ratio with a bootstrap 95 % interval over elements. For the attributions of
CONTRIBUTIONS and the motif counts: the AUROC of functional against other elements.
"""

import sys

import numpy as np
import pandas as pd
from chrombpnet_features import (
    ELEMENT,
    FAMILIES,
    NON_CANONICAL,
    attributions,
    motif_features,
    positive_hits,
    read_instances,
)
from scipy.stats import rankdata

from sce2g.abc import _intervals

N_BOOT = 1000


def auroc(y: np.ndarray, x: np.ndarray) -> float:
    """Probability that a functional element scores above another (ties 1/2)."""
    ranks = rankdata(x)
    n1 = y.sum()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def log2_odds(y: np.ndarray, hit: np.ndarray) -> float:
    """log2 odds ratio of a hit in functional against other elements, with 0.5 added to each cell."""
    a, b = (hit & y).sum() + 0.5, (~hit & y).sum() + 0.5
    c, d = (hit & ~y).sum() + 0.5, (~hit & ~y).sum() + 0.5
    return float(np.log2(a * d / (b * c)))


def main(pairs_parquet, contributions, instances):
    pairs = pd.read_parquet(
        pairs_parquet, columns=["store", "chrom", "chromStart", "chromEnd", "Regulated"]
    )
    pairs = pairs[pairs["store"] == pairs["store"].iloc[0]]
    elements = pairs.groupby(["chrom", "chromStart", "chromEnd"], as_index=False)["Regulated"].any()
    elements = elements.set_axis([*ELEMENT, "functional"], axis=1)
    y = elements["functional"].to_numpy()
    raw = read_instances(instances)
    hits = raw[~raw["name"].isin(NON_CANONICAL)][[*ELEMENT, "name"]].drop_duplicates()
    hits = hits.reset_index(drop=True)
    ia, ib = _intervals.overlap_pairs(elements[ELEMENT], hits)
    found = pd.DataFrame({"element": ia, "name": hits["name"].to_numpy()[ib]}).drop_duplicates()
    groups = {name: (name,) for name in sorted(hits["name"].unique())}
    groups |= {f"family {family}": names for family, names in FAMILIES.items()}
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
    rows = []
    for label, names in groups.items():
        hit = np.isin(np.arange(len(y)), found.loc[found["name"].isin(names), "element"].unique())
        values = [log2_odds(y[i], hit[i]) for i in boots]
        rows.append({
            "cluster": label, "functional": hit[y].mean(), "other": hit[~y].mean(),
            "log2_odds": log2_odds(y, hit), "low": np.quantile(values, 0.025),
            "high": np.quantile(values, 0.975),
        })  # fmt: skip
    table = pd.DataFrame(rows).sort_values("log2_odds", ascending=False)
    pd.set_option("display.width", 200)
    print(f"{y.sum()} functional and {(~y).sum()} other CRISPR elements")
    print(table.round(3).to_string(index=False))
    features = pd.concat(
        [attributions(contributions, elements), motif_features(elements, positive_hits(raw))],
        axis=1,
    )
    for column in [
        "element_attr_pos_sum",
        "element_attr_max",
        "element_n_motif_hits",
        "element_n_motifs",
    ]:
        x = features[column].to_numpy()
        values = [auroc(y[i], x[i]) for i in boots]
        print(f"{column}: AUROC {auroc(y, x):.3f} [{np.quantile(values, 0.025):.3f}, "
              f"{np.quantile(values, 0.975):.3f}]")  # fmt: skip


if __name__ == "__main__":
    main(*sys.argv[1:])
