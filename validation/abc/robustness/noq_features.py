"""ABC and ARC-E2G without the quantile normalization of activity, from a store (qnorm_plan.md).

python noq_features.py STORE

A store keeps each element's ATAC RPM (`element_atac_rpm`) next to its activity, the RPM
rank-mapped onto the K562 reference (`element_activity`). ABC is recomputed as activity x contact
over the gene's sum of the same, self-promoters 1 (sce2g.abc.score.scores), and ARC-E2G with the
pair's Kendall correlation (sce2g.arc.integrate). From `element_activity` they must give the store's
abc_score and arc_e2g_score (printed as a check); from `element_atac_rpm` they are added as table
`no_qnorm`: abc_score_noq and, with RNA, arc_e2g_score_noq.
"""

import sys

import numpy as np
import pandas as pd

from sce2g import arc
from sce2g.abc import score
from sce2g.store import Store

KEYS = ["chr", "start", "end", "gene_id"]


def abc(activity: np.ndarray, pairs: pd.DataFrame) -> np.ndarray:
    """ABC of the pairs with ``activity`` per pair."""
    numerator = activity * pairs["contact"].to_numpy(np.float64)
    return score.scores(
        numerator, score.gene_groups(pairs), pairs["is_self_promoter"].to_numpy(bool)
    )


def max_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Largest absolute difference, NaN equal to NaN."""
    both = np.isnan(a) & np.isnan(b)
    return float(np.nanmax(np.where(both, 0.0, np.abs(a - b))))


def main(path):
    store = Store(path)
    columns = [*KEYS, "element_id", "gene_tss", "contact", "is_self_promoter", "element_activity"]
    pairs = pd.read_parquet(store.root / "pairs.parquet", columns=[*columns, "abc_score"])
    elements = pd.read_parquet(
        store.root / "elements.parquet", columns=["element_id", "element_atac_rpm"]
    )
    rpm = elements.set_index("element_id")["element_atac_rpm"].reindex(pairs["element_id"])
    check = abc(pairs["element_activity"].to_numpy(np.float64), pairs)
    diff = max_difference(check, pairs["abc_score"].to_numpy())
    print(f"{path}: abc_score recomputed, max |diff| {diff:.3g}")
    table = pairs[KEYS].assign(abc_score_noq=abc(rpm.to_numpy(np.float64), pairs))
    kendall = store.features(["kendall"])
    if "kendall" in kendall:
        k = kendall["kendall"].to_numpy()
        stored = store.features(["arc_e2g_score"])["arc_e2g_score"].to_numpy()
        diff = max_difference(arc.integrate(check, k), stored)
        print(f"arc_e2g_score recomputed, max |diff| {diff:.3g}")
        table["arc_e2g_score_noq"] = arc.integrate(table["abc_score_noq"].to_numpy(), k)
    aggregate = {"abc_score_noq": "sum", "arc_e2g_score_noq": "mean"}
    added = store.add_features(
        table, "no_qnorm", aggregate={c: aggregate[c] for c in table.columns[len(KEYS) :]}
    )
    print(f"added {added}")


if __name__ == "__main__":
    main(*sys.argv[1:])
