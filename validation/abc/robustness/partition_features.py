"""Shares of an element's scores among its candidate genes (partition_plan.md, step 1).

python partition_features.py STORE

The candidate genes of an element are the expressed genes (rna_tpm >= 1, the gate of the multiome
models) with a TSS less than 500 kb away (Valgardson et al. 2026). A candidate pair's share of a
score is its score over the sum of its element's candidate pairs; other pairs get 0. Adds table
`partition` to STORE: arc_share (arc_e2g_score), abc_share (abc_score, with the store's contact:
power law or Hi-C) and contact_share (contact; a control, a distance share under the power law).
"""

import sys

import numpy as np
import pandas as pd

from sce2g.store import Store

KEYS = ["chr", "start", "end", "gene_id"]
WINDOW = 500_000
SHARES = {"arc_share": "arc_e2g_score", "abc_share": "abc_score", "contact_share": "contact"}


def shares(values: np.ndarray, element: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """``values`` over their sum among the candidate pairs of each element; 0 elsewhere."""
    v = np.where(candidate, values, 0.0)
    total = pd.Series(v).groupby(element).transform("sum").to_numpy()
    return np.divide(v, total, out=np.zeros_like(v), where=total > 0)


def main(path):
    store = Store(path)
    columns = [*KEYS, "element_id", "distance", "abc_score", "contact"]
    pairs = pd.read_parquet(store.root / "pairs.parquet", columns=columns)
    pairs = pd.concat([pairs, store.features(["arc_e2g_score", "rna_tpm"])], axis=1)
    candidate = (pairs["rna_tpm"] >= 1).to_numpy() & (pairs["distance"] < WINDOW).to_numpy()
    element = pairs["element_id"].to_numpy()
    table = pairs[KEYS].assign(
        **{
            name: shares(pairs[score].to_numpy(np.float64), element, candidate)
            for name, score in SHARES.items()
        }
    )
    added = store.add_features(table, "partition", aggregate="max", fill=0.0)
    print(f"{path}: added {added}; {candidate.mean():.3f} of the pairs are candidates")


if __name__ == "__main__":
    main(*sys.argv[1:])
