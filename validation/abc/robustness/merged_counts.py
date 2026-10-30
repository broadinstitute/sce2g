"""Counts of the merged elements given to summit-split pairs, so they do not scale with depth.

python merged_counts.py SPLIT_ROOT BASE_ROOT DATASET

Each pair of SPLIT_ROOT/DATASET/store (summit-split elements) takes the element-count features of
the pairs of BASE_ROOT/DATASET/store (default elements) of the same gene whose elements overlap it
(mean): n_elements_between_merged and n_nearby_elements_merged. Added as table `merged` to the
split store.
"""

import sys
from pathlib import Path

import pandas as pd

from sce2g.store import Store

KEYS = ["chr", "start", "end", "gene_id"]
COUNTS = ["n_elements_between", "n_nearby_elements"]


def main(split_root, base_root, dataset):
    base = Store(Path(base_root) / dataset / "store")
    keys = pd.read_parquet(base.root / "pairs.parquet", columns=KEYS)
    counts = base.features(COUNTS)
    table = keys.assign(**{f"{c}_merged": counts[c].to_numpy() for c in COUNTS})
    split = Store(Path(split_root) / dataset / "store")
    added = split.add_features(table, "merged", aggregate="mean")
    print(f"{dataset}: added {added}")


if __name__ == "__main__":
    main(*sys.argv[1:])
