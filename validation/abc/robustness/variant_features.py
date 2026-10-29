"""ABC variants of the robustness screen as model features in the accuracy stores.

python variant_features.py OUT_ACCURACY OUT_ROBUSTNESS VARIANT [VARIANT ...]

Each variant's ABC on the paper's peaks (OUT_ROBUSTNESS/DATASET/abc/VARIANT/paper_macs2.pairs.parquet)
is mapped to the store's pairs of the same gene by element overlap (summed, as the models aggregate
ABC; 0 without a match): `abc_VARIANT`, and its ARC-E2G with the pair's Kendall (arc.integrate):
`arc_VARIANT`. Added to each store as table `variant_VARIANT`.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from common import DATASETS

from sce2g import _intervals, arc
from sce2g.store import Store

KEYS = ["chr", "start", "end", "gene_id"]


def main(accuracy, robustness, *variants):
    for dataset in DATASETS:
        store = Store(Path(accuracy) / dataset / "store")
        pairs = pd.read_parquet(store.root / "pairs.parquet", columns=KEYS)
        kendall = store.features(["kendall"])["kendall"].to_numpy()
        for variant in variants:
            path = Path(robustness) / dataset / "abc" / variant / "paper_macs2.pairs.parquet"
            scored = pd.read_parquet(path, columns=[*KEYS, "abc_score"])
            ia, ib = _intervals.overlap_by_gene(pairs, scored)
            abc = np.bincount(ia, scored["abc_score"].to_numpy()[ib], len(pairs))
            table = pairs.assign(
                **{f"abc_{variant}": abc, f"arc_{variant}": arc.integrate(abc, kendall)}
            )
            added = store.add_features(table, f"variant_{variant}", aggregate="mean", fill=0.0)
            print(
                f"{dataset} {variant}: added {added}; matched {np.mean(np.bincount(ia, minlength=len(pairs)) > 0):.3f}"
            )


if __name__ == "__main__":
    main(*sys.argv[1:])
