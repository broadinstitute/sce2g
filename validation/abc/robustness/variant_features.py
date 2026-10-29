"""ABC variants of the robustness screen as model features in the accuracy stores.

python variant_features.py OUT_ACCURACY OUT_ROBUSTNESS [max] VARIANT [VARIANT ...]

Each variant's ABC on the paper's peaks (OUT_ROBUSTNESS/DATASET/abc/VARIANT/paper_macs2.pairs.parquet)
is mapped to the store's pairs of the same gene by element overlap (summed, as the models aggregate
ABC; 0 without a match): `abc_VARIANT`, and its ARC-E2G with the pair's Kendall (arc.integrate):
`arc_VARIANT`. Added to each store as table `variant_VARIANT`. With max, each store pair takes the
largest ABC of the variant's overlapping elements instead (`abcmax_VARIANT`, `arcmax_VARIANT`,
table `variantmax_VARIANT`): split elements keep their own scores within a standard element.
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
    how = "max" if variants[0] == "max" else ""
    variants = variants[1:] if how else variants
    for dataset in DATASETS:
        store = Store(Path(accuracy) / dataset / "store")
        pairs = pd.read_parquet(store.root / "pairs.parquet", columns=KEYS)
        kendall = store.features(["kendall"])["kendall"].to_numpy()
        for variant in variants:
            path = Path(robustness) / dataset / "abc" / variant / "paper_macs2.pairs.parquet"
            scored = pd.read_parquet(path, columns=[*KEYS, "abc_score"])
            ia, ib = _intervals.overlap_by_gene(pairs, scored)
            if how:
                abc = np.zeros(len(pairs))
                np.maximum.at(abc, ia, scored["abc_score"].to_numpy()[ib])
            else:
                abc = np.bincount(ia, scored["abc_score"].to_numpy()[ib], len(pairs))
            table = pairs.assign(
                **{f"abc{how}_{variant}": abc, f"arc{how}_{variant}": arc.integrate(abc, kendall)}
            )
            added = store.add_features(table, f"variant{how}_{variant}", aggregate="mean", fill=0.0)
            print(
                f"{dataset} {variant}: added {added}; matched {np.mean(np.bincount(ia, minlength=len(pairs)) > 0):.3f}"
            )


if __name__ == "__main__":
    main(*sys.argv[1:])
