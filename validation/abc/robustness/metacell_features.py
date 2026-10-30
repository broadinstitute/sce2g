"""Metacell correlations (metacell_background.py) as model features in the accuracy stores.

python metacell_features.py OUT_ACCURACY OUT_ROBUSTNESS DATASET [PEAKS]

Each store pair takes the largest r and z of the peaks overlapping its element for the same gene
(arc.max_kendall), and ARC-E2G combines each with ABC (arc.integrate). Adds table `metacell` to
OUT_ACCURACY/DATASET/store: meta_r, meta_z_trans, meta_z_far, arc_meta_r, arc_meta_z_trans,
arc_meta_z_far.
"""

import sys
from pathlib import Path

import pandas as pd

from sce2g import arc, evaluate
from sce2g.store import Store

KEYS = ["chr", "start", "end", "gene_id"]
SCORES = {"meta_r": "r_meta", "meta_z_trans": "z_meta_trans", "meta_z_far": "z_meta_far"}


def main(accuracy, robustness, dataset, peak_set="paper_macs2"):
    store = Store(Path(accuracy) / dataset / "store")
    pairs = store.table(evaluate.feature_table(["abc_score"], store))
    keys = pairs[KEYS].reset_index(drop=True)
    abc = pairs["abc_score"].to_numpy()
    cis = pd.read_parquet(
        Path(robustness) / dataset / "specificity" / "metacell" / f"{peak_set}.pairs.parquet"
    )
    columns = {}
    for name, column in SCORES.items():
        value = arc.max_kendall(keys, cis[KEYS].assign(kendall=cis[column]))
        columns[name] = value
        columns[f"arc_{name}"] = arc.integrate(abc, value)
    added = store.add_features(
        keys.assign(**columns), "metacell",
        aggregate={c: "mean" if c.startswith("arc") else "max" for c in columns},
        fill={c: 0.0 for c in columns if not c.startswith("arc")},
    )  # fmt: skip
    print(f"{dataset}: added {added}")


if __name__ == "__main__":
    main(*sys.argv[1:])
