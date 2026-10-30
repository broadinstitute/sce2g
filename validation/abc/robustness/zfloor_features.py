"""Calibrated Kendall z with a floor on the null sd, from the phase-1 Kendall backgrounds.

python zfloor_features.py OUT_ACCURACY OUT_ROBUSTNESS DATASET

For each null (trans: specificity/kendall, far-cis: specificity/kendall_far_cis, both on the
paper's peaks), each tested pair's z = (Kendall - its gene's null mean) / sd, with sd the gene's
null sd (z) or its maximum with the median null sd over genes (zf, the floor). A store pair takes
the largest z of the peaks overlapping its element for the same gene (arc.max_kendall), and its
ARC-E2G combines that z with ABC (arc.integrate). Adds table `zfloor` to OUT_ACCURACY/DATASET/store:
kendall_z_far, arc_z_far, kendall_zf_trans, arc_zf_trans, kendall_zf_far, arc_zf_far.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sce2g import arc, evaluate
from sce2g.store import Store

KEYS = ["chr", "start", "end", "gene_id"]
NULLS = {"trans": "kendall", "far": "kendall_far_cis"}


def calibrated(cis, genes, floor):
    """z of each tested cis pair against its gene's null, with the sd floored at its median."""
    stats = genes.set_index("gene_id")
    sd = stats["null_sd"]
    sd = np.maximum(sd, sd.median()) if floor else sd
    rows = cis["gene_id"].to_numpy()
    return (cis["kendall"].to_numpy() - stats["null_mean"].reindex(rows).to_numpy()) / sd.reindex(
        rows
    ).to_numpy()


def main(accuracy, robustness, dataset):
    store = Store(Path(accuracy) / dataset / "store")
    pairs = store.table(evaluate.feature_table(["abc_score"], store))
    keys = pairs[KEYS].reset_index(drop=True)
    abc = pairs["abc_score"].to_numpy()
    columns = {}
    for null, folder in NULLS.items():
        base = Path(robustness) / dataset / "specificity" / folder
        cis = pd.read_parquet(base / "paper_macs2.pairs.parquet")
        genes = pd.read_parquet(base / "paper_macs2.genes.parquet")
        for floor, name in ((False, "z"), (True, "zf")):
            if null == "trans" and not floor:
                continue  # arc_z of s2_features.py
            z = arc.max_kendall(keys, cis[KEYS].assign(kendall=calibrated(cis, genes, floor)))
            columns[f"kendall_{name}_{null}"] = z
            columns[f"arc_{name}_{null}"] = arc.integrate(abc, z)
    table = keys.assign(**columns)
    added = store.add_features(
        table, "zfloor", aggregate={c: "max" if c.startswith("kendall") else "mean" for c in columns},
        fill={c: 0.0 for c in columns if c.startswith("kendall")},
    )  # fmt: skip
    print(f"{dataset}: added {added}")


if __name__ == "__main__":
    main(*sys.argv[1:])
