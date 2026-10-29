"""Calibrated Kendall features (S1) added to the accuracy stores.

python s2_features.py OUT_ACCURACY OUT_ROBUSTNESS DATASET

From kendall_background.py's cis pairs on the paper's peaks
(OUT_ROBUSTNESS/DATASET/specificity/kendall/paper_macs2.pairs.parquet), each element-gene pair of the
store takes the largest z_gene of the peaks overlapping its element for the same gene, as
arc.max_kendall takes the largest Kendall (`kendall_z`); `arc_z` combines it with ABC as ARC-E2G
combines Kendall (arc.integrate); `kendall_zpos` is kendall_z clipped at 0 (models take
log(|x| + 0.01), which would read a strong anti-correlation as evidence); `kendall_broad` is 1
for pairs whose element overlaps a broad peak. Added to OUT_ACCURACY/DATASET/store as table `s1`.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sce2g import arc, evaluate
from sce2g.abc import _intervals
from sce2g.store import Store

KEYS = ["chr", "start", "end", "gene_id"]


def main(accuracy, robustness, dataset):
    store = Store(Path(accuracy) / dataset / "store")
    cis = pd.read_parquet(
        Path(robustness) / dataset / "specificity/kendall/paper_macs2.pairs.parquet"
    )
    pairs = store.table(evaluate.feature_table(["abc_score"], store))
    keys = pairs[KEYS].reset_index(drop=True)
    z = arc.max_kendall(keys, cis[KEYS].assign(kendall=cis["z_gene"]))
    broad = cis.loc[cis["broad"], ["chr", "start", "end"]].drop_duplicates()
    flagged = _intervals.overlaps_any(keys, broad)
    table = keys.assign(
        kendall_z=z,
        kendall_zpos=np.clip(z, 0, None),
        arc_z=arc.integrate(pairs["abc_score"].to_numpy(), z),
        kendall_broad=flagged.astype(float),
    )
    added = store.add_features(
        table, "s1", aggregate={"kendall_z": "max", "kendall_zpos": "max", "arc_z": "mean",
                   "kendall_broad": "max"},
        fill={"kendall_z": 0.0, "kendall_zpos": 0.0, "kendall_broad": 0.0},
    )  # fmt: skip
    print(f"{dataset}: added {added}; pairs with a z {np.isfinite(z).mean():.3f}, "
          f"broad {flagged.mean():.4f}")  # fmt: skip


if __name__ == "__main__":
    main(*sys.argv[1:])
