"""Megamap ABC with calibrated Kendall (E18 + S2) added to the accuracy stores.

python combined_features.py OUT_ACCURACY

`arc_megamap_z` combines each pair's megamap ABC (megamap_features.py, table `megamap`) with its
calibrated Kendall z (s2_features.py, table `s1`) as ARC-E2G combines ABC and Kendall
(arc.integrate). Added to each store as table `combined`.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from common import DATASETS

from sce2g import arc
from sce2g.store import Store

KEYS = ["chr", "start", "end", "gene_id"]


def main(accuracy):
    for dataset in DATASETS:
        store = Store(Path(accuracy) / dataset / "store")
        keys = pd.read_parquet(store.root / "pairs.parquet", columns=KEYS)
        features = store.features(["abc_megamap", "kendall_z"])
        z = features["kendall_z"].to_numpy(float)
        z[z == 0] = np.nan  # pairs without a test were stored with z 0: keep their ABC, as arc_z
        table = keys.assign(arc_megamap_z=arc.integrate(features["abc_megamap"].to_numpy(), z))
        added = store.add_features(table, "combined", aggregate={"arc_megamap_z": "mean"})
        print(f"{dataset}: added {added}")


if __name__ == "__main__":
    main(*sys.argv[1:])
