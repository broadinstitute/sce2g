"""ENCODE chromatin features, and ABC with H3K27ac in its activity, added to a pipeline output.

python encode_abc.py ROOT DATASET FEATURES [KENDALL_FLOOR]

FEATURES is the element table of encode_features.py (chr, start, end and one column per track).
Its columns are added to ROOT/DATASET/store as table `encode` (by element overlap; the mean for
signals, the max for peaks; 0 without a match). With them, as bulk ABC defines activity:
`abc_h3k27ac` = sqrt(element_activity x h3k27ac) x contact over the gene's sum of the same, self
promoters 1 (sce2g.abc.score.scores), and `arc_h3k27ac`, its ARC-E2G with the pair's Kendall
(arc.integrate). The contact is the store's (power law or Hi-C). Added as table `encode_abc`,
unless FEATURES has no h3k27ac (ENCODE has none of Jurkat). With KENDALL_FLOOR, the table of
kendall_floor.py for the same pairs, also `arc_zf_h3k27ac`: ARC-E2G with the floored far-cis z
(kendall_zf_far_cis) instead of the Kendall; pairs without a z keep their ABC.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sce2g import arc
from sce2g.abc import score
from sce2g.store import Store

KEYS = ["chr", "start", "end", "gene_id"]


def main(root, dataset, features, kendall_floor=None):
    store = Store(Path(root) / dataset / "store")
    tracks = pd.read_parquet(features)
    columns = [c for c in tracks.columns if c not in ("chr", "start", "end")]
    store.add_features(
        tracks, "encode", aggregate={c: "max" if c.endswith("peak") else "mean" for c in columns},
        fill=dict.fromkeys(columns, 0.0),
    )  # fmt: skip
    if "h3k27ac" not in columns:
        print(f"{dataset}: added {columns}; no h3k27ac, so no abc_h3k27ac, arc_h3k27ac")
        return
    pairs = pd.read_parquet(store.root / "pairs.parquet")
    values = store.features(["h3k27ac", "kendall"])
    activity = np.sqrt(pairs["element_activity"].to_numpy(float) * values["h3k27ac"].to_numpy())
    abc = score.scores(
        activity * pairs["contact"].to_numpy(float), score.gene_groups(pairs),
        pairs["is_self_promoter"].to_numpy(bool),
    )  # fmt: skip
    table = pairs[KEYS].assign(
        abc_h3k27ac=abc, arc_h3k27ac=arc.integrate(abc, values["kendall"].to_numpy())
    )
    if kendall_floor is not None:
        z = pd.read_parquet(kendall_floor, columns=[*KEYS, "kendall_zf_far_cis"])
        z = pairs[KEYS].merge(z, on=KEYS, how="left")["kendall_zf_far_cis"].to_numpy()
        table["arc_zf_h3k27ac"] = arc.integrate(abc, z)
    added = table.columns[len(KEYS) :]
    store.add_features(
        table, "encode_abc", aggregate=dict.fromkeys(added, "mean") | {"abc_h3k27ac": "sum"}
    )
    print(f"{dataset}: added {columns} and {', '.join(added)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
