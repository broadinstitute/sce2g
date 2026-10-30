"""ENCODE marks put on a reference dataset's scale, then added as encode_abc.py adds them.

python encode_qnorm.py ROOT DATASET FEATURES REFERENCE

Each track of FEATURES (encode_features.py's element table) is mapped onto the same track of
REFERENCE (K562_Xu's, whose elements the models are trained on): an element's average rank among
the dataset's elements gives a fraction (rank - 1) / (n - 1), and its new value is the reference's
quantile at that fraction, as ABC's qnorm puts activity on K562's scale. The reference mapped onto
itself is unchanged. The mapped tracks, abc_h3k27ac and arc_h3k27ac are added to ROOT/DATASET/store
with the suffix _q (tables encode_q and encode_abc_q).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from encode_abc import add
from scipy.stats import rankdata

from sce2g.store import Store


def qnorm(values, reference):
    """`values` mapped by rank onto the distribution of `reference`."""
    return np.quantile(reference, (rankdata(values) - 1) / (len(values) - 1))


def main(root, dataset, features, reference):
    tracks, reference = pd.read_parquet(features), pd.read_parquet(reference)
    for c in tracks.columns.drop(["chr", "start", "end"]):
        mapped = qnorm(tracks[c].to_numpy(), reference[c].to_numpy())
        print(f"{c}: zeros {np.mean(tracks[c] == 0):.3f} -> {np.mean(mapped == 0):.3f}, "
              f"median {tracks[c].median():.3g} -> {np.median(mapped):.3g}")  # fmt: skip
        tracks[c] = mapped
    add(Store(Path(root) / dataset / "store"), tracks, suffix="_q")


if __name__ == "__main__":
    main(*sys.argv[1:])
