"""Number and summed activity of other elements within 5 kb of each element."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from sce2g.abc import _intervals

COLUMNS = ("numNearbyEnhancers", "sumNearbyEnhancers")
NEEDS = ("pairs", "elements", "chrom_sizes")
VERSION = 1
AGGREGATE = {"numNearbyEnhancers": "max", "sumNearbyEnhancers": "max"}
FILL = {"numNearbyEnhancers": 0, "sumNearbyEnhancers": 0}
PARAMS = {"distance": 5000}


def compute(inputs, distance: int = 5000) -> pd.DataFrame:
    """Number (missing when none) and summed activity of nearby elements."""
    counts = nearby(inputs.elements, inputs.pairs, inputs.chrom_sizes, distance=distance)
    rows = pd.Index(counts["name"]).get_indexer(inputs.pairs["name"])
    number = counts["numNearbyEnhancers"].to_numpy(np.int64)
    found = rows >= 0
    return pd.DataFrame(
        {
            "numNearbyEnhancers": pd.arrays.IntegerArray(np.where(found, number[rows], 0), ~found),
            "sumNearbyEnhancers": np.where(
                found, counts["sumNearbyEnhancers"].to_numpy(np.float64)[rows], np.nan
            ),
        }
    )


def nearby(
    elements: pd.DataFrame,
    pairs: pd.DataFrame,
    chrom_sizes: Mapping[str, int],
    *,
    distance: int = 5000,
) -> pd.DataFrame:
    """Number and summed ``activity_base`` of other elements within ``distance`` of each midpoint.

    Elements with no others nearby are left out.
    """
    mid = ((elements["start"] + elements["end"]) / 2).apply(np.int64).to_numpy()
    windows = pd.DataFrame({"chr": elements["chr"].to_numpy(), "start": mid, "end": mid})
    windows = _intervals.slop(windows, distance, chrom_sizes)
    others = pairs[["chr", "start", "end", "name", "activity_base"]].drop_duplicates()
    others = others.reset_index(drop=True)
    ia, ib = _intervals.overlap_pairs(windows, others)
    names = elements["name"].to_numpy()[ia]
    keep = names != others["name"].to_numpy()[ib]
    hits = pd.DataFrame(
        {"name": names[keep], "activity": others["activity_base"].to_numpy()[ib][keep]}
    )
    grouped = hits.groupby("name")["activity"]
    return pd.DataFrame(
        {"numNearbyEnhancers": grouped.size(), "sumNearbyEnhancers": grouped.sum()}
    ).reset_index()
