"""Number and summed activity of other elements within 5 kb of each element."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from sce2g.abc import _intervals

COLUMNS = ("n_nearby_elements", "nearby_activity")
NEEDS = ("pairs", "elements", "chrom_sizes")
VERSION = 2
AGGREGATE = {"n_nearby_elements": "max", "nearby_activity": "max"}
FILL = {"n_nearby_elements": 0, "nearby_activity": 0}
PARAMS = {"distance": 5000}


def compute(inputs, distance: int = 5000) -> pd.DataFrame:
    """Number (missing when none) and summed activity of nearby elements."""
    counts = nearby(inputs.elements, inputs.pairs, inputs.chrom_sizes, distance=distance)
    rows = pd.Index(counts["element_id"]).get_indexer(inputs.pairs["element_id"])
    number = counts["n_nearby_elements"].to_numpy(np.int64)
    found = rows >= 0
    return pd.DataFrame(
        {
            "n_nearby_elements": pd.arrays.IntegerArray(np.where(found, number[rows], 0), ~found),
            "nearby_activity": np.where(
                found, counts["nearby_activity"].to_numpy(np.float64)[rows], np.nan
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
    """Number and summed ``element_activity`` of other elements within ``distance`` of each midpoint.

    Elements with no others nearby are left out.
    """
    mid = ((elements["start"] + elements["end"]) / 2).apply(np.int64).to_numpy()
    windows = pd.DataFrame({"chr": elements["chr"].to_numpy(), "start": mid, "end": mid})
    windows = _intervals.slop(windows, distance, chrom_sizes)
    others = pairs[["chr", "start", "end", "element_id", "element_activity"]].drop_duplicates()
    others = others.reset_index(drop=True)
    ia, ib = _intervals.overlap_pairs(windows, others)
    names = elements["element_id"].to_numpy()[ia]
    keep = names != others["element_id"].to_numpy()[ib]
    hits = pd.DataFrame(
        {"element_id": names[keep], "activity": others["element_activity"].to_numpy()[ib][keep]}
    )
    grouped = hits.groupby("element_id")["activity"]
    return pd.DataFrame(
        {"n_nearby_elements": grouped.size(), "nearby_activity": grouped.sum()}
    ).reset_index()
