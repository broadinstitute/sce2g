"""Number of candidate elements between an element and its gene's TSS."""

import numpy as np
import pandas as pd

from sce2g.features import GENE

COLUMNS = ("numCandidateEnhGene",)
NEEDS = ("pairs",)
VERSION = 1
AGGREGATE = {"numCandidateEnhGene": "max"}
FILL = {"numCandidateEnhGene": 0}
PARAMS = {}


def compute(inputs) -> pd.DataFrame:
    """Rank of each element among its gene's elements, outward from the TSS."""
    return pd.DataFrame({"numCandidateEnhGene": rank(inputs.pairs)})


def rank(pairs: pd.DataFrame) -> np.ndarray:
    """Rank of each element among the elements of its gene, counted outward from the TSS.

    Elements whose midpoint is at the TSS get 0.
    """
    gene, _ = pd.factorize(pairs[GENE])
    mid = ((pairs["start"] + pairs["end"]) / 2).astype("int").to_numpy()
    tss = pairs["TargetGeneTSS"].to_numpy()
    order = np.lexsort((mid, gene))
    g, m, t = gene[order], mid[order], tss[order]
    first = np.r_[True, g[1:] != g[:-1]]
    group = np.cumsum(first) - 1
    starts = np.flatnonzero(first)
    down = (m > t).astype(np.int64)
    up = (m < t).astype(np.int64)
    down_rank = np.cumsum(down)
    down_rank -= np.r_[0, down_rank][starts][group]
    up_rank = np.cumsum(up[::-1])[::-1]
    up_rank -= np.r_[up_rank, 0][np.r_[starts[1:], len(g)]][group]
    out = np.zeros(len(g), np.int64)
    out[order] = np.where(down == 1, down_rank, np.where(up == 1, up_rank, 0))
    return out
