"""Number of TSS regions between an element and its gene's TSS."""

import numpy as np
import pandas as pd

from sce2g.abc import _intervals

COLUMNS = ("numTSSEnhGene",)
NEEDS = ("pairs", "tss")
VERSION = 1
AGGREGATE = {"numTSSEnhGene": "max"}
FILL = {"numTSSEnhGene": 0}
PARAMS = {"anchor": "midpoint"}
ANCHORS = ("far", "near", "midpoint", "start", "end")


def compute(inputs, anchor: str = "midpoint") -> pd.DataFrame:
    """Number of TSS regions between each element (at ``anchor``) and its TSS."""
    return pd.DataFrame({"numTSSEnhGene": count(inputs.pairs, inputs.tss, anchor=anchor)})


def count(
    pairs: pd.DataFrame, tss_regions: pd.DataFrame, *, anchor: str = "midpoint"
) -> np.ndarray:
    """Number of TSS regions overlapping the span between each element and its gene's TSS.

    ``anchor`` is the element position the span starts from: ``"midpoint"``, ``"near"`` (the
    element edge closer to the TSS), ``"start"``, ``"end"`` or ``"far"`` (legacy: the edge farther
    from the TSS, so TSS regions within the element count too).
    """
    if anchor not in ANCHORS:
        raise ValueError(f"anchor must be one of {ANCHORS}, not {anchor!r}")
    starts, ends = pairs["start"].to_numpy(), pairs["end"].to_numpy()
    mid = ((pairs["start"] + pairs["end"]) / 2).astype("int").to_numpy()
    tss = pairs["TargetGeneTSS"].to_numpy()
    upstream_gene = tss < mid
    if anchor == "far":
        start = np.where(upstream_gene, tss, starts)
        end = np.where(upstream_gene, ends, (mid + pairs["distance"].to_numpy()).astype("int"))
    else:
        position = {
            "near": np.where(upstream_gene, starts, ends),
            "midpoint": mid,
            "start": starts,
            "end": ends,
        }[anchor]
        start, end = np.minimum(position, tss), np.maximum(position, tss)
    spans = pd.DataFrame({"chr": pairs["chr"].to_numpy(), "start": start, "end": end})
    return _count(spans, tss_regions)


def _count(spans: pd.DataFrame, regions: pd.DataFrame) -> np.ndarray:
    """Number of ``regions`` overlapping each span."""
    out = np.zeros(len(spans), np.int64)
    by_chrom = dict(_intervals.by_chrom(regions))
    for chrom, idx in _intervals.by_chrom(spans):
        if chrom in by_chrom:
            sub = regions.iloc[by_chrom[chrom]]
            starts, ends = _intervals._padded(
                spans["start"].to_numpy()[idx], spans["end"].to_numpy()[idx]
            )
            out[idx] = _intervals.count_overlaps(
                np.sort(sub["start"].to_numpy()), np.sort(sub["end"].to_numpy()), starts, ends
            )
    return out
