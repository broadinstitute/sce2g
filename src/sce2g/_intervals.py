"""Interval overlaps within groups (chromosome and target gene)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sce2g.abc import _intervals

_SPAN = np.int64(1) << np.int64(32)


def overlap_by_gene(
    a: pd.DataFrame, b: pd.DataFrame, key: str = "TargetGeneEnsembl_ID"
) -> tuple[np.ndarray, np.ndarray]:
    """Row pairs of ``a`` and ``b`` on the same chromosome and gene (``key``) whose intervals overlap.

    Ordered by ``a`` row (within each group) then ``b`` start.
    """
    n = len(a)
    chrom, _ = pd.factorize(pd.concat([a["chr"], b["chr"]], ignore_index=True))
    gene, genes = pd.factorize(pd.concat([a[key], b[key]], ignore_index=True))
    offset = (chrom.astype(np.int64) * (len(genes) + 1) + gene + 1) * _SPAN
    starts = np.concatenate([a["start"].to_numpy(np.int64), b["start"].to_numpy(np.int64)])
    ends = np.concatenate([a["end"].to_numpy(np.int64), b["end"].to_numpy(np.int64)])
    starts, ends = _intervals._padded(starts, ends)
    starts, ends = starts + offset, ends + offset
    return _overlaps(starts[:n], ends[:n], starts[n:], ends[n:])


def _overlaps(a_s, a_e, b_s, b_e) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(b_s, kind="stable")
    bs, be = b_s[order], b_e[order]
    reach = np.maximum.accumulate(be) if len(be) else be
    lo = np.searchsorted(reach, a_s, side="right")
    hi = np.searchsorted(bs, a_e, side="left")
    count = np.maximum(hi - lo, 0)
    rows = np.repeat(np.arange(len(a_s)), count)
    cand = lo[rows] + np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    keep = be[cand] > a_s[rows]
    return rows[keep], order[cand[keep]]
