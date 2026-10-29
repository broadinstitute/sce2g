"""Consensus elements: regions in at least 2 of the 4 element sets called within a barcode half.

python consensus.py OUT DATASET HALF [THREADS]

HALF is half_a or half_b. Its four sub-call element sets (common.SUBCALLS, written by
abc_pairs.py) give the consensus regions, which are scored as abc_pairs.py scores an element set,
with activity from all fragments. Writes OUT/DATASET/abc/consensus/HALF.{elements,pairs}.parquet.
"""

import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from abc_pairs import COLUMNS, run
from common import SUBCALLS, chrom_sizes, fragments, peak_file

from sce2g import elements
from sce2g.abc import _intervals, io, regions

MIN_SUPPORT = 2
MIN_WIDTH = 500  # as the summit windows


def consensus(
    sets: list[pd.DataFrame], chrom_sizes, min_support: int = MIN_SUPPORT
) -> pd.DataFrame:
    """Regions covered by at least ``min_support`` of the interval tables ``sets``.

    Pieces shorter than half of ``MIN_WIDTH`` are dropped and the others widened to
    ``MIN_WIDTH`` around their center, then merged.
    """
    events = pd.concat(
        [pd.DataFrame({"chr": s["chr"], "pos": s["start"], "step": 1}) for s in sets]
        + [pd.DataFrame({"chr": s["chr"], "pos": s["end"], "step": -1}) for s in sets]
    )
    out = []
    for chrom, e in events.groupby("chr"):
        steps = e.groupby("pos")["step"].sum().sort_index()
        pos, depth = steps.index.to_numpy(), steps.cumsum().to_numpy()
        keep = depth[:-1] >= min_support
        out.append(pd.DataFrame({"chr": chrom, "start": pos[:-1][keep], "end": pos[1:][keep]}))
    pieces = _intervals.merge(_intervals.sort(pd.concat(out, ignore_index=True), chrom_sizes))
    pieces = pieces[pieces["end"] - pieces["start"] >= MIN_WIDTH // 2]
    mid = (pieces["start"] + pieces["end"]) // 2
    size = pieces["chr"].map(chrom_sizes)
    pieces = pieces.assign(
        start=np.maximum(np.minimum(pieces["start"], mid - MIN_WIDTH // 2), 0),
        end=np.minimum(np.maximum(pieces["end"], mid + MIN_WIDTH // 2), size),
    )
    return _intervals.merge(_intervals.sort(pieces, chrom_sizes))


def main(out, dataset, half, threads="4"):
    out = Path(out)
    sizes = chrom_sizes(dataset)
    calls = [c for c in SUBCALLS if c.startswith(half)]
    sets = [pd.read_parquet(out / dataset / "abc/abc" / f"{c}.elements.parquet") for c in calls]
    fixed = consensus(sets, sizes).astype({"start": np.int64, "end": np.int64})
    frags = elements.read_fragments(fragments(dataset), sizes)
    peaks = io.read_narrowpeak(peak_file(out, dataset, half))
    with mock.patch.object(regions, "candidates", return_value=fixed):
        abc = run(frags, peaks, 150_000, name=dataset, chrom_sizes=sizes, threads=int(threads))
    folder = out / dataset / "abc" / "consensus"
    folder.mkdir(parents=True, exist_ok=True)
    abc.enhancers.to_parquet(folder / f"{half}.elements.parquet")
    abc.pred[COLUMNS].to_parquet(folder / f"{half}.pairs.parquet")
    counts = [len(s) for s in sets]
    print(
        f"{dataset} {half}: sub-call elements {counts}, consensus {len(fixed)}, pairs {len(abc.pred)}"
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
