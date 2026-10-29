"""One element set for the three K562 datasets: regions in at least 2 of their `macs3` element sets.

python shared.py OUT DATASET [THREADS]

The shared regions come from the `macs3` element sets of K562_Xu, K562_Wang and K562_IGVF
(abc_pairs.py), as consensus.py builds them, and are scored on DATASET with activity from all its
fragments. Writes OUT/DATASET/abc/shared/shared.{elements,pairs}.parquet; metrics.py compares
them with the dataset's own element sets.
"""

import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from abc_pairs import COLUMNS, run
from common import DATASETS, chrom_sizes, fragments, peak_file
from consensus import consensus

from sce2g import elements
from sce2g.abc import io, regions


def main(out, dataset, threads="4"):
    out = Path(out)
    sizes = chrom_sizes(dataset)
    sets = [pd.read_parquet(out / d / "abc/abc/macs3.elements.parquet") for d in DATASETS]
    fixed = consensus(sets, sizes).astype({"start": np.int64, "end": np.int64})
    frags = elements.read_fragments(fragments(dataset), sizes)
    peaks = io.read_narrowpeak(peak_file(out, dataset, "macs3"))
    with mock.patch.object(regions, "candidates", return_value=fixed):
        abc = run(frags, peaks, 150_000, name=dataset, chrom_sizes=sizes, threads=int(threads))
    folder = out / dataset / "abc" / "shared"
    folder.mkdir(parents=True, exist_ok=True)
    abc.enhancers.to_parquet(folder / "shared.elements.parquet")
    abc.pred[COLUMNS].to_parquet(folder / "shared.pairs.parquet")
    counts = [len(s) for s in sets]
    print(f"{dataset}: macs3 elements {counts}, shared {len(fixed)}, pairs {len(abc.pred)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
