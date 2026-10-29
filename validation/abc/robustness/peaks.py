"""MACS3 peak sets of the robustness panel.

python peaks.py OUT DATASET PEAK_SET [THREADS]

PEAK_SET is one of common.CALLED: MACS3 on all fragments at p 0.1 (`macs3`, sce2g's default) or
p 0.01 (`macs3_p01`), on a random half of the fragments (`sub50_s1`, `sub50_s2`), or on the
fragments of a random half of the barcodes (`half_a`, `half_b`). Writes
OUT/DATASET/peaks/PEAK_SET.narrowPeak.gz.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from common import CALLED, SUBCALLS, chrom_sizes, fragments, peak_file

from sce2g import elements
from sce2g.abc import io, peaks


def subset(frags: elements.Fragments, peak_set: str) -> elements.Fragments:
    """The fragments a peak set is called on."""
    if "_sub50_" in peak_set:  # e.g. half_a_sub50_s1: half of the fragments of half_a
        half, sub = peak_set.split("_sub50_")
        return subset(subset(frags, half), f"sub50_{sub}")
    if peak_set.startswith("sub50"):
        rng = np.random.default_rng(int(peak_set[-1]))
        return frags.take(rng.random(len(frags.starts)) < 0.5)
    if peak_set.startswith("half"):
        order = np.random.default_rng(0).permutation(len(frags.barcodes))
        half = order[: len(order) // 2] if peak_set == "half_a" else order[len(order) // 2 :]
        return frags.take(np.isin(frags.barcode_codes, half))
    return frags


def main(out, dataset, peak_set, threads="4"):
    if peak_set not in CALLED + SUBCALLS:
        raise SystemExit(f"{peak_set}: not one of {', '.join(CALLED + SUBCALLS)}")
    sizes = chrom_sizes(dataset)
    frags = subset(elements.read_fragments(fragments(dataset), sizes), peak_set)
    chroms = pd.Categorical.from_codes(frags.chrom_codes, frags.chroms)
    called = peaks.call_fragments(
        chroms, frags.starts, frags.ends, name=peak_set, threads=int(threads),
        pvalue=0.01 if peak_set == "macs3_p01" else 0.1,
    )  # fmt: skip
    path = peak_file(Path(out), dataset, peak_set)
    path.parent.mkdir(parents=True, exist_ok=True)
    called[io.NARROWPEAK].to_csv(path, sep="\t", header=False, index=False)
    print(f"{dataset} {peak_set}: {len(frags.starts)} fragments, {len(called)} peak rows")


if __name__ == "__main__":
    main(*sys.argv[1:])
