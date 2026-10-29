"""The paper-peak feature store of a dataset, rebuilt on summit-split elements.

python split_store.py OUT DATASET [THREADS] [no_qnorm]

As the stores of the accuracy runs (predict.cluster on the paper's fragments, RNA and MACS2 peaks,
models multiome and scATAC power-law v3), with abc_pairs.candidates (summit split) building the
candidate elements, so that every feature, Kendall included, is computed on the split elements;
with no_qnorm, the activity is the RPM (abc_pairs.raw). Writes OUT/DATASET/store.
"""

import contextlib
import sys
from functools import partial
from pathlib import Path
from unittest import mock

import abc_pairs
from common import fragments, peak_file, rna

from sce2g import predict
from sce2g import rna as _rna
from sce2g.abc import activity, io, regions

MODELS = ("multiome_powerlaw_v3", "scATAC_powerlaw_v3")
N_STRONGEST = 150_000


def main(out, dataset, threads="6", normalization="qnorm"):
    out = Path(out)
    counts = _rna.read_counts(rna(dataset))
    peaks = io.read_narrowpeak(peak_file(out, dataset, "paper_macs2"))
    with contextlib.ExitStack() as patches:
        split = partial(abc_pairs.candidates, n_strongest=N_STRONGEST)
        patches.enter_context(mock.patch.object(regions, "candidates", split))
        if normalization == "no_qnorm":
            patches.enter_context(mock.patch.object(activity, "normalize", abc_pairs.raw))
        result = predict.cluster(
            fragments(dataset), rna_counts=counts, name=f"{dataset}_pl", models=MODELS,
            peaks=peaks, cv=True, store=out / dataset / "store", threads=int(threads),
        )  # fmt: skip
    print(f"{dataset}: {len(result.cells)} cells; store {out / dataset / 'store'}")


if __name__ == "__main__":
    main(*sys.argv[1:])
