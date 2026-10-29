"""PLAN.md 1.3 (run): sce2g on the paper's K562 Xu inputs with the paper's MACS2 peaks.

python stages.py ROOT OUT [THREADS]

Writes the feature store (OUT/store) and every model's predictions at full precision
(OUT/predictions_<model>.parquet); compare.py compares them with the paper's tables.
"""

import sys
import time
from pathlib import Path

from benchmark import RUN

from sce2g import predict, rna
from sce2g.abc import io

DATA = "Projects/scE2G/data/K562_260122/K562_Xu"
MODELS = ("multiome_powerlaw_v3", "scATAC_powerlaw_v3")


def main(root, out, threads="8"):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    counts = rna.read_counts(root / DATA / "rna_count_matrix.csv.gz")
    print(
        f"RNA: {len(counts.genes)} genes x {len(counts.cells)} cells, {counts.matrix.sum():.0f} UMIs"
    )
    peaks = io.read_narrowpeak(root / RUN / "K562_Xu_pl/Peaks/macs2_peaks.narrowPeak.sorted")
    print(f"peaks: {len(peaks)} ({time.perf_counter() - start:.0f} s)")
    result = predict.cluster(
        root / DATA / "atac_fragments.tsv.gz",
        rna_counts=counts,
        name="K562_Xu_pl",
        models=MODELS,
        peaks=peaks,
        cv=True,
        store=out / "store",
        threads=int(threads),
    )
    print(
        f"predicted in {time.perf_counter() - start:.0f} s: {result.fragment_count} fragments, "
        f"{len(result.cells)} cells, {result.umi_count} UMIs"
    )
    genes = result.genes
    print(
        f"genes: {len(genes)}, in the RNA matrix {int(genes['gene_is_in_rna'].sum())}; "
        f"Kendall pairs {len(result.kendall)}, with a correlation "
        f"{int(result.kendall['kendall'].notna().sum())}"
    )
    for name, pred in result.predictions.items():
        pred.to_parquet(out / f"predictions_{name}.parquet")
        print(f"{name}: {len(pred)} pairs, {len(result.thresholded[name])} links")


if __name__ == "__main__":
    main(*sys.argv[1:])
