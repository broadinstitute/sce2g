"""AUPRC of the shared element set against each dataset's own element sets.

python shared_metrics.py OUT

For each K562 dataset: ABC on the paper's peaks, on its own MACS3 peaks and on the shared element
set (shared.py), scored on the paper's CRISPR pairs (max over the overlapping elements), with
paired differences from the paper's peaks. Writes OUT/shared_metrics.tsv.
"""

import sys
from pathlib import Path

import pandas as pd
from common import CRISPR, DATASETS, ROOT
from metrics import site_scores

from sce2g import evaluate, reference, train
from sce2g.abc import io

RUNS = {
    "paper_macs2": "abc/abc/paper_macs2",
    "macs3": "abc/abc/macs3",
    "shared": "abc/shared/shared",
}


def main(out):
    out = Path(out)
    crispr = train.read_crispr(ROOT / CRISPR)
    genes = io.read_genes(reference.load().tss)
    tables = []
    for dataset in DATASETS:
        frame = None
        for name, path in RUNS.items():
            pairs = pd.read_parquet(out / dataset / f"{path}.pairs.parquet")
            scores = site_scores(
                pairs[pairs["gene_is_expressed"].astype(bool)], crispr, genes, "max"
            )
            frame = scores[["Regulated"]].copy() if frame is None else frame
            frame[name] = scores["abc_score"]
        bench = evaluate.benchmark(frame.fillna(0).reset_index(), list(RUNS))
        tables.append(bench.assign(dataset=dataset))
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(out / "shared_metrics.tsv", sep="\t", index=False)
    columns = ["dataset", "score", "AUPRC", "delta_AUPRC", "delta_AUPRC_low", "delta_AUPRC_high"]
    print(table[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
