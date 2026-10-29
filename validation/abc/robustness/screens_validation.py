"""ABC variants on the K562 screens of the validation CRISPR file, which tune nothing.

python screens_validation.py OUT DATASET VARIANT [VARIANT ...]

The AUPRC of `abc_score` (max over overlapping elements, expressed genes, as metrics.py) on the
K562 pairs of the validation CRISPR file (DC-TAP, Xie, Klann, Morris, Reilly; none overlaps a
training pair), on the paper's peaks and on MACS3's, with paired differences from the first
variant on the same peaks. Writes OUT/DATASET/metrics/validation/<variants>.tsv.
"""

import sys
from pathlib import Path

import pandas as pd
from common import ROOT
from metrics import site_scores

from sce2g import evaluate, reference, train
from sce2g.abc import io

VALIDATION = (
    "Users/sheth/scE2G_analysis/2025_0129_gene_filtering/intersect_gene_universe/"
    "EPCrisprBenchmark_validation_data_GRCh38.intGENCODEv43.tsv.gz"
)
PEAK_SETS = ("paper_macs2", "macs3")


def main(out, dataset, *variants):
    out = Path(out)
    screens = train.read_crispr(ROOT / VALIDATION).rename(columns={"Dataset": "dataset"})
    screens = screens[screens["CellType"] == "K562"]
    genes = io.read_genes(reference.load().tss)
    tables = []
    for peak_set in PEAK_SETS:
        frame = None
        for variant in variants:
            pairs = pd.read_parquet(out / dataset / "abc" / variant / f"{peak_set}.pairs.parquet")
            scores = site_scores(
                pairs[pairs["gene_is_expressed"].astype(bool)], screens, genes, "max"
            )
            frame = scores[["Regulated"]].copy() if frame is None else frame
            frame[variant] = scores["abc_score"]
        table = evaluate.benchmark(frame.fillna(0).reset_index(), list(variants))
        tables.append(table.assign(dataset=dataset, set=peak_set))
    table = pd.concat(tables, ignore_index=True)
    folder = out / dataset / "metrics" / "validation"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / f"{'+'.join(variants)}.tsv", sep="\t", index=False)
    columns = ["set", "score", "pairs", "positives", "AUPRC", "AUPRC_low", "AUPRC_high",
               "delta_AUPRC", "delta_AUPRC_low", "delta_AUPRC_high"]  # fmt: skip
    print(table[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
