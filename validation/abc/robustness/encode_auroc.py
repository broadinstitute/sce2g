"""AUROC of the ENCODE element tracks on the paper's K562 CRISPR pairs, overall and at 10-50 kb.

PYTHONPATH=src:validation/abc/robustness python -s encode_auroc.py FEATURES STORE_ROOT DATASET

FEATURES is the OUT_DIR of encode_features.py. The pairs of STORE_ROOT/DATASET/store take the
tracks of their element; each CRISPR pair takes the largest value of the pairs overlapping it
(evaluate.crispr_scores, 0 without one). The AUROC (and the benchmark AUPRC) of each track, and of
ABC for reference, over all pairs and over those whose element is 10-50 kb from the TSS
(accuracy.BANDS). Writes FEATURES/DATASET.auroc.tsv.
"""

import sys
from pathlib import Path

import pandas as pd
from accuracy import BANDS
from common import CRISPR, ROOT
from sklearn.metrics import roc_auc_score

from sce2g import evaluate, reference, train
from sce2g.abc import io

KEYS = ["chr", "start", "end", "gene_id"]
BAND = "10k-50k"


def main(features, store_root, dataset):
    tracks = pd.read_parquet(Path(features) / f"{dataset}.parquet")
    columns = ["abc_score", *(c for c in tracks.columns if c not in KEYS)]
    pairs = pd.read_parquet(
        Path(store_root) / dataset / "store" / "pairs.parquet", columns=[*KEYS, "abc_score"]
    )
    pairs = pairs.merge(tracks, on=["chr", "start", "end"], how="left")
    crispr = train.read_crispr(ROOT / CRISPR)
    scored = evaluate.crispr_scores(pairs, crispr, io.read_genes(reference.load().tss), columns)
    tss = (scored["startTSS"] + scored["endTSS"]) / 2
    distance = ((scored["chromStart"] + scored["chromEnd"]) / 2 - tss).abs()
    low, high = BANDS[BAND]
    rows = []
    for band, part in (("all", scored), (BAND, scored[(distance >= low) & (distance < high)])):
        y = part["Regulated"].astype(bool).to_numpy()
        for column in columns:
            score = part[column].fillna(0).to_numpy()
            rows.append({"band": band, "score": column, "pairs": len(y), "positives": int(y.sum()),
                         "AUROC": roc_auc_score(y, score),
                         "AUPRC": evaluate.benchmark_auprc(y, score)})  # fmt: skip
    out = pd.DataFrame(rows)
    out.to_csv(Path(features) / f"{dataset}.auroc.tsv", sep="\t", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
