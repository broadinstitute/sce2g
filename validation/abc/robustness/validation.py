"""Accuracy of E2G feature sets on the K562 screens of the validation CRISPR file.

python validation.py OUT [train=all] NAME=feature,feature,... [NAME=...]

The models of accuracy.py, fitted on all training chromosomes, score every dataset's pairs; the
AUPRC is that of the K562 pairs of the validation CRISPR file, screens not in the training file
(DC-TAP, Xie, Klann, Morris, Reilly), pooled and for the two largest, scored as the paper's
benchmark, without and with the TPM >= 1 gate, with paired differences from the first set.
Nothing is tuned on them. Writes OUT/accuracy/validation/<names>.tsv.
"""

import dataclasses
import sys
from pathlib import Path

import pandas as pd
from accuracy import DATASETS, KEYS, MODEL_BANDS, TRAIN, held_out
from common import CRISPR, ROOT

from sce2g import evaluate, reference, train
from sce2g.abc import io
from sce2g.store import Store

VALIDATION = (
    "Users/sheth/scE2G_analysis/2025_0129_gene_filtering/intersect_gene_universe/"
    "EPCrisprBenchmark_validation_data_GRCh38.intGENCODEv43.tsv.gz"
)
SCREENS = ("K562_DC_TAP_Seq", "Xie")


def main(out, *sets):
    out = Path(out)
    pooled = sets[0] == "train=all"
    sets = sets[1:] if pooled else sets
    feature_sets = {name: cols.split(",") for name, cols in (s.split("=", 1) for s in sets)}
    crispr = train.read_crispr(ROOT / CRISPR)
    screens = train.read_crispr(ROOT / VALIDATION).rename(columns={"Dataset": "dataset"})
    screens = screens[screens["CellType"] == "K562"]
    genes = io.read_genes(reference.load().tss)
    stores = {d: Store(out / d / "store") for d in DATASETS}
    frames = dict.fromkeys(DATASETS)
    for name, columns in feature_sets.items():
        table = evaluate.feature_table(columns, stores[TRAIN])
        parts = []
        for dataset in DATASETS if pooled else [TRAIN]:
            keys = pd.read_parquet(stores[dataset].root / "pairs.parquet", columns=KEYS)
            features = pd.concat([keys, stores[dataset].features(columns)], axis=1)
            parts.append(evaluate.crispr_data(features, crispr, genes, table))
        full = dataclasses.replace(train.fit(pd.concat(parts, ignore_index=True), table), cv={})
        for dataset, store in stores.items():
            scores = held_out(store, [full], MODEL_BANDS["all"], table)
            pairs = evaluate.crispr_scores(scores, screens, genes, ["score", "gated"])
            pairs = pairs.set_index(["dataset", "name"])
            if frames[dataset] is None:
                frames[dataset] = pairs[["Regulated"]].copy()
            frames[dataset][name] = pairs["score"]
            frames[dataset][f"{name} gated"] = pairs["gated"]
    rows = []
    for dataset, frame in frames.items():
        frame = frame.fillna(0).reset_index()
        parts = [("all", frame)] + [(s, frame[frame["dataset"] == s]) for s in SCREENS]
        for suffix in ("", " gated"):
            columns = [f"{name}{suffix}" for name in feature_sets]
            for screen, part in parts:
                bench = evaluate.benchmark(part, columns)
                rows.append(bench.assign(dataset=dataset, gate=bool(suffix), screen=screen))
    table = pd.concat(rows, ignore_index=True)
    folder = out / "accuracy" / "validation"
    folder.mkdir(parents=True, exist_ok=True)
    stem = "+".join(feature_sets) + (".pooled" if pooled else "")
    table.to_csv(folder / f"{stem}.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250)
    columns = ["dataset", "screen", "gate", "score", "pairs", "positives", "AUPRC", "AUPRC_low",
               "AUPRC_high", "delta_AUPRC", "delta_AUPRC_low", "delta_AUPRC_high"]  # fmt: skip
    print(table[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
