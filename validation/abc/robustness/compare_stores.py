"""Held-out accuracy of the same E2G feature sets on two sets of feature stores, paired.

python compare_stores.py OUT_A OUT_B NAME=feature,feature,...[|feature,...] [NAME=...]

For each feature set, accuracy.py's models (trained on Xu's CRISPR pairs, leaving out one
chromosome at a time) are fitted on the stores of OUT_A and on those of OUT_B (OUT/DATASET/store).
Every dataset's paper CRISPR pairs get both held-out scores, and the K562 pairs of the validation
CRISPR file both full-model scores (validation.py), benchmarked together so that the differences
B - A are paired. A set NAME=A_features|B_features gives the B stores their own columns (e.g. counts
of merged elements on summit-split stores). Writes OUT_B/accuracy/compare/<names>.tsv.
"""

import dataclasses
import sys
from pathlib import Path

import pandas as pd
from accuracy import DATASETS, KEYS, TRAIN, held_out
from common import CRISPR, ROOT
from validation import VALIDATION

from sce2g import evaluate, reference, train
from sce2g.abc import io
from sce2g.store import Store


def main(out_a, out_b, *sets):
    feature_sets = {}
    for name, cols in (s.split("=", 1) for s in sets):
        a, _, b = cols.partition("|")
        feature_sets[name] = {"A": a.split(","), "B": (b or a).split(",")}
    crispr = train.read_crispr(ROOT / CRISPR)
    screens = train.read_crispr(ROOT / VALIDATION).rename(columns={"Dataset": "dataset"})
    screens = screens[screens["CellType"] == "K562"]
    genes = io.read_genes(reference.load().tss)
    frames = {}
    for name, sides in feature_sets.items():
        for label, root in (("A", out_a), ("B", out_b)):
            columns = sides[label]
            stores = {d: Store(Path(root) / d / "store") for d in DATASETS}
            table = evaluate.feature_table(columns, stores[TRAIN])
            keys = pd.read_parquet(stores[TRAIN].root / "pairs.parquet", columns=KEYS)
            features = pd.concat([keys, stores[TRAIN].features(columns)], axis=1)
            fit = train.fit(evaluate.crispr_data(features, crispr, genes, table), table)
            fits = {
                "held_out": (fit, crispr),
                "validation": (dataclasses.replace(fit, cv={}), screens),
            }
            for dataset, store in stores.items():
                for kind, (model_fit, truth) in fits.items():
                    scores = held_out(store, model_fit, table)
                    hits = evaluate.crispr_scores(scores, truth, genes, ["score"])
                    hits = hits.set_index(["dataset", "name"])
                    frame = frames.setdefault((dataset, kind), hits[["Regulated"]].copy())
                    frame[f"{name} {label}"] = hits["score"]
    rows = []
    for (dataset, kind), frame in frames.items():
        frame = frame.fillna(0).reset_index()
        for name in feature_sets:
            bench = evaluate.benchmark(frame, [f"{name} A", f"{name} B"])
            rows.append(bench.assign(dataset=dataset, pairs_set=kind))
    table = pd.concat(rows, ignore_index=True)
    folder = Path(out_b) / "accuracy" / "compare"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / ("+".join(feature_sets) + ".tsv"), sep="\t", index=False)
    pd.set_option("display.width", 250)
    columns = ["dataset", "pairs_set", "score", "AUPRC", "AUPRC_low", "AUPRC_high", "delta_AUPRC",
               "delta_AUPRC_low", "delta_AUPRC_high"]  # fmt: skip
    print(table[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
