"""K562-trained E2G feature sets on the validation cell lines, scored on their own CRISPR pairs.

python celltypes.py ROOT [lines=LINE,LINE] NAME=feature,feature,... [NAME=...]

Models are fitted on the CRISPR pairs of ROOT/K562_Xu/store (all chromosomes, as accuracy.py's
full models) and score ROOT/LINE/store of each validation line (common.LINES, pipeline outputs on
its own MACS3 peaks; lines= takes a subset). AUPRC on the line's pairs of the validation CRISPR
file (WTC11 pairs for both WTC11 samples), without and with the TPM >= 1 gate, with paired
differences from the first set. Writes ROOT/celltypes/<names>.tsv, and the CRISPR pairs with their
scores as <names>.pairs.parquet.
"""

import dataclasses
import sys
from pathlib import Path

import pandas as pd
from accuracy import KEYS, MODEL_BANDS, TRAIN, held_out
from common import CRISPR, LINES, ROOT
from validation import VALIDATION

from sce2g import evaluate, reference, train
from sce2g.abc import io
from sce2g.store import Store


def main(root, *sets):
    root = Path(root)
    lines = sets[0].removeprefix("lines=").split(",") if sets[0].startswith("lines=") else LINES
    sets = sets[1:] if sets[0].startswith("lines=") else sets
    feature_sets = {name: cols.split(",") for name, cols in (s.split("=", 1) for s in sets)}
    crispr = train.read_crispr(ROOT / CRISPR)
    screens = train.read_crispr(ROOT / VALIDATION).rename(columns={"Dataset": "dataset"})
    genes = io.read_genes(reference.load().tss)
    k562 = Store(root / TRAIN / "store")
    frames = dict.fromkeys(lines)
    for name, columns in feature_sets.items():
        table = evaluate.feature_table(columns, k562)
        keys = pd.read_parquet(k562.root / "pairs.parquet", columns=KEYS)
        features = pd.concat([keys, k562.features(columns)], axis=1)
        full = dataclasses.replace(
            train.fit(evaluate.crispr_data(features, crispr, genes, table), table), cv={}
        )
        for line in lines:
            cell_type = line.split("_")[0]
            truth = screens[screens["CellType"] == cell_type]
            scores = held_out(Store(root / line / "store"), [full], MODEL_BANDS["all"], table)
            hits = evaluate.crispr_scores(scores, truth, genes, ["score", "gated"])
            hits = hits.set_index(["dataset", "name"])
            if frames[line] is None:
                frames[line] = hits[["Regulated", "measuredGeneSymbol"]].copy()
            frames[line][name] = hits["score"]
            frames[line][f"{name} gated"] = hits["gated"]
    rows = []
    for line, frame in frames.items():
        for suffix in ("", " gated"):
            columns = [f"{name}{suffix}" for name in feature_sets]
            bench = evaluate.benchmark(frame.fillna(0).reset_index(), columns)
            rows.append(bench.assign(line=line, gate=bool(suffix)))
    table = pd.concat(rows, ignore_index=True)
    folder = root / "celltypes"
    folder.mkdir(parents=True, exist_ok=True)
    stem = "+".join(feature_sets)
    table.to_csv(folder / f"{stem}.tsv", sep="\t", index=False)
    pd.concat(frames, names=["line"]).reset_index().to_parquet(folder / f"{stem}.pairs.parquet")
    pd.set_option("display.width", 250)
    columns = ["line", "gate", "score", "pairs", "positives", "AUPRC", "AUPRC_low", "AUPRC_high",
               "delta_AUPRC", "delta_AUPRC_low", "delta_AUPRC_high"]  # fmt: skip
    print(table[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
