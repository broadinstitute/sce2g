"""Held-out accuracy of E2G feature sets on the three K562 datasets, with models trained on Xu.

python accuracy.py OUT [train=all] NAME=feature,feature,... [NAME=...]

With train=all the models are fitted on the CRISPR pairs of the three datasets pooled (each
pair once per dataset, chromosomes still held out), instead of Xu's alone.

For each feature set, logistic regressions on Xu's CRISPR pairs leave out one chromosome at a time
(sce2g.train.fit, as the v3 models were trained), and every dataset's pairs get the score of the
model fitted without their chromosome (the full model where there is none). The AUPRC of these
held-out scores on the paper's 9,686 CRISPR pairs (evaluate.crispr_scores and benchmark) is
reported per dataset, without and with the TPM >= 1 gate of the multiome models, with paired
differences from the first set. Stores: OUT/DATASET/store (feature stores of the paper-peak runs;
extra columns are tables added with Store.add_features). Writes OUT/accuracy/<names>.tsv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from common import CRISPR, DATASETS, ROOT

from sce2g import evaluate, model, reference, train
from sce2g.abc import io
from sce2g.store import Store

TRAIN = "K562_Xu"
KEYS = ["chr", "start", "end", "gene_id"]


def held_out(store: Store, fit: train.Fit, table: pd.DataFrame) -> pd.DataFrame:
    """The store's pairs with the score of the model fitted without their chromosome."""
    pairs = store.table(table)
    x = np.log(np.abs(pairs[table["feature"]].to_numpy(np.float64)) + fit.epsilon)
    scores = model._probability(x, fit.coef, fit.intercept)
    for chrom, (coef, intercept) in fit.cv.items():
        rows = (pairs["chr"] == chrom).to_numpy()
        scores[rows] = model._probability(x[rows], coef, intercept)
    out = pairs[KEYS].copy()
    out["score"] = scores
    tpm = store.features(["rna_tpm"])["rna_tpm"].to_numpy()
    out["gated"] = np.where(tpm >= 1, scores, 0.0)
    return out


def main(out, *sets):
    out = Path(out)
    pooled = sets[0] == "train=all"
    sets = sets[1:] if pooled else sets
    feature_sets = dict(s.split("=", 1) for s in sets)
    feature_sets = {name: columns.split(",") for name, columns in feature_sets.items()}
    crispr = train.read_crispr(ROOT / CRISPR)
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
        fit = train.fit(pd.concat(parts, ignore_index=True), table)
        print(
            f"{name}: " + ", ".join(f"{f} {c:+.3f}" for f, c in zip(columns, fit.coef, strict=True))
        )
        for dataset, store in stores.items():
            scores = held_out(store, fit, table)
            pairs = evaluate.crispr_scores(scores, crispr, genes, ["score", "gated"])
            pairs = pairs.set_index(["dataset", "name"])
            if frames[dataset] is None:
                frames[dataset] = pairs[["Regulated"]].copy()
            frames[dataset][name] = pairs["score"]
            frames[dataset][f"{name} gated"] = pairs["gated"]
    rows = []
    for dataset, frame in frames.items():
        for suffix in ("", " gated"):
            columns = [f"{name}{suffix}" for name in feature_sets]
            bench = evaluate.benchmark(frame.fillna(0).reset_index(), columns)
            rows.append(bench.assign(dataset=dataset, gate=bool(suffix)))
    table = pd.concat(rows, ignore_index=True)
    folder = out / "accuracy"
    folder.mkdir(parents=True, exist_ok=True)
    stem = "+".join(feature_sets) + (".pooled" if pooled else "")
    table.to_csv(folder / f"{stem}.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250)
    columns = ["dataset", "gate", "score", "AUPRC", "AUPRC_low", "AUPRC_high", "delta_AUPRC",
               "delta_AUPRC_low", "delta_AUPRC_high", "precision"]  # fmt: skip
    print(table[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
