"""Gradient-boosted trees against the logistic regression of accuracy.py, on the same features.

python gbm.py OUT NAME=feature,feature,... [NAME=...]

For each feature set, sklearn's HistGradientBoostingClassifier (PARAMS, fixed beforehand, on the
raw features) and accuracy.py's logistic regression are fitted on Xu's CRISPR pairs, leaving out
one chromosome at a time. Every dataset's pairs get the score of the model fitted without their
chromosome, AUPRC on the paper's CRISPR pairs, and that of the model fitted on all chromosomes,
AUPRC on the K562 screens of the validation CRISPR file (validation.py), with paired differences
from the first set's logistic regression. Writes OUT/accuracy/gbm/<names>.tsv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from accuracy import DATASETS, KEYS, TRAIN
from common import CRISPR, ROOT
from sklearn.ensemble import HistGradientBoostingClassifier
from validation import SCREENS, VALIDATION

from sce2g import evaluate, model, reference, train
from sce2g.abc import io
from sce2g.store import Store

PARAMS = {"learning_rate": 0.05, "max_iter": 200, "max_leaf_nodes": 8, "min_samples_leaf": 50,
          "l2_regularization": 1.0, "random_state": 0}  # fmt: skip


def gbm(x, y):
    """Probability function of a tree model fitted on ``x`` and ``y``."""
    fitted = HistGradientBoostingClassifier(**PARAMS).fit(x, y)
    return lambda z: fitted.predict_proba(z)[:, 1]


def logistic(coef, intercept, epsilon):
    """Probability function of a logistic regression of accuracy.py."""
    return lambda z: model._probability(np.log(np.abs(z) + epsilon), coef, intercept)


def held_out(chroms, x, full, cv):
    """Scores of the model fitted without each pair's chromosome, the full model where none."""
    scores = full(x)
    held = scores.copy()
    for chrom, predict in cv.items():
        rows = chroms == chrom
        if rows.any():
            held[rows] = predict(x[rows])
    return held, scores


def main(out, *sets):
    out = Path(out)
    feature_sets = {name: cols.split(",") for name, cols in (s.split("=", 1) for s in sets)}
    crispr = train.read_crispr(ROOT / CRISPR)
    screens = train.read_crispr(ROOT / VALIDATION).rename(columns={"Dataset": "dataset"})
    screens = screens[screens["CellType"] == "K562"]
    genes = io.read_genes(reference.load().tss)
    tested = pd.concat([train.with_gene_ids(t, genes)["gene_id"] for t in (crispr, screens)])
    stores = {d: Store(out / d / "store") for d in DATASETS}
    frames = {d: {} for d in DATASETS}
    for name, columns in feature_sets.items():
        table = evaluate.feature_table(columns, stores[TRAIN])
        keys = pd.read_parquet(stores[TRAIN].root / "pairs.parquet", columns=KEYS)
        features = pd.concat([keys, stores[TRAIN].features(columns)], axis=1)
        data = evaluate.crispr_data(features, crispr, genes, table)
        x, y = data[columns].to_numpy(np.float64), data["Regulated"].to_numpy(bool)
        chroms = data["chr"].to_numpy()
        fit = train.fit(data, table)
        models = {
            name: (logistic(fit.coef, fit.intercept, fit.epsilon),
                   {c: logistic(*m, fit.epsilon) for c, m in fit.cv.items()}),
            f"{name} gbm": (gbm(x, y), {c: gbm(x[chroms != c], y[chroms != c]) for c in fit.cv}),
        }  # fmt: skip
        for dataset, store in stores.items():
            pairs = store.table(table)
            pairs = pairs[pairs["gene_id"].isin(tested)].reset_index(drop=True)
            z = pairs[columns].to_numpy(np.float64)
            for label, (full, cv) in models.items():
                held, scores = held_out(pairs["chr"].to_numpy(), z, full, cv)
                for kind, truth, s in (("held_out", crispr, held), ("validation", screens, scores)):
                    hits = evaluate.crispr_scores(pairs[KEYS].assign(s=s), truth, genes, ["s"])
                    hits = hits.set_index(["dataset", "name"])
                    frame = frames[dataset].setdefault(kind, hits[["Regulated"]].copy())
                    frame[label] = hits["s"]
    rows = []
    for dataset, kinds in frames.items():
        for kind, frame in kinds.items():
            frame = frame.fillna(0).reset_index()
            parts = [("all", frame)]
            if kind == "validation":
                parts += [(s, frame[frame["dataset"] == s]) for s in SCREENS]
            labels = [c for c in frame if c not in ("dataset", "name", "Regulated")]
            for screen, part in parts:
                bench = evaluate.benchmark(part, labels)
                rows.append(bench.assign(dataset=dataset, pairs_set=kind, screen=screen))
    table = pd.concat(rows, ignore_index=True)
    folder = out / "accuracy" / "gbm"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / ("+".join(feature_sets) + ".tsv"), sep="\t", index=False)
    pd.set_option("display.width", 250)
    columns = ["dataset", "pairs_set", "screen", "score", "AUPRC", "AUPRC_low", "AUPRC_high",
               "delta_AUPRC", "delta_AUPRC_low", "delta_AUPRC_high"]  # fmt: skip
    print(table[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
