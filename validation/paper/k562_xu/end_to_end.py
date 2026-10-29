"""PLAN.md 1.4: sce2g's own K562 Xu run (MACS3 peaks) on the paper's benchmark, and retrained models.

python end_to_end.py ROOT RESULTS OUT [STORE...]

RESULTS is the `sce2g run` results folder of K562 Xu; models retrained on it with `sce2g train`
are read from OUT/models. Further feature stores (e.g. stages.py's, with the paper's peaks) are
benchmarked alongside.
"""

import json
import sys
from pathlib import Path

import pandas as pd
from benchmark import CRISPR

from sce2g import evaluate, model, reference, train
from sce2g.abc import io
from sce2g.store import Store

MODELS = ("multiome_powerlaw_v3", "scATAC_powerlaw_v3")
COLUMNS = ["e2g_score_cv_qnorm", "e2g_score_qnorm"]


def scores(root: Path, m: model.Model) -> pd.DataFrame:
    """All pairs of a results folder with the features and scores of ``m``, held-out ones too."""
    return model.predict(Store(root).table(m.scoring_table, m.params), m, cv=True)


def main(root, results, out, *stores):
    root, out = Path(root), Path(out)
    crispr = train.read_crispr(root / CRISPR)
    genes = io.read_genes(reference.load().tss)
    tables = []
    for run in (results, *stores):
        for name in MODELS:
            pairs = evaluate.crispr_scores(
                scores(Path(run), model.Model.load(name)), crispr, genes, COLUMNS
            )
            tables.append(evaluate.benchmark(pairs, COLUMNS).assign(model=name, run=str(run)))
    bench = pd.concat(tables, ignore_index=True)
    bench.to_csv(out / "benchmark.tsv", sep="\t", index=False)
    print("benchmark (paper: multiome 0.6255 / 0.550, ATAC 0.5870 / 0.518)")
    print(
        bench[["run", "model", "score", "AUPRC", "AUPRC_low", "AUPRC_high", "precision"]].to_string(
            index=False
        )
    )

    rows = []
    for name in MODELS:
        shipped = model.Model.load(name)
        fitted = json.loads((out / "models" / name / "model.json").read_text())
        held_out = pd.read_csv(out / "models" / name / "training_predictions.tsv.gz", sep="\t")
        held_out = held_out[held_out["e2g_score"].notna()]
        y = held_out["Regulated"].astype(bool)
        rows.append({"model": name, "feature": "(held-out AUPRC, training pairs)",
                     "shipped": None, "fitted": train.auprc(y, held_out["e2g_score"])})  # fmt: skip
        for feature, a, b in zip(shipped.features, shipped.coef, fitted["coef"], strict=True):
            rows.append({"model": name, "feature": feature, "shipped": a, "fitted": b})
        rows.append({"model": name, "feature": "intercept", "shipped": shipped.intercept,
                     "fitted": fitted["intercept"]})  # fmt: skip
    coefficients = pd.DataFrame(rows)
    coefficients.to_csv(out / "coefficients.tsv", sep="\t", index=False)
    print(coefficients.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
