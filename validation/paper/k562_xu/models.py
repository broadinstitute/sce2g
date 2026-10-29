"""PLAN.md 1.2: the paper's v3 models in sce2g, scored on the paper's own K562 Xu features.

python models.py ROOT OUT

Converts the paper's pickled models, compares them with the reference models, then scores the
features of the paper's genome-wide predictions and compares every score column.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark import RUN

from sce2g import legacy, model

MODELS = "Users/sheth/sc-E2G/models"
SCORES = {
    "e2g_score": "E2G.Score",
    "e2g_score_cv": "E2G.Score.cv",
    "e2g_score_qnorm": "E2G.Score.qnorm",
    "e2g_score_cv_qnorm": "E2G.Score.cv.qnorm",
}


def compare_models(converted: model.Model, reference: model.Model) -> float:
    """Largest difference between the coefficients of two models (full and CV)."""
    diffs = [
        np.abs(converted.coef - reference.coef).max(),
        abs(converted.intercept - reference.intercept),
    ]
    assert converted.cv.keys() == reference.cv.keys()
    for chrom, (coef, intercept) in converted.cv.items():
        diffs += [
            np.abs(coef - reference.cv[chrom][0]).max(),
            abs(intercept - reference.cv[chrom][1]),
        ]
    assert converted.features == reference.features
    assert (converted.score_threshold, converted.tpm_threshold) == (
        reference.score_threshold,
        reference.tpm_threshold,
    )
    return float(max(diffs))


def main(root, out):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ("multiome_powerlaw_v3", "scATAC_powerlaw_v3"):
        converted = model.Model.load(
            legacy.convert_model(root / MODELS / name, out / "models" / name)
        )
        print(
            f"{name}: largest coefficient difference from the reference model "
            f"{compare_models(converted, model.Model.load(name)):.3g}"
        )
        path = root / RUN / "K562_Xu_pl" / name / "encode_e2g_predictions.tsv.gz"
        columns = ["chr", "start", "end", "TargetGene", "RNA_pseudobulkTPM", *SCORES.values()]
        columns += [c for c in pd.read_csv(path, sep="\t", nrows=0).columns
                    if legacy.column(c) in converted.features]  # fmt: skip
        paper = pd.read_csv(path, sep="\t", usecols=columns, engine="pyarrow")
        features = legacy.rename(paper.drop(columns=list(SCORES.values())))
        ours = model.predict(features, converted, cv=True)
        for column, old in SCORES.items():
            diff = np.abs(ours[column].to_numpy() - paper[old].to_numpy())
            rows.append({"model": name, "score": column, "pairs": len(diff),
                         "max_abs_diff": float(np.nanmax(diff)), "n_over_1e-6": int((diff > 1e-6).sum()),
                         "nan_paper": int(paper[old].isna().sum()), "nan_sce2g": int(ours[column].isna().sum())})  # fmt: skip
    table = pd.DataFrame(rows)
    table.to_csv(out / "scores.tsv", sep="\t", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
