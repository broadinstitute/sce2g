"""Export the legacy scE2G models (sklearn 1.2.1 pickles) to sce2g's plain-text model directories.

Run with scikit-learn 1.2.1:
    pixi exec -s python=3.11 -s scikit-learn=1.2.1 -s "numpy<2" -- python validation/export_models.py LEGACY_MODELS OUT
"""

import json
import pickle
import shutil
import sys
from pathlib import Path


def coefficients(path: Path) -> dict:
    with open(path, "rb") as f:
        model = pickle.load(f)
    assert type(model).__name__ == "LogisticRegression"
    assert list(model.classes_) == [0, 1]
    return {
        "coef": [float(c) for c in model.coef_[0]],
        "intercept": float(model.intercept_[0]),
        "feature_names_in": [str(n) for n in getattr(model, "feature_names_in_", [])],
    }


def main(legacy: Path, out: Path) -> None:
    for model_dir in sorted(p for p in legacy.iterdir() if (p / "model.pkl").exists()):
        target = out / model_dir.name
        target.mkdir(parents=True, exist_ok=True)
        score = next(model_dir.glob("score_threshold_*")).name.removeprefix("score_threshold_")
        tpm = next(model_dir.glob("tpm_threshold_*"), None)
        cv = {
            p.stem.removeprefix("model_test_"): coefficients(p)
            for p in sorted((model_dir / "cv_models").glob("model_test_*.pkl"))
        }
        model = {
            "name": model_dir.name,
            "source": "scE2G b76d206 models/" + model_dir.name,
            "epsilon": 0.01,
            "score_threshold": float(score),
            "tpm_threshold": float(tpm.name.removeprefix("tpm_threshold_")) if tpm else 0.0,
            **coefficients(model_dir / "model.pkl"),
            "cv": cv,
        }
        (target / "model.json").write_text(json.dumps(model, indent=1) + "\n")
        for name in ("feature_table.tsv", "qnorm_reference.tsv.gz"):
            shutil.copyfile(model_dir / name, target / name)
        print(target, len(cv), "CV models")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
