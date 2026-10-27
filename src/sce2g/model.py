"""E2G logistic-regression models: scores, quantile normalization and thresholds."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import special

from sce2g import reference

SCORE = "e2g_score"


@dataclass(frozen=True)
class Model:
    """A logistic regression on ``log(|feature| + epsilon)``, with per-chromosome CV models.

    ``params`` are the predictor parameters its features were computed with in training (e.g.
    ``{"anchor": "far"}``); predictions compute the features with the same ones.
    """

    name: str
    feature_table: pd.DataFrame
    coef: np.ndarray
    intercept: float
    epsilon: float
    score_threshold: float
    tpm_threshold: float
    cv: dict[str, tuple[np.ndarray, float]]
    qnorm_reference: pd.DataFrame
    params: dict = field(default_factory=dict)

    @property
    def features(self) -> list[str]:
        """Feature columns, in model order."""
        return self.feature_table["feature"].tolist()

    @property
    def scoring_table(self) -> pd.DataFrame:
        """The feature table, plus ``rna_tpm`` when the model has a TPM threshold."""
        if not self.tpm_threshold or "rna_tpm" in self.features:
            return self.feature_table
        tpm = {"feature": "rna_tpm", "input": "rna_tpm", "second_input": np.nan,
               "aggregate": "mean", "fill": 0, "label": "RNA pseudobulk TPM"}  # fmt: skip
        return pd.concat([self.feature_table, pd.DataFrame([tpm])], ignore_index=True)

    @classmethod
    def load(cls, model: str | Path) -> Model:
        """Load a model by name (see :func:`available`) or from a model directory."""
        path = Path(model)
        if not (path / "model.json").exists():
            models = reference.load().root / "models"
            path = models / str(model)
            if not (path / "model.json").exists():
                raise ValueError(
                    f"unknown model {model!r}: not a model directory nor a model in {models}; "
                    f"available: {', '.join(available()) or 'none'}"
                )
        spec = json.loads((path / "model.json").read_text())
        return cls(
            name=spec["name"],
            feature_table=pd.read_csv(path / "feature_table.tsv", sep="\t"),
            coef=np.array(spec["coef"]),
            intercept=spec["intercept"],
            epsilon=spec["epsilon"],
            score_threshold=spec["score_threshold"],
            tpm_threshold=spec["tpm_threshold"],
            cv={c: (np.array(m["coef"]), m["intercept"]) for c, m in spec["cv"].items()},
            qnorm_reference=pd.read_csv(path / "qnorm_reference.tsv.gz", sep="\t"),
            params=spec.get("params", {}),
        )

    def transform(self, features: pd.DataFrame) -> np.ndarray:
        """``log(|x| + epsilon)`` of the model features."""
        return np.log(np.abs(features.loc[:, self.features].to_numpy(np.float64)) + self.epsilon)

    def score(self, features: pd.DataFrame) -> np.ndarray:
        """Probability of a regulatory pair, as ``LogisticRegression.predict_proba``."""
        return _probability(self.transform(features), self.coef, self.intercept)

    def cv_score(self, features: pd.DataFrame) -> np.ndarray:
        """Scores from the model trained without each pair's chromosome.

        Chromosomes without such a model (e.g. chrY, or chromosomes absent from training) get the
        full model's scores.
        """
        x = self.transform(features)
        codes, chroms = pd.factorize(features["chr"])
        out = np.full(len(features), np.nan)
        for i, chrom in enumerate(chroms):
            rows = codes == i
            coef, intercept = self.cv.get(chrom, (self.coef, self.intercept))
            out[rows] = _probability(x[rows], coef, intercept)
        return out

    def qnorm(self, scores: np.ndarray) -> np.ndarray:
        """Scores mapped onto the reference distribution by quantile; zeros stay zero."""
        ref = self.qnorm_reference
        q = ref["quantile"].to_numpy(np.float64)
        order = np.argsort(q, kind="mergesort")
        x, y = q[order], ref["reference_score"].to_numpy(np.float64)[order]
        xnew = quantiles(scores)
        hi = np.clip(np.searchsorted(x, xnew), 1, len(x) - 1)
        lo = hi - 1
        slope = (y[hi] - y[lo]) / (x[hi] - x[lo])
        return (slope * (xnew - x[lo]) + y[lo]).clip(0)


def available() -> list[str]:
    """Names of the models in the reference directory (:func:`sce2g.reference.data_dir`)."""
    models = reference.load().root / "models"
    return sorted(p.name for p in models.iterdir() if p.is_dir()) if models.is_dir() else []


def quantiles(scores: np.ndarray) -> np.ndarray:
    """Average-rank quantiles of non-zero scores; zeros get quantile 0."""
    scores = pd.Series(np.asarray(scores, dtype=np.float64))
    ranks = scores.replace(0, np.nan).rank(method="average", na_option="top")
    out = ((ranks - 1) / (len(scores) - 1)).to_numpy()
    out[scores.to_numpy() == 0] = 0
    return out


def predict(features: pd.DataFrame, model: Model | str, *, cv: bool = False) -> pd.DataFrame:
    """Add ``e2g_score`` and ``e2g_score_qnorm`` (and ``_cv`` variants) to a feature table.

    Missing and infinite values are set to 0 first. When the table has ``rna_tpm`` and the model
    a TPM threshold, quantile-normalized scores of genes below it are set to 0.
    """
    model = model if isinstance(model, Model) else Model.load(model)
    out = fill(features)
    out[SCORE] = model.score(out)
    out[f"{SCORE}_qnorm"] = model.qnorm(out[SCORE].to_numpy())
    if cv:
        out[f"{SCORE}_cv"] = model.cv_score(out)
        out[f"{SCORE}_cv_qnorm"] = model.qnorm(out[f"{SCORE}_cv"].to_numpy())
    if "rna_tpm" in out and model.tpm_threshold != 0:
        expressed = out["rna_tpm"].to_numpy() >= model.tpm_threshold
        for col in [f"{SCORE}_qnorm"] + ([f"{SCORE}_cv_qnorm"] if cv else []):
            out[col] = np.where(expressed, out[col].to_numpy(), 0.0)
    return out


def fill(features: pd.DataFrame) -> pd.DataFrame:
    """A copy of ``features`` with missing and infinite values set to 0 (columns are replaced)."""
    out = features.copy(deep=False)
    for col in out.columns:
        values = out[col]
        if values.dtype.kind == "f":
            array = values.to_numpy()
            bad = ~np.isfinite(array)
            if bad.any():
                array = array.copy()
                array[bad] = 0
                out[col] = array
        elif values.hasnans:
            out[col] = values.fillna(0)
    return out


def threshold(
    pred: pd.DataFrame, cutoff: float, score_column: str, *, include_self_promoter: bool = True
) -> pd.DataFrame:
    """Pairs scoring at least ``cutoff``; promoters are dropped unless they are self-promoters."""
    kept = pred[pred[score_column] >= cutoff]
    promoter = kept["element_class"] == "promoter"
    if include_self_promoter:
        return kept[~promoter | kept["is_self_promoter"].astype(bool)]
    return kept[~promoter]


def _probability(x: np.ndarray, coef: np.ndarray, intercept: float) -> np.ndarray:
    return special.expit((x @ coef[:, None]).ravel() + intercept)
