"""Model training on CRISPR-tested element-gene pairs: overlaps, LOCO fits, metrics, thresholds.

Metrics need scikit-learn (``pip install sce2g[train]``).
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sce2g import features as _features
from sce2g import model as _model
from sce2g.features import GENE

CRISPR_DROP = ["pair_uid", "merged_uid", "merged_start", "merged_end"]


def read_crispr(path) -> pd.DataFrame:
    """A CRISPR benchmark table (EPCrisprBenchmark format)."""
    crispr = pd.read_csv(path, sep="\t", float_precision="round_trip")
    return crispr.drop(columns=[c for c in CRISPR_DROP if c in crispr])


def crispr_overlap(
    features: pd.DataFrame,
    crispr: pd.DataFrame,
    feature_table: pd.DataFrame,
    tss: pd.DataFrame,
    *,
    fill: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """CRISPR pairs with the features of the predicted pairs overlapping them.

    Genes are matched by Ensembl ID: the CRISPR table's ``measuredGeneEnsemblId`` if it has one,
    else the ID of its ``measuredGeneSymbol`` in ``tss`` (a gene table with ``gene_name`` and
    ``gene_id``, see :func:`sce2g.abc.io.read_genes`); pairs of other genes are dropped.
    Features of several overlapping pairs are aggregated with the feature table's
    ``aggregate``; with ``fill=True``, missing values get the table's ``fill``. Returns the
    CRISPR pairs with an overlap and those without.
    """
    table = feature_table[feature_table["feature"].isin(features.columns)]
    cols = list(dict.fromkeys(table["feature"]))
    agg = dict(zip(table["feature"], table["aggregate"], strict=True))
    crispr = with_gene_ids(crispr, tss)
    a = pd.DataFrame(
        {
            "chr": crispr["chrom"], "start": crispr["chromStart"], "end": crispr["chromEnd"],
            GENE: crispr[GENE],
        }
    )  # fmt: skip
    ia, ib = _features._overlap_by_gene(a, features[["chr", "start", "end", GENE]])
    hits = pd.DataFrame({"_row": ia})
    for col in cols:
        hits[col] = features[col].to_numpy()[ib]
    values = _features.aggregate_hits(hits, agg)
    merged = crispr.iloc[values.index.to_numpy()].reset_index(drop=True)
    for col in cols:
        merged[col] = values[col].to_numpy()
    merged = merged.sort_values(
        ["dataset", "chrom", "chromStart", "chromEnd", "measuredGeneSymbol"], kind="stable"
    )
    missing = crispr.drop(index=np.unique(ia)).reset_index(drop=True)
    for col in cols:
        missing[col] = np.nan
    ref = tss[["gene_id", "start", "end"]].drop_duplicates("gene_id")
    ref = ref.set_axis([GENE, "startTSS_ref", "endTSS_ref"], axis=1)
    merged = merged.merge(ref, on=GENE, how="left")
    missing = missing.merge(ref, on=GENE, how="left")
    if fill:
        merged = merged.fillna(fill_values(features, table))
    return merged, missing


def with_gene_ids(crispr: pd.DataFrame, genes: pd.DataFrame) -> pd.DataFrame:
    """CRISPR pairs of genes in ``genes`` with their ``gene_id``."""
    known = pd.Index(genes["gene_id"])
    if "measuredGeneEnsemblId" in crispr:
        ids = crispr["measuredGeneEnsemblId"].astype(str).str.replace(r"\.\d+$", "", regex=True)
        ids = ids.where(ids.isin(known))
    else:
        by_name = genes.drop_duplicates("gene_name").set_index("gene_name")["gene_id"]
        ids = by_name.reindex(crispr["measuredGeneSymbol"]).set_axis(crispr.index)
    out = crispr.assign(**{GENE: ids.to_numpy(object)})
    return out[out[GENE].notna()].reset_index(drop=True)


def fill_values(features: pd.DataFrame, feature_table: pd.DataFrame) -> dict[str, float]:
    """Fill value of each feature; ``mean`` is the mean of its finite values in ``features``."""
    out = {}
    for row in feature_table.drop_duplicates(["feature", "fill"]).itertuples():
        if row.feature not in features:
            continue
        if row.fill == "mean":
            values = features[row.feature].to_numpy(np.float64)
            out[row.feature] = values[np.isfinite(values)].mean()
        else:
            out[row.feature] = float(row.fill)
    return out


def for_training(merged: pd.DataFrame, genes: pd.DataFrame) -> pd.DataFrame:
    """Pairs tested with a known outcome (``Regulated``) for genes in ``genes`` (by Ensembl ID)."""
    out = merged.rename(
        columns={
            "chrom": "chr",
            "chromStart": "start",
            "chromEnd": "end",
            "measuredGeneSymbol": "gene_name",
        }
    )
    out = out[out["Regulated"].notna() & out[GENE].isin(genes["gene_id"])]
    return out.reset_index(drop=True)


@dataclass
class Fit:
    """A model fitted on all pairs and on all pairs but each chromosome."""

    feature_table: pd.DataFrame
    coef: np.ndarray
    intercept: float
    epsilon: float
    cv: dict[str, tuple[np.ndarray, float]]
    predictions: pd.DataFrame
    metrics: pd.DataFrame

    def model(
        self, name: str, *, qnorm_reference: pd.DataFrame, score_threshold: float | None = None,
        tpm_threshold: float = 0, params: dict | None = None,
    ) -> _model.Model:  # fmt: skip
        """The fitted model; the threshold defaults to 70 % recall of the held-out scores.

        ``params`` are the predictor parameters the training features were computed with.
        """
        if score_threshold is None:
            data = self.predictions[self.predictions["e2g_score"].notna()]
            if data.empty:
                raise ValueError(
                    "no held-out scores (pairs on one chromosome, or every fold skipped); "
                    "give score_threshold"
                )
            score_threshold = threshold_at_recall(data["Regulated"], data["e2g_score"])
            if score_threshold is None:
                raise ValueError("held-out scores never reach 70 % recall; give score_threshold")
        return _model.Model(
            name=name, feature_table=self.feature_table, coef=self.coef,
            intercept=self.intercept, epsilon=self.epsilon, score_threshold=score_threshold,
            tpm_threshold=tpm_threshold, cv=self.cv, qnorm_reference=qnorm_reference,
            params=dict(params or {}),
        )  # fmt: skip

    def scores(self, features: pd.DataFrame) -> np.ndarray:
        """``e2g_score`` of the full model for a feature table (e.g. genome-wide features)."""
        m = self.model("_", qnorm_reference=pd.DataFrame(), score_threshold=0.0)
        return m.score(_model.fill(features))


def fit(data: pd.DataFrame, feature_table: pd.DataFrame, *, epsilon: float = 0.01) -> Fit:
    """Logistic regression on ``log(|x| + epsilon)``, on all pairs and leaving out each chromosome.

    ``e2g_score`` of each pair comes from the model trained without its chromosome and
    ``e2g_score_full`` from the model trained on all pairs. Pairs of chromosomes without a
    held-out model (one chromosome, or one class without it) get NaN ``e2g_score``.
    """
    data = data.reset_index(drop=True).copy()
    x = np.log(np.abs(data.loc[:, feature_table["feature"]].to_numpy(np.float64)) + epsilon)
    y = data["Regulated"].to_numpy().astype(np.float64)
    coef, intercept = logistic_regression(x, y)
    data["e2g_score_full"] = _model._probability(x, coef, intercept)
    chroms = data["chr"].to_numpy()
    data["e2g_score"] = np.nan
    cv, rows = {}, []
    if len(np.unique(chroms)) > 1:
        for chrom in np.unique(chroms):
            test = chroms == chrom
            if np.unique(y[~test]).size < 2:
                warnings.warn(f"{chrom}: one class without it; no held-out scores", stacklevel=2)
                continue
            cv[chrom] = logistic_regression(x[~test], y[~test])
            scores = _model._probability(x, *cv[chrom])
            data.loc[test, "e2g_score"] = scores[test]
            rows.append(_fold_metrics(chrom, y, test, scores, data["e2g_score_full"]))
    return Fit(feature_table, coef, intercept, epsilon, cv, data, pd.DataFrame(rows))


def logistic_regression(
    x: np.ndarray, y: np.ndarray, *, tol: float = 1e-12, max_iter: int = 100
) -> tuple[np.ndarray, float]:
    """Unpenalized maximum-likelihood logistic regression (Newton's method).

    Steps are least-norm, so coefficients of constant or collinear features stay at their
    smallest values.
    """
    design = np.column_stack([np.ones(len(x)), x])
    beta = np.zeros(design.shape[1])
    for _ in range(max_iter):
        p = 1 / (1 + np.exp(-(design @ beta)))
        weights = p * (1 - p)
        hessian = design.T @ (design * weights[:, None])
        step = np.linalg.lstsq(hessian, design.T @ (y - p), rcond=None)[0]
        beta += step
        if np.abs(step).max() < tol * max(1.0, np.abs(beta).max()):
            break
    else:
        raise RuntimeError("logistic regression did not converge (separable data?)")
    return beta[1:], float(beta[0])


def _fold_metrics(chrom, y, test, scores, full) -> dict:
    from sklearn.metrics import log_loss, roc_auc_score

    full = np.asarray(full)
    y_train, y_test = y[~test], y[test]
    pos = int(y_test.sum())
    has_pos = pos > 0
    return {
        "test_chr": chrom,
        "log_loss_test_full": log_loss(y_test, full[test], labels=[0, 1]) if has_pos else np.nan,
        "log_loss_train": log_loss(y_train, scores[~test]),
        "log_loss_test": log_loss(y_test, scores[test], labels=[0, 1]) if has_pos else np.nan,
        "AUROC_test_full": roc_auc_score(y_test, full[test]) if has_pos else np.nan,
        "AUROC_train": roc_auc_score(y_train, scores[~test]),
        "AUROC_test": roc_auc_score(y_test, scores[test]) if has_pos else np.nan,
        "AUPRC_test_full": auprc(y_test, full[test]) if has_pos else np.nan,
        "AUPRC_train": auprc(y_train, scores[~test]),
        "AUPRC_test": auprc(y_test, scores[test]) if has_pos else np.nan,
        "n_test_pos": pos,
        "n_test_neg": len(y_test) - pos,
        "n_train_neg": len(y_train) - int(y_train.sum()),
        "n_train_pos": int(y_train.sum()),
    }


def _pr_curve(y, scores):
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y, scores)
    return precision[1:], recall[1:], thresholds


def auprc(y, scores) -> float:
    """Area under the precision-recall curve, without its first point (recall 1)."""
    from sklearn.metrics import auc

    precision, recall, _ = _pr_curve(y, scores)
    return 0.0 if len(recall) < 2 else float(auc(recall, precision))


def precision_at_recall(y, scores, recall: float = 0.7) -> float:
    """Precision at the point of the precision-recall curve closest to ``recall``."""
    precision, rec, _ = _pr_curve(y, scores)
    return float(precision[np.argsort(np.abs(rec - recall))[0]])


def threshold_at_recall(y, scores, recall: float = 0.7) -> float | None:
    """Score threshold at the point of the precision-recall curve closest to ``recall``."""
    _, rec, thresholds = _pr_curve(y, scores)
    if rec.max() <= recall:
        return None
    return float(thresholds[np.argsort(np.abs(rec - recall))[0] + 1])


def save(m: _model.Model, path) -> None:
    """Write a model directory readable by :meth:`sce2g.model.Model.load`."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    spec = {
        "name": m.name, "coef": m.coef.tolist(), "intercept": m.intercept, "epsilon": m.epsilon,
        "score_threshold": m.score_threshold, "tpm_threshold": m.tpm_threshold,
        "cv": {c: {"coef": v[0].tolist(), "intercept": v[1]} for c, v in m.cv.items()},
        "params": m.params,
    }  # fmt: skip
    (path / "model.json").write_text(json.dumps(spec, indent=1) + "\n")
    m.feature_table.to_csv(path / "feature_table.tsv", sep="\t", index=False)
    m.qnorm_reference.to_csv(path / "qnorm_reference.tsv.gz", sep="\t", index=False)


def qnorm_reference(scores, n: int = 10_001) -> pd.DataFrame:
    """Reference distribution for quantile normalization: ``n`` evenly spaced quantiles."""
    q = np.linspace(0, 1, n)
    return pd.DataFrame({"quantile": q, "reference_score": np.quantile(np.asarray(scores), q)})
