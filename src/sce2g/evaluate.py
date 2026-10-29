"""Evaluate feature sets on CRISPR-tested element-gene pairs.

Each feature set is fitted leaving out one chromosome at a time; the held-out scores give the area
under the precision-recall curve (AUPRC) and the precision at 70 % recall, with bootstrap
intervals, and their differences from the first set (the baseline).

From feature stores::

    evaluate.from_stores([store], crispr, tss, {"baseline": base, "+mine": [*base, "my_score"]})

From your own matrix (one row per CRISPR pair)::

    evaluate.evaluate(x.assign(Regulated=y, chr=chroms), {"mine": list(x.columns)})
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from sce2g import predictors, train
from sce2g.features import GENE


def feature_table(
    columns: Sequence[str],
    store=None,
    *,
    aggregate: Mapping[str, str] | None = None,
    fill: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """A model feature table for ``columns``, one feature per column.

    Aggregation and fill values come from the predictors, or from the provenance of tables added
    to ``store`` (fill 0 for tables added without one); ``aggregate`` and ``fill`` override them.
    Models fit ``log(|x| + 0.01)``, so a fill of 0 is far below positive scores such as lengths.
    """
    added = {}
    if store is not None:
        for entry in store.provenance.get("added", {}).values():
            for column in entry["columns"]:
                added[column] = (entry["aggregate"].get(column, "mean"), entry["fill"].get(column))
    rows = []
    for column in columns:
        if column in predictors.REGISTRY:
            module = predictors.REGISTRY[column]
            how, value = module.AGGREGATE[column], module.FILL[column]
        else:
            how, value = added.get(column, ("mean", 0))
        how = (aggregate or {}).get(column, how)
        value = (fill or {}).get(column, value)
        rows.append({"feature": column, "input": column, "second_input": np.nan,
                     "aggregate": how, "fill": 0 if value is None else value})  # fmt: skip
    return pd.DataFrame(rows)


def crispr_data(
    pairs: pd.DataFrame, crispr: pd.DataFrame, tss: pd.DataFrame, table: pd.DataFrame
) -> pd.DataFrame:
    """CRISPR pairs with a known outcome and the features of ``table`` from overlapping pairs.

    ``pairs`` has ``chr``, ``start``, ``end``, ``gene_id`` and the feature columns;
    ``tss`` is a gene table with ``gene_name`` and ``gene_id`` (see :func:`sce2g.train.crispr_overlap`).
    """
    merged, _ = train.crispr_overlap(pairs, crispr, table, tss)
    return train.for_training(merged, tss)


def evaluate(
    data: pd.DataFrame,
    feature_sets: Mapping[str, Sequence[str]],
    *,
    epsilon: float = 0.01,
    recall: float = 0.7,
    n_boot: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """Held-out AUPRC and precision at ``recall`` of each feature set, with 95 % intervals.

    ``data`` has one row per CRISPR pair with ``Regulated``, ``chr`` and the features. Bootstrap
    samples are shared by all sets, so differences from the first set are paired. Pairs without a
    held-out score in some set (a chromosome whose training data has one class) are left out.
    """
    fits = {
        name: train.fit(data, feature_table(cols), epsilon=epsilon)
        for name, cols in feature_sets.items()
    }
    scores = pd.DataFrame({name: f.predictions["e2g_score"].to_numpy() for name, f in fits.items()})
    keep = scores.notna().all(axis=1).to_numpy()
    y = data["Regulated"].astype(bool).to_numpy()[keep]
    scores = scores[keep].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    samples = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
    rows = []
    base = None
    for name in feature_sets:
        s = scores[name].to_numpy()
        auprc = np.array([train.auprc(y[i], s[i]) for i in samples])
        precision = np.array([train.precision_at_recall(y[i], s[i], recall) for i in samples])
        row = {
            "set": name, "features": len(feature_sets[name]), "pairs": len(y), "positives": int(y.sum()),
            "AUPRC": train.auprc(y, s), **_interval("AUPRC", auprc),
            "precision": train.precision_at_recall(y, s, recall), **_interval("precision", precision),
        }  # fmt: skip
        if base is None:
            base = (auprc, precision, row["AUPRC"], row["precision"])
        else:
            row |= {
                "delta_AUPRC": row["AUPRC"] - base[2],
                **_interval("delta_AUPRC", auprc - base[0]),
            }
            row |= {
                "delta_precision": row["precision"] - base[3],
                **_interval("delta_precision", precision - base[1]),
            }
        row["coefficients"] = dict(
            zip(feature_sets[name], np.round(fits[name].coef, 4), strict=True)
        )
        rows.append(row)
    return pd.DataFrame(rows)


def crispr_scores(
    predictions: pd.DataFrame,
    crispr: pd.DataFrame,
    genes: pd.DataFrame,
    columns: Sequence[str],
    *,
    max_distance: float = 1_000_000,
) -> pd.DataFrame:
    """CRISPR-tested pairs with the largest score of the predicted pairs overlapping them.

    As the CRISPR benchmark of the scE2G paper: pairs with an outcome (``Regulated``) and a TSS,
    the element midpoint less than ``max_distance`` from the TSS of the CRISPR table, and a gene
    in ``genes`` (see :func:`sce2g.train.crispr_overlap`); pairs without an overlapping
    prediction score 0.
    """
    table = pd.DataFrame(
        {"feature": list(columns), "input": list(columns), "aggregate": "max", "fill": 0}
    )
    merged, missing = train.crispr_overlap(predictions, crispr, table, genes)
    out = pd.concat([merged, missing.assign(**dict.fromkeys(columns, 0.0))], ignore_index=True)
    tss = (out["startTSS"] + out["endTSS"]) / 2
    distance = ((out["chromStart"] + out["chromEnd"]) / 2 - tss).abs()
    keep = out["Regulated"].notna() & tss.notna() & (distance < max_distance)
    return out[keep].reset_index(drop=True)


def benchmark(
    pairs: pd.DataFrame,
    columns: Sequence[str],
    *,
    recall: float = 0.7,
    n_boot: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """AUPRC and precision at ``recall`` of score ``columns`` of :func:`crispr_scores` pairs.

    As the CRISPR benchmark of the scE2G paper: :func:`benchmark_auprc`, and the precision at the
    cutoff of :func:`benchmark_cutoff` on all pairs. 95 % intervals come from bootstrap samples of
    the pairs (without the samples of one outcome only), with the precision at that same cutoff;
    the samples are shared by all columns, so differences from the first column are paired.
    """
    y = pairs["Regulated"].astype(bool).to_numpy()
    rng = np.random.default_rng(seed)
    samples = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
    samples = [i for i in samples if 0 < y[i].sum() < len(i)]
    rows = []
    base = None
    for name in columns:
        s = pairs[name].fillna(0).to_numpy(np.float64)
        cutoff = benchmark_cutoff(y, s, recall)
        auprc = np.array([benchmark_auprc(y[i], s[i]) for i in samples])
        precision = np.array([_precision_at(y[i], s[i], cutoff) for i in samples])
        row = {
            "score": name, "pairs": len(y), "positives": int(y.sum()),
            "AUPRC": benchmark_auprc(y, s), **_interval("AUPRC", auprc),
            "precision": _precision_at(y, s, cutoff), **_interval("precision", precision),
            "cutoff": cutoff,
        }  # fmt: skip
        if base is None:
            base = (auprc, precision, row["AUPRC"], row["precision"])
        else:
            row |= {
                "delta_AUPRC": row["AUPRC"] - base[2],
                **_interval("delta_AUPRC", auprc - base[0]),
                "delta_precision": row["precision"] - base[3],
                **_interval("delta_precision", precision - base[1]),
            }
        rows.append(row)
    return pd.DataFrame(rows)


def benchmark_auprc(y, scores) -> float:
    """AUPRC as the CRISPR benchmark computes it.

    One point per distinct score, without the lowest score's; trapezoids between points, and from
    recall 0 at the precision of the first point.
    """
    precision, recall, _ = _pr_points(y, scores)
    precision, recall = precision[:-1], recall[:-1]
    if len(recall) == 0:
        return 0.0
    return float(recall[0] * precision[0] + np.trapezoid(precision, recall))


def benchmark_cutoff(y, scores, recall: float = 0.7) -> float:
    """The highest score cutoff whose recall is at least ``recall``."""
    _, rec, cutoffs = _pr_points(y, scores)
    return float(cutoffs[np.argmax(rec >= recall)])


def benchmark_precision(y, scores, recall: float = 0.7) -> float:
    """Precision at :func:`benchmark_cutoff`."""
    return _precision_at(y, scores, benchmark_cutoff(y, scores, recall))


def _precision_at(y, scores, cutoff: float) -> float:
    called = np.asarray(scores) >= cutoff
    return float(np.asarray(y)[called].mean()) if called.any() else np.nan


def _pr_points(y, scores) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision, recall and cutoff at each distinct score, highest first."""
    y = np.asarray(y, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    if np.isnan(scores).any():
        raise ValueError("scores are missing; fill them first")
    order = np.argsort(-scores, kind="stable")
    s, hits = scores[order], np.cumsum(y[order])
    last = np.append(np.flatnonzero(s[1:] != s[:-1]), len(s) - 1)
    return hits[last] / (last + 1), hits[last] / max(y.sum(), 1), s[last]


def from_stores(
    stores: Sequence,
    crispr: pd.DataFrame,
    tss: pd.DataFrame,
    feature_sets: Mapping[str, Sequence[str]],
    *,
    params: Mapping[str, object] | None = None,
    aggregate: Mapping[str, str] | None = None,
    fill: Mapping[str, float] | None = None,
    **kwargs,
) -> pd.DataFrame:
    """:func:`evaluate` of feature sets computed in feature stores (pairs of all stores together).

    ``aggregate`` and ``fill`` override the defaults of :func:`feature_table`.
    """
    columns = list(dict.fromkeys(c for cols in feature_sets.values() for c in cols))
    table = feature_table(columns, stores[0], aggregate=aggregate, fill=fill)
    parts = []
    for store in stores:
        keys = pd.read_parquet(store.root / "pairs.parquet", columns=["chr", "start", "end", GENE])
        parts.append(
            crispr_data(
                pd.concat([keys, store.features(columns, params)], axis=1), crispr, tss, table
            )
        )
    return evaluate(pd.concat(parts, ignore_index=True), feature_sets, **kwargs)


def _interval(name: str, values: np.ndarray) -> dict[str, float]:
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return {f"{name}_low": float(low), f"{name}_high": float(high)}
