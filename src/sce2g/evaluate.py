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
        rows.append({"feature": column, "input_col": column, "second_input": np.nan,
                     "aggregate_function": how, "fill_value": 0 if value is None else value})  # fmt: skip
    return pd.DataFrame(rows)


def crispr_data(
    pairs: pd.DataFrame, crispr: pd.DataFrame, tss: pd.DataFrame, table: pd.DataFrame
) -> pd.DataFrame:
    """CRISPR pairs with a known outcome and the features of ``table`` from overlapping pairs.

    ``pairs`` has ``chr``, ``start``, ``end``, ``TargetGeneEnsembl_ID`` and the feature columns;
    ``tss`` is a gene table with ``name`` and ``Ensembl_ID`` (see :func:`sce2g.train.crispr_overlap`).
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
    scores = pd.DataFrame({name: f.predictions["E2G.Score"].to_numpy() for name, f in fits.items()})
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
