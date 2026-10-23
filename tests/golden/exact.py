"""Exact comparison of a table with a legacy file written by data.table ``fwrite`` or pandas."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.golden import fwrite

BOOL = {"TRUE": "True", "FALSE": "False", "True": "True", "False": "False"}


def compare(ours: pd.DataFrame, path, keys, *, written_by: str = "fwrite", ignore=()) -> list[str]:
    """Columns whose values differ, with counts; floats are compared after the writer's rounding."""
    old = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    report = [f"rows ours={len(ours)} legacy={len(old)}"]
    missing = [c for c in old.columns if c not in ours.columns and c not in ignore]
    if missing:
        report.append(f"missing columns: {missing}")
    old = old.set_index(keys)
    new = ours.set_index(keys)
    if not new.index.is_unique or not old.index.is_unique:
        report.append("keys are not unique")
        return report
    new = new.reindex(old.index)
    for col in old.columns:
        if col in ignore or col not in new.columns:
            continue
        a, b = new[col], old[col]
        if a.dtype.kind == "f":
            values = a.to_numpy(np.float64)
            got = fwrite.round_trip(values) if written_by == "fwrite" else values
            want = np.array([float(v) if v not in ("", "NA", "NaN") else np.nan for v in b])
            diff = ~((got == want) | (np.isnan(got) & np.isnan(want)))
        elif a.dtype.kind == "b" or set(b.unique()) <= set(BOOL):
            diff = (
                a.astype(str).map(lambda v: BOOL.get(v, v)) != b.map(lambda v: BOOL.get(v, v))
            ).to_numpy()
        elif a.dtype.kind in "iu":
            diff = (a.astype(str).replace("<NA>", "NA") != b.replace("", "NA")).to_numpy()
        else:
            diff = (a.fillna("NA").astype(str) != b.replace("", "NA")).to_numpy()
        if diff.any():
            i = int(np.flatnonzero(diff)[0])
            report.append(f"{col}: {int(diff.sum())} differ, e.g. {a.iloc[i]!r} vs {b.iloc[i]!r}")
    return report


def rounded(ours: pd.DataFrame, path, keys, *, ignore=()) -> list[str]:
    """Columns that differ when both tables are written with floats at 6 decimals."""
    from abcmodel import io

    old = pd.read_csv(path, sep="\t")
    cols = [c for c in old.columns if c in ours.columns and c not in ignore]
    report = [f"rows ours={len(ours)} legacy={len(old)}"]

    def text(df):
        df = df[cols].set_index(keys).sort_index()
        return pd.read_csv(
            __import__("io").StringIO(io.format_table(df.reset_index(), na_rep="NaN")),
            sep="\t",
            dtype=str,
            keep_default_na=False,
        )

    a, b = text(ours), text(old)
    for col in cols:
        diff = (a[col] != b[col]).to_numpy()
        if diff.any():
            i = int(np.flatnonzero(diff)[0])
            report.append(
                f"{col}: {int(diff.sum())} differ at 6 decimals, e.g. {a[col].iloc[i]} vs {b[col].iloc[i]}"
            )
    return report
