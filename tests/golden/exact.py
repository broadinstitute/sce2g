"""Exact comparison of a table with a legacy file written by data.table ``fwrite`` or pandas."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sce2g import legacy
from tests.golden import fwrite

BOOL = {"TRUE": "True", "FALSE": "False", "True": "True", "False": "False"}


def compare(
    ours: pd.DataFrame, path, keys, *, written_by: str = "fwrite", ignore=(), names="pairs"
) -> list[str]:
    """Columns whose values differ, with counts; floats are compared after the writer's rounding.

    Legacy floats are parsed correctly rounded, so equal values mean equal text.
    """
    old = read(path, names)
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
            want = pd.to_numeric(b, errors="coerce").to_numpy(np.float64)
            diff = ~((got == want) | (np.isnan(got) & np.isnan(want)))
        elif a.dtype.kind in "iub" and b.dtype.kind in "iufb":
            x = a.astype("Float64").to_numpy(np.float64, na_value=np.nan)
            y = b.astype("Float64").to_numpy(np.float64, na_value=np.nan)
            diff = ~((x == y) | (np.isnan(x) & np.isnan(y)))
        else:
            diff = _differ(a, b)
        if diff.any():
            i = int(np.flatnonzero(diff)[0])
            report.append(f"{col}: {int(diff.sum())} differ, e.g. {a.iloc[i]!r} vs {b.iloc[i]!r}")
    return report


def rounded(ours: pd.DataFrame, path, keys, *, ignore=()) -> list[str]:
    """Columns that differ when both tables are written with floats at 6 decimals."""
    old = read(path)
    cols = [c for c in old.columns if c in ours.columns and c not in ignore and c not in keys]
    report = [f"rows ours={len(ours)} legacy={len(old)}"]
    missing = [c for c in old.columns if c not in ours.columns and c not in ignore]
    if missing:
        report.append(f"missing columns: {missing}")
    old = old.set_index(keys)
    new = ours.set_index(keys)
    if not new.index.is_unique or not old.index.is_unique:
        return [*report, "keys are not unique"]
    new = new.reindex(old.index)
    for col in cols:
        a, b = new[col], old[col]
        if a.dtype.kind == "f" or b.dtype.kind == "f":
            x, y = micro(a.to_numpy(np.float64)), micro(b.to_numpy(np.float64))
            diff = ~((x == y) | (np.isnan(x) & np.isnan(y)))
        else:
            diff = _differ(a, b)
        if diff.any():
            i = int(np.flatnonzero(diff)[0])
            report.append(
                f"{col}: {int(diff.sum())} differ at 6 decimals, e.g. {a.iloc[i]} vs {b.iloc[i]}"
            )
    return report


def read(path, names: str | None = "pairs") -> pd.DataFrame:
    """A legacy table with sce2g names (:func:`sce2g.legacy.rename` with table ``names``), floats
    parsed correctly rounded; ``NA``, ``NaN`` and empty fields missing."""
    import pyarrow.csv as pacsv

    table = pacsv.read_csv(
        path,
        parse_options=pacsv.ParseOptions(delimiter="\t"),
        convert_options=pacsv.ConvertOptions(
            null_values=["", "NA", "NaN"], strings_can_be_null=True,
            true_values=["TRUE", "True", "true"], false_values=["FALSE", "False", "false"],
        ),
    )  # fmt: skip
    return legacy.rename(table.to_pandas(), names) if names else table.to_pandas()


def _differ(a: pd.Series, b: pd.Series) -> np.ndarray:
    """Rows where two columns differ; missing equals missing (booleans are parsed by :func:`read`)."""
    x, y = a.to_numpy(object), b.to_numpy(object)
    diff = x != y
    rows = np.flatnonzero(diff)
    diff[rows[pd.isna(x[rows]) & pd.isna(y[rows])]] = False
    return diff


def micro(values: np.ndarray) -> np.ndarray:
    """``values`` as written with 6 decimals (``%.6f``), in millionths; NaN stays NaN."""
    scaled = values * 1e6
    out = np.rint(scaled)
    ties = np.isfinite(values) & (np.abs(np.abs(scaled - np.trunc(scaled)) - 0.5) < 1e-6)
    for k in np.flatnonzero(ties):
        out[k] = round(float(f"{values[k]:.6f}") * 1e6)
    return out
