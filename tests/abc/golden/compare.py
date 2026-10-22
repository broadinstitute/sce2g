"""Compare new outputs with legacy golden files."""

from __future__ import annotations

import io as _io
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Report:
    name: str
    rows: tuple[int, int] = (0, 0)
    missing: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)
    mismatches: dict[str, int] = field(default_factory=dict)
    max_abs: dict[str, float] = field(default_factory=dict)
    examples: dict[str, tuple] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.rows[0] == self.rows[1] and not self.missing and not self.mismatches

    def __str__(self) -> str:
        lines = [
            f"{self.name}: {'OK' if self.ok else 'DIFFERENT'} rows new={self.rows[0]} old={self.rows[1]}"
        ]
        if self.missing:
            lines.append(f"  missing columns: {self.missing}")
        if self.extra:
            lines.append(f"  extra columns: {self.extra}")
        for col, n in self.mismatches.items():
            lines.append(
                f"  {col}: {n} values differ (max abs {self.max_abs.get(col, float('nan')):.3g}) e.g. {self.examples[col]}"
            )
        return "\n".join(lines)


def as_text(df: pd.DataFrame, na_rep: str = "") -> pd.DataFrame:
    """Render a table as written to disk (floats at 6 decimals) and read it back as strings."""
    buf = _io.StringIO()
    df.to_csv(buf, sep="\t", index=False, float_format="%.6f", na_rep=na_rep)
    buf.seek(0)
    return read_text(buf)


def read_text(path_or_buf, header: bool = True) -> pd.DataFrame:
    return pd.read_csv(
        path_or_buf,
        sep="\t",
        dtype=str,
        keep_default_na=False,
        header=0 if header else None,
        compression="infer",
    )


def compare(
    name: str,
    new: pd.DataFrame,
    old: pd.DataFrame,
    keys: Sequence[str],
    *,
    ignore: Sequence[str] = (),
    sets: Sequence[str] = (),
) -> Report:
    """Compare two text tables after sorting by ``keys``; ``sets`` hold comma-separated sets."""
    report = Report(name, (len(new), len(old)))
    old_cols = [c for c in old.columns if c not in ignore]
    report.missing = [c for c in old_cols if c not in new.columns]
    report.extra = [c for c in new.columns if c not in old.columns and c not in ignore]
    if report.rows[0] != report.rows[1]:
        return report
    new = _sorted(new, keys)
    old = _sorted(old, keys)
    for col in old_cols:
        if col not in new.columns:
            continue
        a, b = new[col].to_numpy(), old[col].to_numpy()
        if col in sets:
            a = np.array([",".join(sorted(x.split(","))) if x else "" for x in a])
            b = np.array([",".join(sorted(x.split(","))) if x else "" for x in b])
        diff = a != b
        if diff.any():
            report.mismatches[col] = int(diff.sum())
            i = int(np.flatnonzero(diff)[0])
            report.examples[col] = (a[i], b[i])
            fa = pd.to_numeric(pd.Series(a[diff]), errors="coerce")
            fb = pd.to_numeric(pd.Series(b[diff]), errors="coerce")
            report.max_abs[col] = float(np.nanmax(np.abs(fa - fb))) if fa.notna().any() else np.nan
    return report


def _sorted(df: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    sort_df = pd.DataFrame({k: df[k] for k in keys})
    for k in keys:
        num = pd.to_numeric(sort_df[k], errors="coerce")
        if num.notna().all():
            sort_df[k] = num
    order = np.lexsort([sort_df[k].to_numpy() for k in reversed(keys)])
    return df.iloc[order].reset_index(drop=True)
