"""Compare new outputs with legacy golden files."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
from isal import igzip
from numba import njit

from sce2g.abc import io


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


def as_text(df: pd.DataFrame, na_rep: str = "") -> pa.Table:
    """Render a table as written to disk (floats at 6 decimals) and read it back as strings."""
    return read_text(io.format_table(df, na_rep=na_rep).encode())


def read_text(source: str | Path | bytes, names: Sequence[str] | None = None) -> pa.Table:
    """A tab-separated table (with a header unless ``names`` are given) as strings."""
    if not isinstance(source, bytes):
        with igzip.open(source) if str(source).endswith(".gz") else open(source, "rb") as f:
            source = f.read()
    skip = 0
    if names is None:
        names = source[: source.find(b"\n")].decode().split("\t")
        skip = 1
    return pacsv.read_csv(
        pa.BufferReader(source),
        read_options=pacsv.ReadOptions(column_names=names, skip_rows=skip),
        parse_options=pacsv.ParseOptions(delimiter="\t"),
        convert_options=pacsv.ConvertOptions(
            column_types=dict.fromkeys(names, pa.string()), strings_can_be_null=False
        ),
    )


def compare(
    name: str,
    new: pa.Table | pd.DataFrame,
    old: pa.Table | pd.DataFrame,
    keys: Sequence[str],
    *,
    ignore: Sequence[str] = (),
    sets: Sequence[str] = (),
) -> Report:
    """Compare two text tables as sets of rows; ``sets`` hold comma-separated sets.

    Rows are compared by hash first; tables that differ are sorted by ``keys`` and compared
    column by column for the report.
    """
    new, old = (
        pa.Table.from_pandas(t.astype(str), preserve_index=False)
        if isinstance(t, pd.DataFrame)
        else t
        for t in (new, old)
    )
    report = Report(name, (new.num_rows, old.num_rows))
    old_cols = [c for c in old.column_names if c not in ignore]
    report.missing = [c for c in old_cols if c not in new.column_names]
    report.extra = [c for c in new.column_names if c not in old.column_names and c not in ignore]
    if report.rows[0] != report.rows[1] or report.missing:
        return report
    if np.array_equal(_row_hashes(new, old_cols, sets), _row_hashes(old, old_cols, sets)):
        return report
    new = _sorted(new.select(old_cols).to_pandas(), keys)
    old = _sorted(old.select(old_cols).to_pandas(), keys)
    for col in old_cols:
        a, b = _values(new[col], col in sets), _values(old[col], col in sets)
        diff = a != b
        if diff.any():
            report.mismatches[col] = int(diff.sum())
            i = int(np.flatnonzero(diff)[0])
            report.examples[col] = (a[i], b[i])
            fa = pd.to_numeric(pd.Series(a[diff]), errors="coerce")
            fb = pd.to_numeric(pd.Series(b[diff]), errors="coerce")
            report.max_abs[col] = float(np.nanmax(np.abs(fa - fb))) if fa.notna().any() else np.nan
    return report


def _values(column: pd.Series, is_set: bool) -> np.ndarray:
    values = column.to_numpy(dtype=object)
    if is_set:
        values = np.array([",".join(sorted(x.split(","))) if x else "" for x in values])
    return values


def _row_hashes(table: pa.Table, columns: Sequence[str], sets: Sequence[str]) -> np.ndarray:
    """Sorted 64-bit hashes of the rows, over ``columns``."""
    parts = []
    for col in columns:
        values = table.column(col)
        if col in sets:
            values = pa.array(_values(values.to_pandas(), True), pa.string())
        parts.append(values.cast(pa.large_string()))
    rows = pc.binary_join_element_wise(*parts, pa.scalar("\t", pa.large_string()))
    if isinstance(rows, pa.ChunkedArray):
        rows = rows.combine_chunks()
    _, offsets, data = rows.buffers()
    offsets = np.frombuffer(offsets, np.int64)[rows.offset : rows.offset + len(rows) + 1]
    data = np.frombuffer(data, np.uint8) if data is not None else np.empty(0, np.uint8)
    return np.sort(_fnv1a(offsets, data))


@njit(cache=True, nogil=True)
def _fnv1a(offsets, data):
    out = np.empty(len(offsets) - 1, np.uint64)
    for i in range(len(out)):
        h = np.uint64(0xCBF29CE484222325)
        for j in range(offsets[i], offsets[i + 1]):
            h = (h ^ np.uint64(data[j])) * np.uint64(0x100000001B3)
        out[i] = h
    return out


def _sorted(df: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    sort_df = pd.DataFrame({k: df[k] for k in keys})
    for k in keys:
        num = pd.to_numeric(sort_df[k], errors="coerce")
        if num.notna().all():
            sort_df[k] = num
    order = np.lexsort([sort_df[k].to_numpy() for k in reversed(keys)])
    return df.iloc[order].reset_index(drop=True)
