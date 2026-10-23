"""Tab-separated text of a table, formatted by numba kernels on threads.

The text is the same as pandas ``to_csv`` with tab separators, no index and
``float_format="%.6f"``. Floats are written from ``round(x * 1e6)`` when that equals their decimal
rounding to 6 places, and by Python otherwise.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numba import njit

ROWS = 1 << 16  # rows formatted per task
FLOAT, INT, BOOL, STRING = 0, 1, 2, 3
SPECIAL = np.isin(np.arange(256), [0, 9, 10, 13, 34])  # bytes that pandas would quote


@dataclass
class Columns:
    """The columns of a table as arrays, grouped by kind; strings share one UTF-8 buffer."""

    header: bytes
    kinds: np.ndarray
    slots: np.ndarray
    rows: int
    floats: list[np.ndarray] = field(default_factory=list)
    ints: list[np.ndarray] = field(default_factory=list)
    bools: list[np.ndarray] = field(default_factory=list)
    text: np.ndarray = field(default_factory=lambda: np.empty(0, np.uint8))
    offsets: list[np.ndarray] = field(default_factory=list)
    nulls: list[np.ndarray] = field(default_factory=list)


def columns(df: pd.DataFrame) -> Columns | None:
    """The columns of ``df``, or None when one of them needs pandas to be written."""
    if df.shape[1] < 2 or not isinstance(df.columns, pd.Index) or df.columns.nlevels > 1:
        return None
    names = [str(name).encode() for name in df.columns]
    if any(_special(np.frombuffer(name, np.uint8)) for name in names):
        return None
    table = Columns(
        b"\t".join(names) + b"\n",
        np.empty(df.shape[1], np.int8),
        np.empty(df.shape[1], np.int64),
        len(df),
    )
    series_list = [df.iloc[:, j] for j in range(df.shape[1])]
    is_string = [
        pd.api.types.is_object_dtype(s.dtype) or isinstance(s.dtype, pd.StringDtype)
        for s in series_list
    ]
    string_columns = [j for j, flag in enumerate(is_string) if flag]
    with ThreadPoolExecutor() as pool:
        found = pool.map(_string_column, [series_list[j] for j in string_columns])
        strings = dict(zip(string_columns, found, strict=True))
    texts, base = [], 0
    for j, series in enumerate(series_list):
        dtype = series.dtype
        if isinstance(dtype, np.dtype) and dtype.kind == "f":
            kind, group, values = FLOAT, table.floats, series.to_numpy(np.float64)
        elif isinstance(dtype, np.dtype) and (
            dtype.kind == "i" or (dtype.kind == "u" and dtype.itemsize < 8)
        ):
            kind, group, values = INT, table.ints, series.to_numpy(np.int64)
        elif isinstance(dtype, np.dtype) and dtype.kind == "b":
            kind, group, values = BOOL, table.bools, series.to_numpy().view(np.uint8)
        elif is_string[j]:
            if strings[j] is None:
                return None
            data, offsets, null = strings[j]
            texts.append(data[offsets[0] : offsets[-1]])
            kind, group, values = STRING, table.offsets, offsets - offsets[0] + base
            base += len(texts[-1])
            table.nulls.append(null)
        else:
            return None
        table.kinds[j], table.slots[j] = kind, len(group)
        group.append(values)
    if texts:
        table.text = np.concatenate(texts)
    return table


def special(text: str) -> bool:
    """Whether pandas would quote a field holding ``text``."""
    return bool(_special(np.frombuffer(text.encode(), np.uint8)))


def chunks(
    table: Columns, na_rep: str, threads: int, rows: np.ndarray | None = None
) -> Iterator[bytes | memoryview]:
    """The header, then the text of consecutive blocks of rows (of ``rows``, row numbers)."""
    na = np.frombuffer(na_rep.encode(), np.uint8)
    n = table.rows if rows is None else len(rows)
    yield table.header
    with ThreadPoolExecutor(threads) as pool:
        pending = deque()
        for lo in range(0, n, ROWS):
            hi = min(lo + ROWS, n)
            pick = slice(lo, hi) if rows is None else rows[lo:hi]
            pending.append(pool.submit(_format, table, pick, hi - lo, na))
            if len(pending) > threads + 1:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _string_column(series: pd.Series):
    """UTF-8 bytes, offsets and missing flags of a string column, or None."""
    import pyarrow as pa

    try:
        array = pa.array(series, type=pa.large_string(), from_pandas=True)
    except (pa.ArrowInvalid, pa.ArrowTypeError):
        return None
    if isinstance(array, pa.ChunkedArray):
        array = array.combine_chunks()
    _, offsets, data = array.buffers()
    offsets = np.frombuffer(offsets, np.int64)[array.offset : array.offset + len(array) + 1]
    data = np.frombuffer(data, np.uint8) if data is not None else np.empty(0, np.uint8)
    if _special(data[offsets[0] : offsets[-1]]):
        return None
    return data, offsets, array.is_null().to_numpy(zero_copy_only=False)


def _format(table: Columns, pick, rows: int, na: np.ndarray) -> memoryview:
    floats = _stack([a[pick] for a in table.floats], rows, np.float64)
    ints = _stack([a[pick] for a in table.ints], rows, np.int64)
    bools = _stack([a[pick] for a in table.bools], rows, np.uint8)
    after = slice(pick.start + 1, pick.stop + 1) if isinstance(pick, slice) else pick + 1
    starts = _stack([o[pick] for o in table.offsets], rows, np.int64)
    ends = _stack([o[after] for o in table.offsets], rows, np.int64)
    nulls = _stack([m[pick] for m in table.nulls], rows, np.bool_)
    exact = [f"{float(x):.6f}".encode() for x in floats.ravel()[_exact_cells(floats)]]
    exact_text = np.frombuffer(b"".join(exact), np.uint8)
    exact_ends = np.cumsum([len(e) for e in exact], dtype=np.int64)
    width = len(table.kinds) * (len(na) + 1)
    cap = rows * (width + 18 * len(table.floats) + 20 * len(table.ints) + 5 * len(table.bools))
    out = np.empty(cap + int((ends - starts).sum()) + len(exact_text), np.uint8)
    n = _format_rows(
        rows, table.kinds, table.slots, floats, ints, bools, table.text, starts, ends, nulls,
        exact_text, exact_ends, na, out,
    )  # fmt: skip
    return memoryview(out)[:n]


def _stack(arrays: list[np.ndarray], rows: int, dtype) -> np.ndarray:
    if not arrays:
        return np.empty((rows, 0), dtype)
    return np.stack(arrays, axis=1)


@njit(cache=True, nogil=True)
def _special(data):
    for byte in data:  # noqa: SIM110 (numba has no any() over generators)
        if SPECIAL[byte]:
            return True
    return False


@njit(inline="always")
def _needs_exact(x):
    """Whether ``round(x * 1e6)`` may not be the decimal rounding of ``x`` at 6 places."""
    y = abs(x * 1e6)
    if not y < 2.0**51:
        return True
    return abs(y - math.floor(y) - 0.5) <= y * 2.0**-51


@njit(cache=True, nogil=True)
def _exact_cells(floats):
    """Flat indices of the non-NaN values that Python formats, in row order."""
    flat = floats.ravel()
    out = np.empty(len(flat), np.int64)
    k = 0
    for i in range(len(flat)):
        if flat[i] == flat[i] and _needs_exact(flat[i]):
            out[k] = i
            k += 1
    return out[:k]


@njit(inline="always")
def _put(out, at, data):
    for b in data:
        out[at] = b
        at += 1
    return at


@njit(inline="always")
def _put_digits(out, at, value):
    """Decimal digits of a non-negative integer."""
    ten = np.uint64(10)
    value = np.uint64(value)
    end = at
    v = value
    while True:
        end += 1
        v //= ten
        if v == 0:
            break
    i = end
    while True:
        i -= 1
        out[i] = np.uint8(value % ten) + np.uint8(48)
        value //= ten
        if value == 0:
            break
    return end


@njit(inline="always")
def _put_fixed6(out, at, x):
    y = x * 1e6
    f = math.floor(y)
    q = np.int64(f) + (1 if y - f > 0.5 else 0)
    if math.copysign(1.0, x) < 0:
        out[at] = 45
        at += 1
    q = -q if q < 0 else q
    at = _put_digits(out, at, q // 1_000_000)
    out[at] = 46
    r = q % 1_000_000
    for j in range(6, 0, -1):
        out[at + j] = 48 + r % 10
        r //= 10
    return at + 7


@njit(cache=True, nogil=True)
def _format_rows(
    rows, kinds, slots, floats, ints, bools, text, str_starts, str_ends, str_null, exact_text,
    exact_ends, na, out,
):  # fmt: skip
    true = np.array([84, 114, 117, 101], np.uint8)
    false = np.array([70, 97, 108, 115, 101], np.uint8)
    at = 0
    e = 0
    for i in range(rows):
        for c in range(len(kinds)):
            if c:
                out[at] = 9
                at += 1
            k = slots[c]
            kind = kinds[c]
            if kind == 0:
                x = floats[i, k]
                if x != x:
                    at = _put(out, at, na)
                elif _needs_exact(x):
                    start = exact_ends[e - 1] if e else 0
                    at = _put(out, at, exact_text[start : exact_ends[e]])
                    e += 1
                else:
                    at = _put_fixed6(out, at, x)
            elif kind == 1:
                v = ints[i, k]
                if v < 0:
                    out[at] = 45
                    at += 1
                    at = _put_digits(out, at, np.uint64(-(v + 1)) + np.uint64(1))
                else:
                    at = _put_digits(out, at, np.uint64(v))
            elif kind == 2:
                at = _put(out, at, true if bools[i, k] else false)
            elif str_null[i, k]:
                at = _put(out, at, na)
            else:
                at = _put(out, at, text[str_starts[i, k] : str_ends[i, k]])
        out[at] = 10
        at += 1
    return at
