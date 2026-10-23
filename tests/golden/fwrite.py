"""Doubles as written by data.table's ``fwrite`` (15 significant digits) and read back.

A port of ``writeFloat64`` in data.table 1.15.2 ``src/fwrite.c``, with its lookup tables.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

_lines = [
    line.split()
    for line in (Path(__file__).with_name("fwrite_tables.txt")).read_text().splitlines()
    if not line.startswith("#")
]
SIGPARTS = np.array([float(v) for v in _lines[0]])
EXPSIG = np.array([float(v) for v in _lines[1]])
EXPPOW = np.array([int(v) for v in _lines[2]], dtype=np.int64)


@njit(cache=True)
def _digits(values, sigparts, expsig, exppow):
    """Significant digits and decimal exponent of each written value (digits 0 for 0)."""
    n = len(values)
    digits = np.zeros(n, np.uint64)
    power = np.zeros(n, np.int64)
    negative = np.zeros(n, np.bool_)
    for k in range(n):
        x = values[k]
        if x == 0.0 or not np.isfinite(x):
            continue
        if x < 0:
            negative[k] = True
            x = -x
        bits = np.float64(x).view(np.uint64)
        fraction = bits & np.uint64(0xFFFFFFFFFFFFF)
        exponent = np.int64((bits >> np.uint64(52)) & np.uint64(0x7FF))
        acc = 0.0
        i = 52
        if fraction:
            while (fraction & np.uint64(0xFF)) == 0:
                fraction >>= np.uint64(8)
                i -= 8
            while fraction:
                if fraction & np.uint64(1):
                    acc += sigparts[i]
                i -= 1
                fraction >>= np.uint64(1)
        y = (1.0 + acc) * expsig[exponent]
        e = exppow[exponent]
        if y >= 9.99999999999999:
            y /= 10
            e += 1
        sig = np.uint64(y * 1e15)
        if sig % np.uint64(10) >= np.uint64(5):
            sig += np.uint64(10)
        sig //= np.uint64(10)
        if sig == 0:
            continue
        trail = 0
        while sig % np.uint64(10) == 0:
            sig //= np.uint64(10)
            trail += 1
        sf = 15 - trail
        if sf == 0:
            sf = 1
            e += 1
        digits[k] = sig
        power[k] = e - sf + 1
    return digits, power, negative


def round_trip(values) -> np.ndarray:
    """``values`` after ``fwrite`` and a correctly rounded read."""
    values = np.asarray(values, dtype=np.float64)
    digits, power, negative = _digits(values, SIGPARTS, EXPSIG, EXPPOW)
    text = np.char.add(np.char.add(digits.astype(str), "e"), power.astype(str))
    out = text.astype(np.float64)
    out[negative] = -out[negative]
    special = ~np.isfinite(values)
    out[special] = values[special]
    return out


def table(df: pd.DataFrame) -> pd.DataFrame:
    """Float columns of ``df`` after ``fwrite`` and a read."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype.kind == "f":
            out[col] = round_trip(out[col].to_numpy())
    return out
