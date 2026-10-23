"""Doubles as written by data.table's ``fwrite`` (15 significant digits) and read back.

A port of ``writeFloat64`` in data.table 1.15.2 ``src/fwrite.c``, with its lookup tables.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

_lines = [
    line.split()
    for line in (Path(__file__).with_name("fwrite_tables.txt")).read_text().splitlines()
    if not line.startswith("#")
]
SIGPARTS = np.array([float(v) for v in _lines[0]])
EXPSIG = np.array([float(v) for v in _lines[1]])
EXPPOW = np.array([int(v) for v in _lines[2]], dtype=np.int64)


@njit(cache=True, parallel=True)
def _digits(values, sigparts, expsig, exppow):
    """Significant digits and decimal exponent of each written value (digits 0 for 0)."""
    n = len(values)
    digits = np.zeros(n, np.uint64)
    power = np.zeros(n, np.int64)
    negative = np.zeros(n, np.bool_)
    for k in prange(n):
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


def round_trip(values, *, reader: str = "exact") -> np.ndarray:
    """``values`` after ``fwrite`` and a read: correctly rounded, or by pandas' C parser."""
    values = np.asarray(values, dtype=np.float64)
    digits, power, negative = _digits(values, SIGPARTS, EXPSIG, EXPPOW)
    if reader == "pandas":
        out = _pandas_read(digits, power, POW10)
    else:  # correctly rounded
        out, slow = _exact_fast(digits, power, POW10)
        if slow.any():
            import pyarrow as pa
            import pyarrow.compute as pc

            text = pc.binary_join_element_wise(
                pc.cast(pa.array(digits[slow]), pa.string()),
                pc.cast(pa.array(power[slow]), pa.string()),
                "e",
            )
            out[slow] = pc.cast(text, pa.float64()).to_numpy()
    out[negative] = -out[negative]
    special = ~np.isfinite(values)
    out[special] = values[special]
    return out


POW10 = np.array([float(10**k) for k in range(309)])


@njit(cache=True, parallel=True)
def _exact_fast(digits, power, pow10):
    """``digits * 10**power`` where one exact operation rounds it correctly (Clinger's fast path)."""
    out = np.zeros(len(digits))
    slow = np.zeros(len(digits), np.bool_)
    for k in prange(len(digits)):
        d = digits[k]
        p = power[k]
        if d == 0:
            continue
        if d < np.uint64(2**53) and -22 <= p <= 22:
            out[k] = float(d) * pow10[p] if p >= 0 else float(d) / pow10[-p]
        else:
            slow[k] = True
    return out, slow


@njit(cache=True, parallel=True)
def _pandas_read(digits, power, pow10):
    """pandas' default float parser (``precise_xstrtod``) on the text fwrite writes for each value."""
    out = np.zeros(len(digits))
    for k in prange(len(digits)):
        text = np.empty(20, np.int64)
        d = digits[k]
        if d == 0:
            continue
        sf = 0
        while d:
            text[sf] = d % 10
            d //= np.uint64(10)
            sf += 1
        text[:sf] = text[:sf][::-1].copy()
        p = power[k]
        exp10 = p + sf - 1
        dr = sf - exp10 - 1
        if dr <= 0:
            width = sf - dr
        elif sf > dr:
            width = sf + 1
        else:
            width = dr + 2
        scientific = width > sf + (1 if sf > 1 else 0) + 2 + (3 if abs(exp10) > 99 else 2)
        # digits of the integer part, zeros after the point, then the remaining digits
        if scientific:
            n_int, lead, written_exp = 1, 0, exp10
        elif sf + p > 0:
            n_int, lead, written_exp = sf + p, 0, 0
        else:
            n_int, lead, written_exp = 1, -(sf + p), 0
        zero_int = not scientific and sf + p <= 0
        number = 0.0
        exponent = 0
        num_digits = 0
        num_decimals = 0
        for i in range(n_int):
            digit = 0 if (zero_int or i >= sf) else text[i]
            if num_digits < 17:
                number = number * 10.0 + digit
                num_digits += 1
            else:
                exponent += 1
        start = 0 if zero_int else min(n_int, sf)
        n_dec = lead + sf - start
        for i in range(n_dec):
            if num_digits >= 17:
                break
            digit = 0 if i < lead else text[start + i - lead]
            number = number * 10.0 + digit
            num_digits += 1
            num_decimals += 1
        exponent += written_exp - num_decimals
        if exponent > 0:
            number *= pow10[exponent]
        elif exponent < -308:
            number = number / pow10[-308 - exponent] / pow10[308]
        else:
            number /= pow10[-exponent]
        out[k] = number
    return out


def _decimal(digits: int, power: int, scipen: int = 0) -> str:
    """The text fwrite writes for ``digits`` times ``10**power``."""
    if digits == 0:
        return "0"
    text = str(digits)
    sf = len(text)
    exp = power + sf - 1
    dr = sf - exp - 1
    if dr <= 0:
        width = sf - dr
    elif sf > dr:
        width = sf + 1
    else:
        width = dr + 2
    if width <= sf + (sf > 1) + 2 + (3 if abs(exp) > 99 else 2) + scipen:
        if power >= 0:
            return text + "0" * power
        point = sf + power
        if point > 0:
            return f"{text[:point]}.{text[point:]}"
        return f"0.{'0' * -point}{text}"
    mantissa = text[0] + ("." + text[1:] if sf > 1 else "")
    return f"{mantissa}e{'-' if exp < 0 else '+'}{abs(exp):02d}"


def table(df: pd.DataFrame, *, reader: str = "exact") -> pd.DataFrame:
    """Float columns of ``df`` after ``fwrite`` and a read."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype.kind == "f":
            out[col] = round_trip(out[col].to_numpy(), reader=reader)
    return out
