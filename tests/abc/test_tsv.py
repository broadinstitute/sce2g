import gzip

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from sce2g.abc import _tsv, io


def pandas_text(df, na_rep=""):
    return df.to_csv(sep="\t", index=False, float_format="%.6f", na_rep=na_rep)


def edge_floats(n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    halves = (rng.integers(-(10**12), 10**12, n) + 0.5) / 1e6
    values = [
        rng.lognormal(-6, 8, n) * rng.choice([-1, 1], n),
        halves,
        np.nextafter(halves, np.inf),
        np.nextafter(halves, -np.inf),
        rng.uniform(-2e-6, 2e-6, n),
        np.array([0.0, -0.0, np.nan, np.inf, -np.inf, 5e-324, -5e-324, 1e300, -1e300]),
        np.array([2.0**51 / 1e6, np.nextafter(2.0**51 / 1e6, 0), 9.2e12, 123456.0000005]),
    ]
    return np.concatenate(values)


def test_fast_path_matches_pandas(monkeypatch):
    floats = edge_floats()
    n = len(floats)
    rng = np.random.default_rng(1)
    names = np.array(["ENSG1", "é", "", "chr1:1-2", "x" * 300], dtype=object)[rng.integers(0, 5, n)]
    names[::13] = None
    with np.errstate(over="ignore"):
        floats32 = floats.astype(np.float32)
    df = pd.DataFrame(
        {
            "x": floats,
            "x32": floats32,
            "i": rng.integers(-(2**63), 2**63 - 1, n, dtype=np.int64),
            "i32": rng.integers(-(2**31), 2**31 - 1, n).astype(np.int32),
            "u8": rng.integers(0, 255, n).astype(np.uint8),
            "flag": rng.random(n) < 0.5,
            "name": names,
            "text": pd.array(names, dtype="str"),
            "none": [None] * n,
        }
    )
    df.loc[0, "i"] = -(2**63)
    df.loc[1, "i"] = 2**63 - 1
    monkeypatch.setattr(_tsv, "ROWS", 997)
    assert _tsv.columns(df) is not None
    for na in ("", "NaN"):
        assert io.format_table(df, na_rep=na) == pandas_text(df, na)


@settings(max_examples=50, deadline=None)
@given(
    hnp.arrays(np.float64, st.integers(1, 300), elements=st.floats(allow_subnormal=True)),
    st.sampled_from(["", "NaN"]),
)
def test_random_floats_match_pandas(values, na):
    df = pd.DataFrame({"a": values, "b": values[::-1]})
    assert io.format_table(df, na_rep=na) == pandas_text(df, na)


@pytest.mark.parametrize(
    "df",
    [
        pd.DataFrame({"a": ["x\ty", "z"], "b": [1, 2]}),
        pd.DataFrame({"a": ['say "hi"', "z"], "b": [1, 2]}),
        pd.DataFrame({"a": pd.array([True, None], dtype="boolean"), "b": [1, 2]}),
        pd.DataFrame({"a": pd.Categorical(["x", "y"]), "b": [1, 2]}),
        pd.DataFrame({"a": pd.to_datetime(["2020-01-01", "2021-01-01"]), "b": [1, 2]}),
        pd.DataFrame({"a": [1.5, 2.5], "b": [1, "two"]}),
        pd.DataFrame({"a": [0.1, 0.2]}),
        pd.DataFrame({"a\tb": [0.1, 0.2], "c": [1, 2]}),
    ],
)
def test_other_tables_are_written_by_pandas(df):
    assert _tsv.columns(df) is None
    assert io.format_table(df, na_rep="NaN") == pandas_text(df, "NaN")


def test_empty_table_and_quoted_na():
    df = pd.DataFrame({"a": np.empty(0), "b": np.empty(0, np.int64)})
    assert io.format_table(df) == pandas_text(df)
    df = pd.DataFrame({"a": [np.nan, 1.0], "b": [1, 2]})
    assert io.format_table(df, na_rep="N\tA") == pandas_text(df, "N\tA")


def test_rows_masks(tmp_path):
    df = pd.DataFrame({"a": [0.5, np.nan, 2.0], "b": ["x", None, "z"], "c": [1, 2, 3]})
    rows = np.array([True, False, True])
    for extra in (None, pd.Categorical(["u", "v", "w"])):
        if extra is not None:
            df["d"] = extra
        io.write_tables(df, {tmp_path / "a.tsv": rows, tmp_path / "b.tsv.gz": ~rows}, na_rep="NaN")
        assert (tmp_path / "a.tsv").read_text() == pandas_text(df[rows], "NaN")
        with gzip.open(tmp_path / "b.tsv.gz", "rt") as f:
            assert f.read() == pandas_text(df[~rows], "NaN")
