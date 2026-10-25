import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from sce2g.abc import _intervals

SIZES = {"chr1": 1000, "chr2": 500}


def table(rows):
    return pd.DataFrame(rows, columns=["chr", "start", "end"])


def test_merge_book_ended_and_max():
    df = table([("chr1", 0, 10), ("chr1", 10, 20), ("chr1", 25, 30), ("chr2", 5, 8)])
    df["count"] = [1, 5, 2, 3]
    out = _intervals.merge(df, value="count")
    assert out[["start", "end"]].values.tolist() == [[0, 20], [25, 30], [5, 8]]
    assert out["count"].tolist() == [5, 2, 3]


def test_merge_nested():
    out = _intervals.merge(table([("chr1", 0, 100), ("chr1", 10, 20), ("chr1", 50, 120)]))
    assert out[["start", "end"]].values.tolist() == [[0, 120]]


def test_sort_uses_chrom_sizes_order():
    out = _intervals.sort(table([("chr2", 1, 2), ("chr1", 5, 6), ("chr1", 1, 2)]), SIZES)
    assert out["chr"].tolist() == ["chr1", "chr1", "chr2"]
    assert out["start"].tolist() == [1, 5, 1]


def test_slop_clips_to_chromosome():
    out = _intervals.slop(table([("chr1", 100, 100), ("chr2", 400, 450)]), 250, SIZES)
    assert out[["start", "end"]].values.tolist() == [[0, 350], [150, 500]]


def test_in_bounds():
    df = table([("chr1", 0, 10), ("chr1", 1000, 1010), ("chr3", 0, 10), ("chr2", 499, 600)])
    assert _intervals.in_bounds(df, SIZES).tolist() == [True, False, False, True]


intervals = st.lists(
    st.tuples(st.integers(0, 200), st.integers(1, 50)).map(lambda t: (t[0], t[0] + t[1])),
    min_size=1,
    max_size=30,
)


@settings(max_examples=200, deadline=None)
@given(intervals, intervals)
def test_overlap_pairs_matches_brute_force(a, b):
    a_df = table([("chr1", s, e) for s, e in a])
    b_df = table([("chr1", s, e) for s, e in b])
    ia, ib = _intervals.overlap_pairs(a_df, b_df)
    got = sorted(zip(ia.tolist(), ib.tolist(), strict=True))
    want = sorted(
        (i, j)
        for i, (s1, e1) in enumerate(a)
        for j, (s2, e2) in enumerate(b)
        if s1 < e2 and e1 > s2
    )
    assert got == want


@settings(max_examples=200, deadline=None)
@given(intervals, intervals)
def test_count_overlaps_matches_brute_force(reads, regions):
    starts = np.sort([s for s, _ in reads])
    ends = np.sort([e for _, e in reads])
    rs = np.array([s for s, _ in regions])
    re_ = np.array([e for _, e in regions])
    got = _intervals.count_overlaps(starts, ends, rs, re_)
    want = [sum(s < e2 and e > s2 for s, e in reads) for s2, e2 in regions]
    assert got.tolist() == want


def test_zero_length_intervals_are_padded():
    starts, ends = _intervals._padded(np.array([10, 20]), np.array([10, 30]))
    assert starts.tolist() == [9, 20]
    assert ends.tolist() == [11, 30]


@settings(max_examples=200, deadline=None)
@given(intervals, intervals)
def test_overlaps_any_matches_pairs(a, b):
    a_df = table([("chr1", s, e) for s, e in a])
    b_df = table([("chr1", s, e) for s, e in b])
    ia, _ = _intervals.overlap_pairs(a_df, b_df)
    expected = np.zeros(len(a), bool)
    expected[ia] = True
    assert _intervals.overlaps_any(a_df, b_df).tolist() == expected.tolist()
