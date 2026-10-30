import itertools

import numpy as np
import pandas as pd
import pytest

from sce2g.abc import regions, signal

SIZES = {"chr1": 100_000, "chr2": 50_000}


def peaks(rows):
    df = pd.DataFrame(rows, columns=["chr", "start", "end", "summit"])
    for col, value in (
        ("name", "p"),
        ("score", 0),
        ("strand", "."),
        ("signal", 1.0),
        ("pvalue", 1.0),
        ("qvalue", 1.0),
    ):
        df[col] = value
    return df[
        ["chr", "start", "end", "name", "score", "strand", "signal", "pvalue", "qvalue", "summit"]
    ]


def test_strongest_breaks_ties_by_position():
    table = pd.DataFrame(
        {"chr": ["chr2", "chr1", "chr1"], "start": [0, 500, 100], "end": [10, 510, 110]}
    )
    table = regions.prepare_peaks(table, SIZES)
    top = regions.strongest(table, np.array([5, 5, 5]), 2, SIZES)
    assert top[["chr", "start"]].values.tolist() == [["chr1", 100], ["chr1", 500]]


def test_candidates_from_summits():
    pk = peaks(
        [
            ("chr1", 1000, 1400, 200),
            ("chr1", 1300, 1700, 100),
            ("chr1", 9000, 9200, 50),
            ("chr2", 100, 300, 10),
        ]
    )
    reads = signal.Reads.from_intervals(
        "r",
        np.array(["chr1"] * 5 + ["chr2"], dtype=object),
        np.array([1100, 1150, 1350, 1360, 9100, 150]),
        np.array([1110, 1160, 1360, 1370, 9110, 160]),
        6,
    )
    exclusion_list = pd.DataFrame({"chr": ["chr1"], "start": [9000], "end": [9100]})
    include = pd.DataFrame({"chr": ["chr1"], "start": [50_000], "end": [50_500]})
    out = regions.candidates(
        pk, [reads], SIZES, exclusion_list=exclusion_list, include=include, n_strongest=2
    )
    assert out.values.tolist() == [["chr1", 950, 1650], ["chr1", 50_000, 50_500]]
    out = regions.candidates(pk, [reads], SIZES, n_strongest=3)
    assert out.values.tolist() == [["chr1", 950, 1650], ["chr1", 8800, 9300], ["chr2", 0, 360]]


def one_read():
    return signal.Reads.from_intervals(
        "r", np.array(["chr1"], dtype=object), np.array([1100]), np.array([1110]), 1
    )


def test_split_summits_cuts_halfway_between_summits():
    pk = peaks(
        [
            ("chr1", 1000, 1400, 200),
            ("chr1", 1300, 1700, 100),
            ("chr1", 1300, 1700, 100),  # same summit
            ("chr1", 9000, 9200, 50),
            ("chr1", 20_000, 20_400, 100),
            ("chr1", 20_200, 20_600, 200),
            ("chr1", 29_900, 30_600, 100),  # three summits of one peak
            ("chr1", 29_900, 30_600, 300),
            ("chr1", 29_900, 30_600, 600),
            ("chr2", 0, 300, 0),
            ("chr2", 0, 300, 1),  # cut at 0 is not inside [0, 251)
        ]
    )
    include = pd.DataFrame(
        {"chr": ["chr1", "chr1", "chr1"], "start": [1600, 20_000, 50_000],
         "end": [2100, 20_500, 50_500]}
    )  # fmt: skip
    # [20_500, 20_550) overlaps one piece of [19_850, 20_650); the whole region is removed, and its
    # summits do not cut the TSS window [20_000, 20_500)
    exclusion_list = pd.DataFrame(
        {"chr": ["chr1", "chr1"], "start": [9000, 20_500], "end": [9100, 20_550]}
    )
    out = regions.candidates(
        pk, [one_read()], SIZES, exclusion_list=exclusion_list, include=include,
        split_summits=True,
    )  # fmt: skip
    assert out.values.tolist() == [
        ["chr1", 950, 1300],
        ["chr1", 1300, 2100],  # the TSS window extends the outer piece
        ["chr1", 20_000, 20_500],  # summits of an excluded region: whole
        ["chr1", 29_750, 30_100],
        ["chr1", 30_100, 30_350],
        ["chr1", 30_350, 30_750],
        ["chr1", 50_000, 50_500],  # no summit: whole
        ["chr2", 0, 251],
    ]


def brute_split(whole, chroms, summits):
    """Pieces of each region, cut halfway between consecutive distinct summits inside it."""
    out = []
    for chrom, start, end in whole.itertuples(index=False):
        inside = sorted(
            {s for c, s in zip(chroms, summits, strict=True) if c == chrom and start <= s < end}
        )
        cuts = [(a + b) // 2 for a, b in itertools.pairwise(inside)]
        bounds = [start, *(cut for cut in cuts if start < cut < end), end]
        out += [[chrom, a, b] for a, b in itertools.pairwise(bounds)]
    return out


def test_split_pieces_match_brute_force():
    rng = np.random.default_rng(0)
    starts = np.sort(rng.integers(0, 99_000, 300))
    widths = rng.integers(50, 600, 300)
    rows = zip(starts, starts + widths, rng.integers(0, 50, 300), strict=True)
    pk = peaks([("chr1", s, e, o) for s, e, o in rows])
    tss = rng.integers(0, 99_000, 30)
    include = pd.DataFrame({"chr": "chr1", "start": tss, "end": tss + 500})
    whole = regions.candidates(pk, [one_read()], SIZES, include=include)
    split = regions.candidates(pk, [one_read()], SIZES, include=include, split_summits=True)
    summits = (pk["start"] + pk["summit"]).tolist()  # every peak is kept
    assert split.values.tolist() == brute_split(whole, pk["chr"].tolist(), summits)
    assert len(split) > len(whole)


def test_split_refuses_rank_qnorm():
    with pytest.raises(ValueError, match="qnorm_method='quantile'"):
        regions.check_split(True, "rank")
    for split, method in ((True, "quantile"), (True, None), (False, "rank")):
        regions.check_split(split, method)
    table = pd.DataFrame(
        {"chr": ["chr1", "chr2", "chr1"], "start": [500, 0, 0], "end": [900, 500, 100]}
    )
    assert not regions.book_ended(table)  # chr2 ends where a chr1 region starts
    table.loc[2, "end"] = 500
    assert regions.book_ended(table)


@pytest.mark.parametrize(
    "name", ["peaks.bed", "peaks.bed.gz", "peaks.narrowPeak", "peaks.narrowPeak.gz"]
)
def test_read_peaks_formats(tmp_path, name):
    import gzip

    from sce2g.abc import io

    rows = ["chr1\t100\t201\tp1\t0\t.\t5\t3\t2\t30", "chr1\t500\t600\tp2\t0\t.\t5\t3\t2\t10"]
    if "bed" in name:
        rows = ["\t".join(r.split("\t")[:3]) for r in rows]
    text = "\n".join(rows) + "\n"
    path = tmp_path / name
    if name.endswith(".gz"):
        with gzip.open(path, "wt") as f:
            f.write(text)
    else:
        path.write_text(text)
    peaks = io.read_peaks(path)
    expected = [30, 10] if "narrowPeak" in name else [50, 50]
    assert peaks["summit"].tolist() == expected
    assert peaks["start"].tolist() == [100, 500]
