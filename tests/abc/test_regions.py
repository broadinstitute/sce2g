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
