import gzip

import numpy as np
import pandas as pd

from sce2g import matrix

DATA = __import__("pathlib").Path(__file__).parent / "data"


def test_r_sample_seed_123():
    table = pd.read_csv(DATA / "r_sample_seed123.tsv", sep="\t")
    for n, values in zip(table["n"], table["first_50_of_sample_minus_1"], strict=True):
        expected = [int(v) for v in values.split(",")]
        assert matrix.RSampler(123).sample(int(n), len(expected)) == expected


def test_select_cells_keeps_small_sets():
    assert matrix.select_cells(["a", "b"], 5) == ["a", "b"]


def test_accessibility_half_open_overlaps(tmp_path):
    rows = [
        ("chr1", 100, 200, "A"),  # overlaps peak 1
        ("chr1", 50, 100, "B"),  # ends at peak 1 start: no overlap
        ("chr1", 199, 300, "B"),  # last base of peak 1
        ("chr1", 250, 260, "C"),  # between peaks
        ("chr2", 10, 20, "A"),  # other chromosome
    ]
    path = tmp_path / "fragments.tsv.gz"
    with gzip.open(path, "wt") as f:
        for chrom, start, end, cell in rows:
            f.write(f"{chrom}\t{start}\t{end}\t{cell}\t1\n")
    peaks = pd.DataFrame({"chr": ["chr1", "chr1"], "start": [100, 300], "end": [200, 400]})
    got = matrix.accessibility(path, peaks, ["A", "B", "C"]).toarray()
    np.testing.assert_array_equal(got, [[1, 1, 0], [0, 0, 0]])
