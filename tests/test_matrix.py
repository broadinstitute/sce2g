import gzip

import numpy as np
import pandas as pd

from sce2g import elements, matrix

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
    frags = elements.read_fragments(path, {"chr1": 1000})
    got = matrix.accessibility(frags, peaks, ["C", "A"]).toarray()
    np.testing.assert_array_equal(got, [[0, 1], [0, 0]])


def test_read_fragments_skips_header_and_other_chromosomes(tmp_path):
    path = tmp_path / "fragments.tsv.gz"
    with gzip.open(path, "wt") as f:
        f.write("# id=x\n# pipeline=cellranger-atac\n")
        f.write("chrM\t1\t50\tA\t1\nchr1\t10\t60\tB\t1\nchr2\t5\t9\tA\t1\n")
    frags = elements.read_fragments(path, {"chr1": 100, "chr2": 100})
    assert frags.chroms[frags.chrom_codes].tolist() == ["chr1", "chr2"]
    assert frags.barcodes[frags.barcode_codes].tolist() == ["B", "A"]
    assert frags.starts.tolist() == [10, 5]
