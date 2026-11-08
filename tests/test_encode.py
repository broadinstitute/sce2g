"""Toy tests of sce2g.encode (no network)."""

import numpy as np
import pandas as pd
import pyBigWig
import pytest

from sce2g import arc, encode
from sce2g.store import Store
from tests.test_predictors import toy_inputs, toy_rna_inputs

# signal 1 on [0, 10), 3 on [10, 20), 0 on [20, 30) (no record), 2 on [30, 40)
STARTS, ENDS, VALUES = [0, 10, 30], [10, 20, 40], [1.0, 3.0, 2.0]


def per_base(starts, ends, values, size):
    signal = np.zeros(size)
    for start, end, value in zip(starts, ends, values, strict=True):
        signal[start:end] = value
    return signal


def test_interval_means_of_a_toy_signal():
    elements = [(0, 40), (5, 15), (15, 35), (20, 30), (9, 10), (10, 11), (40, 50), (45, 60)]
    starts, ends = np.array(elements).T
    # whole signal, two records, record-gap-record, gap only, last and first base of a record
    # (half-open), past the last record
    expected = [1.5, 2.0, 1.25, 0.0, 1.0, 3.0, 0.0, 0.0]
    np.testing.assert_allclose(encode.interval_means(STARTS, ENDS, VALUES, starts, ends), expected)


def test_interval_means_match_per_base_means():
    rng = np.random.default_rng(0)
    edges = np.sort(rng.choice(np.arange(1, 5000), 400, replace=False))
    starts, ends = edges[0::2], edges[1::2]  # disjoint records with gaps
    ends[:-1:5] = starts[1::5]  # every fifth record book-ended with the next
    values = rng.random(len(starts)) * 10
    a = rng.integers(0, 5100, 300)
    b = a + rng.integers(1, 400, 300)
    signal = per_base(starts, ends, values, 6000)
    expected = [signal[i:j].mean() for i, j in zip(a, b, strict=True)]
    np.testing.assert_allclose(encode.interval_means(starts, ends, values, a, b), expected)


def test_interval_means_without_records_or_with_overlaps():
    np.testing.assert_array_equal(encode.interval_means([], [], [], [0, 5], [10, 6]), [0.0, 0.0])
    with pytest.raises(ValueError, match="overlap"):
        encode.interval_means([0, 5], [10, 20], [1.0, 1.0], [0], [10])


def toy_bigwig(tmp_path):
    path = str(tmp_path / "toy.bw")
    bw = pyBigWig.open(path, "w")
    bw.addHeader([("chr1", 100), ("chr2", 100)])
    bw.addEntries(["chr1"] * 3, STARTS, ends=ENDS, values=VALUES)
    bw.close()
    return path


def test_chrom_means_reads_a_bigwig(tmp_path):
    path = toy_bigwig(tmp_path)
    starts, ends = np.array([0, 5, 15]), np.array([40, 15, 35])
    np.testing.assert_allclose(encode.chrom_means(path, "chr1", starts, ends), [1.5, 2.0, 1.25])
    # a chromosome without records, and one the file lacks
    np.testing.assert_array_equal(encode.chrom_means(path, "chr2", starts, ends), [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(encode.chrom_means(path, "chrX", starts, ends), [0.0, 0.0, 0.0])


def test_element_marks_of_signal_and_peak_tracks(tmp_path, monkeypatch):
    peaks = pd.DataFrame({"chr": "chr1", "start": [12], "end": [14], "signal": [4.0]})
    monkeypatch.setattr(encode, "read_peaks", lambda url: peaks)
    elements = pd.DataFrame({"chr": ["chr1", "chr2"], "start": [5, 0], "end": [15, 10]})
    table = pd.DataFrame(
        {"track": ["element_h3k27ac", "element_ctcf_peak", "element_h3k4me1"],
         "output_type": [encode.SIGNAL, encode.PEAKS, encode.SIGNAL],
         "accession": ["F1", "F2", None], "stream": [toy_bigwig(tmp_path), "peaks", None]}
    )  # fmt: skip
    out = encode.element_marks(elements, table, workers=1)
    assert list(out.columns) == ["chr", "start", "end", "element_h3k27ac", "element_ctcf_peak"]
    np.testing.assert_allclose(out["element_h3k27ac"], [2.0, 0.0])
    np.testing.assert_allclose(out["element_ctcf_peak"], [4.0, 0.0])


def test_peak_max_takes_the_largest_overlapping_peak():
    elements = pd.DataFrame(
        {"chr": ["chr1"] * 3 + ["chr2"], "start": [0, 100, 300, 0], "end": [50, 200, 400, 10]}
    )
    peaks = pd.DataFrame(
        {"chr": "chr1", "start": [40, 150, 199, 400], "end": [60, 160, 250, 450],
         "signal": [2.0, 5.0, 7.0, 9.0]}
    )  # fmt: skip
    # the last peak starts at the end of the third element (half-open): no overlap
    np.testing.assert_array_equal(encode.peak_max(elements, peaks), [2.0, 7.0, 0.0, 0.0])


def test_tracks_take_mint_chip_files_of_unperturbed_experiments(monkeypatch):
    experiments = [{"@id": "/experiments/E1/", "assay_title": "Mint-ChIP-seq"}]  # E2: perturbed
    file = {"href": "/files/F/@@download/F.bigWig", "date_created": "2021-05-11", "md5sum": "0",
            "file_size": 1}  # fmt: skip
    files = [
        file | {"accession": "F1", "dataset": "/experiments/E1/", "biological_replicates": [1]},
        file | {"accession": "F2", "dataset": "/experiments/E1/", "biological_replicates": [1, 2]},
        file | {"accession": "F3", "dataset": "/experiments/E2/", "biological_replicates": [1, 2]},
    ]

    def search(**params):  # the portal has H3K27ac Mint-ChIP-seq only
        if params["target.label"] != "H3K27ac" or "Mint-ChIP-seq" not in params["assay_title"]:
            return []
        return experiments if params["type"] == "Experiment" else files

    monkeypatch.setattr(encode, "search", search)
    monkeypatch.setattr(encode, "resolve", lambda url: url)
    table = encode.tracks("WTC11").set_index("track")
    assert table.loc["element_h3k27ac", ["accession", "assay"]].tolist() == ["F2", "Mint-ChIP-seq"]
    assert table.loc["element_h3k4me1", "assay"] == "Histone ChIP-seq, Mint-ChIP-seq"
    assert table["accession"].drop("element_h3k27ac").isna().all()


def test_to_reference_scale_maps_the_reference_onto_itself_and_ties_to_their_middle_rank():
    reference = pd.DataFrame({"chr": "chr1", "start": range(5), "end": range(1, 6),
                              "element_h3k27ac": [2.0, 0.0, 5.0, 0.0, 1.0]})  # fmt: skip
    pd.testing.assert_frame_equal(encode.to_reference_scale(reference, reference), reference)
    # the three zeros share rank 2 of 4, fraction 1/3: the reference's quantile there is 1/3
    marks = reference.iloc[:4].assign(element_h3k27ac=[0.0, 3.0, 0.0, 0.0])
    mapped = encode.to_reference_scale(marks, reference)["element_h3k27ac"]
    np.testing.assert_allclose(mapped, [1 / 3, 5, 1 / 3, 1 / 3])


def marks_of(inputs):
    pairs = inputs.pairs
    return pairs[["chr", "start", "end"]].assign(
        element_h3k27ac=[4.0, 1.0, 0.0], element_ctcf_peak=[0.0, 3.0, 1.0]
    )


@pytest.mark.parametrize("rna", [False, True])
def test_add_marks_adds_the_h3k27ac_abc(tmp_path, rna):
    inputs = toy_rna_inputs() if rna else toy_inputs()
    inputs.pairs["is_self_promoter"] = False
    store = Store.create(tmp_path / "s", inputs, {})
    added = encode.add_marks(store, marks_of(inputs))
    scores = ["abc_h3k27ac", "arc_h3k27ac"] if rna else ["abc_h3k27ac"]
    assert added == ["element_h3k27ac", "element_ctcf_peak", *scores]
    out = store.features(added)
    numerator = (
        np.sqrt(inputs.pairs["element_activity"] * [4.0, 1.0, 0.0]) * inputs.pairs["contact"]
    )
    np.testing.assert_allclose(out["abc_h3k27ac"], numerator / numerator.sum())  # one gene
    np.testing.assert_allclose(out["element_ctcf_peak"], [0.0, 3.0, 1.0])
    if rna:
        kendall = store.features(["kendall"])["kendall"].to_numpy()
        want = arc.integrate(out["abc_h3k27ac"].to_numpy(), kendall)
        np.testing.assert_allclose(out["arc_h3k27ac"], want)


def test_add_marks_without_h3k27ac_adds_only_the_marks(tmp_path):
    inputs = toy_inputs()
    store = Store.create(tmp_path / "s", inputs, {})
    marks = marks_of(inputs).drop(columns="element_h3k27ac")
    assert encode.add_marks(store, marks) == ["element_ctcf_peak"]
