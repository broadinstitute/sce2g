import gzip

import numpy as np
import pandas as pd
import pysam

from sce2g.abc import signal


def regions_on(chrom, starts, width):
    starts = np.asarray(starts)
    return pd.DataFrame({"chr": chrom, "start": starts, "end": starts + width})


def test_bam_counts_match_pysam(mini):
    path = mini / "dhs.bam"
    reads = signal.read_bam(path)
    regions = regions_on("chr22", np.arange(19_500_000, 20_500_000, 7_919), 500)
    with pysam.AlignmentFile(str(path)) as bam:
        want = [
            bam.count("chr22", s, e) for s, e in zip(regions["start"], regions["end"], strict=True)
        ]
        assert reads.total == bam.mapped
    assert reads.count(regions).tolist() == want


def test_tagalign_counts_and_total(mini):
    path = mini / "atac.tagAlign.gz"
    reads = signal.read_tagalign(path)
    with gzip.open(path, "rt") as f:
        rows = [line.split("\t")[:3] for line in f]
    assert reads.total == len(rows)
    starts = np.array([int(r[1]) for r in rows])
    ends = np.array([int(r[2]) for r in rows])
    regions = regions_on("chr22", [19_600_000, 19_800_000, 20_100_000], 1_000)
    want = [
        int(((starts < e) & (ends > s)).sum())
        for s, e in zip(regions["start"], regions["end"], strict=True)
    ]
    assert reads.count(regions).tolist() == want


def test_sex_chromosomes_are_doubled():
    reads = signal.Reads.from_intervals(
        "x", np.array(["chrX", "chr1"], dtype=object), np.array([10, 10]), np.array([20, 20]), 2
    )
    regions = pd.DataFrame({"chr": ["chrX", "chr1"], "start": [0, 0], "end": [100, 100]})
    assert signal.count(reads, regions).tolist() == [2, 1]
    assert signal.count(reads, regions, double_sex_chromosomes=False).tolist() == [1, 1]


def test_mean_count_averages_sources():
    a = signal.Reads.from_intervals(
        "a", np.array(["chr1"], dtype=object), np.array([5]), np.array([6]), 1
    )
    b = signal.Reads.from_intervals(
        "b", np.array(["chr1"] * 2, dtype=object), np.array([5, 7]), np.array([6, 8]), 2
    )
    regions = pd.DataFrame({"chr": ["chr1"], "start": [0], "end": [10]})
    assert signal.mean_count([a, b], regions).tolist() == [1.5]


def test_bigwig_sum_and_total(tmp_path):
    import pyBigWig

    path = tmp_path / "t.bw"
    bw = pyBigWig.open(str(path), "w")
    bw.addHeader([("chr1", 1000), ("chr2", 500)])
    bw.addEntries(["chr1", "chr1"], [10, 100], ends=[20, 200], values=[0.5, 2.0])
    bw.close()
    track = signal.BigWig.open(path)
    assert track.total == 0.5 * 10 + 2.0 * 100
    regions = pd.DataFrame(
        {"chr": ["chr1", "chr2", "chr3"], "start": [0, 0, 0], "end": [150, 100, 10]}
    )
    assert track.count(regions).tolist() == [5.0 + 100.0, 0.0, 0.0]


def test_load_dispatches_on_name(mini):
    assert isinstance(signal.load(mini / "dhs.bam"), signal.Reads)
    assert isinstance(signal.load(mini / "atac.tagAlign.gz"), signal.Reads)


def test_zero_length_reads_like_bedtools_coverage():
    starts = np.array([99, 150, 199, 200, 250, 300, 400])
    ends = np.array([100, 150, 200, 201, 350, 300, 400])
    reads = signal.Reads.from_intervals("t", np.array(["chr1"] * 7, dtype=object), starts, ends, 7)
    regions = pd.DataFrame({"chr": ["chr1", "chr1"], "start": [100, 300], "end": [200, 400]})
    assert reads.count(regions).tolist() == [2, 3]


def test_read_bam_in_script_without_main_guard(tmp_path, mini):
    import subprocess
    import sys

    script = tmp_path / "script.py"
    script.write_text(
        "from sce2g.abc import _bam, signal\n"
        "_bam._libdeflate = lambda: None\n"
        f"reads = signal.read_bam({str(mini / 'dhs.bam')!r}, threads=2)\n"
        "print(sum(len(v) for v in reads.starts.values()))\n"
    )
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True)
    assert int(out.stdout) > 0


def test_density_is_the_peak_of_smoothed_cut_sites():
    chroms = np.array(["chr1", "chrX"], dtype=object)
    starts = np.array([1000, 1003, 5000, 1000], dtype=np.int32)
    ends = np.array([1300, 1400, 5100, 1300], dtype=np.int32)
    codes = np.array([0, 0, 0, 1], dtype=np.int32)
    frags = signal.Fragments("f", codes, chroms, starts, ends)
    regions = pd.DataFrame(
        {
            "chr": ["chr1", "chr1", "chr1", "chrX", "chr2", "chr1"],
            "start": [900, 1250, 3000, 900, 0, 2000],
            "end": [1100, 1500, 3500, 1100, 500, 2000],
        }
    )
    offsets = np.arange(-40, 41)
    weights = np.exp(-0.5 * (offsets / 10) ** 2)
    weights /= weights.sum()
    want = []
    for chrom, a, b in regions.itertuples(index=False):
        rows = chroms[codes] == chrom
        cuts = np.r_[starts[rows], ends[rows] - 1] // 10
        bins = np.arange(a // 10, (b - 1) // 10 + 1)
        d = bins[:, None] - cuts[None, :]
        smooth = np.where(np.abs(d) <= 40, weights[np.clip(d + 40, 0, 80)], 0).sum(axis=1)
        want.append(smooth.max(initial=0.0) * (2 if chrom == "chrX" else 1))
    want = 1e6 * np.array(want) * 50 / (2 * len(frags))
    got = signal.density(frags, regions)
    np.testing.assert_allclose(got, want, rtol=1e-12)
    assert got[[0, 1, 3]].min() > 0
    assert got[[2, 4, 5]].tolist() == [0.0, 0.0, 0.0]  # far from cut sites, no fragments, empty
