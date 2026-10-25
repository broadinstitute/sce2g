import numpy as np
import pandas as pd
import pysam
import pytest

from sce2g.abc import _bam, signal

REFS = [("chr1", 10_000), ("chr2", 5_000)]
# name, reference id, position, CIGAR, flag, sequence length
RECORDS = [
    ("match", 0, 100, "10M", 0, 10),
    ("deletion", 0, 100, "5M3D5M", 0, 10),
    ("clipped", 0, 150, "10S", 0, 10),
    ("eq_diff", 0, 200, "2S4=1X3=", 0, 10),
    ("skip", 0, 300, "5M100N5M", 0, 10),
    ("unmapped_placed", 0, 400, None, 4, 10),
    ("duplicate", 0, 500, "10M", 1024, 10),
    ("secondary", 0, 600, "10M", 256, 0),
    ("no_cigar", 0, 700, None, 0, 10),
    ("first", 1, 0, "10M", 0, 10),
    ("past_end", 1, 4995, "10M", 0, 10),
    ("unplaced", -1, -1, None, 4, 10),
]


def write_bam(path):
    header = {
        "HD": {"VN": "1.6", "SO": "coordinate"},
        "SQ": [{"SN": n, "LN": n_bp} for n, n_bp in REFS],
    }
    with pysam.AlignmentFile(str(path), "wb", header=header) as out:
        for name, tid, pos, cigar, flag, length in RECORDS:
            read = pysam.AlignedSegment(out.header)
            read.query_name = name
            read.flag = flag
            read.reference_id = tid
            read.reference_start = pos
            read.mapping_quality = 30
            if cigar:
                read.cigarstring = cigar
            if length:
                read.query_sequence = "A" * length
            out.write(read)
    pysam.index(str(path))
    return path


def pysam_reads(path):
    with pysam.AlignmentFile(str(path)) as bam:
        total = bam.mapped
    return signal._read_bam_pysam(path, total, 1)


def assert_same(a, b):
    assert a.total == b.total
    assert list(a.starts) == list(b.starts)
    for chrom in a.starts:
        assert np.array_equal(a.starts[chrom], b.starts[chrom])
        assert np.array_equal(a.ends[chrom], b.ends[chrom])


def test_record_intervals(tmp_path):
    reads = signal.read_bam(write_bam(tmp_path / "t.bam"), threads=2)
    assert reads.total == 10
    assert reads.starts["chr1"].tolist() == [100, 100, 150, 200, 300, 400, 500, 600, 700]
    assert reads.ends["chr1"].tolist() == [110, 113, 151, 208, 401, 410, 510, 610, 701]
    assert reads.starts["chr2"].tolist() == [0, 4995]
    assert reads.ends["chr2"].tolist() == [10, 5005]
    assert_same(reads, pysam_reads(tmp_path / "t.bam"))


@pytest.mark.parametrize("name", ["dhs.bam", "h3k27ac.bam"])
@pytest.mark.parametrize(("window", "threads"), [(1, 3), (3, 3), (_bam.WINDOW, 3), (1, 64)])
def test_matches_pysam(mini, monkeypatch, name, window, threads):
    monkeypatch.setattr(_bam, "WINDOW", window)
    assert_same(signal.read_bam(mini / name, threads=threads), pysam_reads(mini / name))


def test_without_libdeflate_reads_with_pysam(mini, monkeypatch):
    fast = signal.read_bam(mini / "dhs.bam", threads=2)
    monkeypatch.setattr(_bam, "_libdeflate", lambda: None)
    assert_same(signal.read_bam(mini / "dhs.bam", threads=2), fast)


def test_truncated_or_corrupt_file(tmp_path, mini):
    data = bytearray((mini / "dhs.bam").read_bytes())
    offsets, sizes, _, _ = _bam._scan_blocks(np.frombuffer(bytes(data), np.uint8))
    (tmp_path / "cut.bam").write_bytes(data[: int(offsets[3]) + 100])
    with pytest.raises(ValueError, match="truncated"):
        _bam.read_intervals(tmp_path / "cut.bam")
    (tmp_path / "no_eof.bam").write_bytes(data[: int(offsets[3])])
    with pytest.raises(_bam.Unsupported, match="end-of-file"):
        _bam.read_intervals(tmp_path / "no_eof.bam")
    data[int(offsets[2] + sizes[2] // 2)] ^= 0xFF
    (tmp_path / "bad.bam").write_bytes(data)
    with pytest.raises(ValueError, match="corrupt"):
        _bam.read_intervals(tmp_path / "bad.bam")


def test_other_formats_are_unsupported(tmp_path):
    for text in ["@HD\tVN:1.6\n", "@HD\tVN:1.6\n@SQ\tSN:chr1\tLN:1000\n"]:
        (tmp_path / "plain.sam").write_text(text)
        with pytest.raises(_bam.Unsupported):
            _bam.read_intervals(tmp_path / "plain.sam")


def test_no_threads_left_behind(tmp_path, mini):
    import threading

    from sce2g.abc import io

    before = threading.active_count()
    reads = signal.read_bam(mini / "dhs.bam", threads=4)
    io.write_table(pd.DataFrame({"chr": list(reads.starts)}), tmp_path / "t.tsv.gz")
    assert threading.active_count() == before
