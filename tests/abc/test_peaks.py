import threading

import numpy as np
import pandas as pd
import pytest

from sce2g.abc import peaks, signal


def fragment_table(path):
    frags = signal.Fragments.read(path, barcodes=False)
    return frags.chroms[frags.chrom_codes], frags.starts, frags.ends


def test_callpeak_args_formats():
    assert peaks.callpeak_args(["a.tagAlign.gz"], "out")[2] == "BED"
    args = peaks.callpeak_args(["a.bam"], "out", pvalue=0.05)
    assert args[2] == "AUTO"
    assert args[args.index("-p") + 1] == "0.05"
    assert args[-2:] == ["-t", "a.bam"]


@pytest.mark.slow
def test_call_mini(tmp_path, mini):
    table = peaks.call([mini / "dhs.bam"], tmp_path)
    assert len(table) > 100
    assert (table["summit"] < table["end"] - table["start"]).all()


@pytest.mark.slow
def test_call_with_other_threads_alive(tmp_path, mini):
    stop = threading.Event()
    thread = threading.Thread(target=stop.wait)
    thread.start()
    try:
        table = peaks.call([mini / "dhs.bam"], tmp_path / "threads")
    finally:
        stop.set()
        thread.join()
    pd.testing.assert_frame_equal(table, peaks.call([mini / "dhs.bam"], tmp_path / "main"))


def test_macs3_script_without_path(monkeypatch):
    monkeypatch.setenv("PATH", "")
    assert peaks._macs3_script().endswith("macs3")


def test_tag_size_of_fragment_reads():
    # + reads of length (end - start) // 2 come first; empty ones are not counted
    starts = np.array([0, 10, 20])
    assert peaks._tag_size(starts, starts + np.array([1, 41, 61])) == 25
    assert peaks._tag_size(starts[:1], starts[:1] + 5) == 2
    assert peaks._tag_size(starts[:1], starts[:1] + 1) == -1


def test_fragments_need_macs3():
    with pytest.raises(ValueError, match="MACS3"):
        peaks.call_fragments(np.array(["chr1"]), np.array([0]), np.array([100]), executable="macs2")


@pytest.mark.slow
def test_fragments_match_tagalign(tmp_path, mini):
    chroms, starts, ends = fragment_table(mini / "fragments.tsv.gz")
    mid = (starts + ends) // 2
    reads = pd.DataFrame(
        {
            "chr": np.concatenate([chroms, chroms]),
            "start": np.concatenate([starts, mid + 1]),
            "end": np.concatenate([mid, ends]),
            "name": "N",
            "score": 1000,
            "strand": np.repeat(["+", "-"], len(starts)),
        }
    )
    path = tmp_path / "reads.tagAlign"
    reads.to_csv(path, sep="\t", header=False, index=False)
    expected = peaks.call([path], tmp_path)
    pd.testing.assert_frame_equal(peaks.call_fragments(chroms, starts, ends), expected)


@pytest.mark.slow
def test_fragment_groups_in_one_child_process(mini, monkeypatch):
    import subprocess

    chroms, starts, ends = fragment_table(mini / "fragments.tsv.gz")
    half = len(starts) // 2
    groups = {"a/1": (chroms[:half], starts[:half], ends[:half]), "b": (chroms, starts, ends)}
    inline = peaks.call_fragment_groups(groups)
    calls = []
    run = subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: calls.append(a) or run(*a, **k))
    stop = threading.Event()
    thread = threading.Thread(target=stop.wait)
    thread.start()
    try:
        child = peaks.call_fragment_groups(groups)
    finally:
        stop.set()
        thread.join()
    assert len(calls) == 1
    for name in groups:
        pd.testing.assert_frame_equal(child[name], inline[name])
