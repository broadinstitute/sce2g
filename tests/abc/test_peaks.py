import threading

import pandas as pd
import pytest

from abcmodel import peaks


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


@pytest.mark.slow
def test_fragment_groups_in_one_child_process(mini, monkeypatch):
    import subprocess

    from abcmodel import signal

    table = signal._read_fragment_table(mini / "fragments.tsv.gz", None)
    chroms, starts, ends = table[:3]
    half = len(starts) // 2
    groups = {"a": (chroms[:half], starts[:half], ends[:half]), "b": (chroms, starts, ends)}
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
