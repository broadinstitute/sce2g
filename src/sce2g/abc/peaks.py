"""Peak calling with MACS3."""

from __future__ import annotations

import json
import logging
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from abcmodel import io

log = logging.getLogger(__name__)

CALLPEAK_FLAGS = (
    "--shift",
    "-75",
    "--extsize",
    "150",
    "--nomodel",
    "--keep-dup",
    "all",
    "--call-summits",
)


def callpeak_args(
    files: Sequence[io.PathLike],
    outdir: io.PathLike,
    *,
    name: str = "macs2",
    pvalue: float = 0.1,
    genome_size: str = "hs",
) -> list[str]:
    """``callpeak`` arguments used by ABC; tagAlign inputs are read as BED."""
    files = [str(f) for f in files]
    fmt = "BED" if any("tagAlign" in f for f in files) else "AUTO"
    return [
        "callpeak",
        "-f", fmt,
        "-g", str(genome_size),
        "-p", str(pvalue),
        "-n", name,
        *CALLPEAK_FLAGS,
        "--outdir", str(outdir),
        "-t", *files,
    ]  # fmt: skip


def call(
    files: Sequence[io.PathLike],
    outdir: io.PathLike,
    *,
    name: str = "macs2",
    pvalue: float = 0.1,
    genome_size: str = "hs",
    threads: int | None = None,
    executable: str = "macs3",
) -> pd.DataFrame:
    """Call accessibility peaks with summits and return the narrowPeak table.

    Parameters
    ----------
    files
        BAM or tagAlign files, pooled.
    outdir
        Directory for the MACS output files (``<name>_peaks.narrowPeak``, summits, xls).
    name
        Output prefix.
    pvalue
        p-value cutoff.
    genome_size
        Effective genome size or MACS shortcut (``hs``, ``mm``).
    threads
        CPU budget for MACS3 (``--threads``).
    executable
        ``"macs3"`` runs MACS3 in-process, or in a child Python process when other Python threads
        are running (as in Jupyter and marimo), so that MACS3 can use worker processes. Any other
        value (e.g. ``"macs2"``) runs that program.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    args = callpeak_args(files, outdir, name=name, pvalue=pvalue, genome_size=genome_size)
    if executable == "macs3":
        _run_macs3([args + (["--threads", str(threads)] if threads else [])])
    else:
        log.info("running %s %s", executable, " ".join(args))
        subprocess.run([executable, *args], check=True)
    return io.read_narrowpeak(outdir / f"{name}_peaks.narrowPeak")


def call_fragments(
    chroms: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    *,
    name: str = "macs2",
    workdir: io.PathLike | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Call peaks on fragments split into two reads each, as in ABC's scATAC-seq tagAlign files.

    Read 1 is ``[start, mid)`` on the + strand and read 2 ``[mid + 1, end)`` on the - strand, so
    MACS3 sees a cut at each fragment end. Other arguments are passed to
    :func:`call_fragment_groups`.
    """
    return call_fragment_groups({name: (chroms, starts, ends)}, workdir=workdir, **kwargs)[name]


def call_fragment_groups(
    groups: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    workdir: io.PathLike | None = None,
    pvalue: float = 0.1,
    genome_size: str = "hs",
    threads: int | None = None,
    executable: str = "macs3",
) -> dict[str, pd.DataFrame]:
    """Call peaks for several groups of fragments, as :func:`call_fragments`.

    ``groups`` maps each name to the chromosomes, starts and ends of its fragments. MACS3 calls
    all groups in one process, on reads passed in memory.
    """
    if executable != "macs3":
        raise ValueError("fragments need MACS3; call other programs with peaks.call on tagAlign")
    extra = ["--threads", str(threads)] if threads else []
    with tempfile.TemporaryDirectory(dir=workdir or os.environ.get("TMPDIR")) as tmp:
        batch, reads = [], []
        for i, (name, (chroms, starts, ends)) in enumerate(groups.items()):
            outdir = Path(tmp) / str(i)
            outdir.mkdir()
            args = callpeak_args(
                ["reads"], outdir, name=str(name), pvalue=pvalue, genome_size=genome_size
            )
            batch.append(args + extra)
            codes, labels = pd.factorize(chroms)
            reads.append((codes, np.array(labels, dtype=str), starts, ends))
        _run_macs3(batch, reads)
        return {
            name: io.read_narrowpeak(Path(tmp) / str(i) / "peaks.narrowPeak")
            for i, name in enumerate(groups)
        }


def _tag_size(starts: np.ndarray, ends: np.ndarray) -> int:
    """MACS3's tag size of the tagAlign: mean length of the first 10 of its first 10,000 reads."""
    starts, ends = starts[:10_000], ends[:10_000]
    mid = (starts + ends) // 2
    lengths = np.concatenate([mid - starts, ends - mid - 1])[:10_000]
    lengths = lengths[lengths > 0][:10]
    return int(lengths.sum() / len(lengths)) if len(lengths) else -1


def _callpeak_reads(options, codes, labels, starts, ends) -> None:
    """MACS3 ``callpeak`` on fragment end reads, writing only ``<outdir>/peaks.narrowPeak``."""
    from MACS3.Signal.FixWidthTrack import FWTrack
    from MACS3.Signal.PeakDetect import PeakDetect

    # as the BED parser: chromosomes in input order, no chromosome lengths
    track = FWTrack(buffer_size=options.buffer_size, execution_policy=options.execution_policy)
    order = np.argsort(codes, kind="stable")
    bounds = np.cumsum(np.bincount(codes, minlength=len(labels)))[:-1]
    for chrom, rows in zip(labels, np.split(order, bounds), strict=True):
        plus = starts[rows].astype(np.int32)
        minus = ends[rows].astype(np.int32)
        track.add_loc_arrays(chrom.encode(), plus, minus)
    del order
    track.finalize()
    options.PE_MODE = False
    options.tsize = _tag_size(starts, ends)
    options.d = options.extsize
    options.scanwindow = 2 * options.d
    detect = PeakDetect(treat=track, control=None, opt=options)
    detect.call_peaks()
    detect.peaks.filter_fc(fc_low=options.fecutoff)
    with open(Path(options.outdir) / "peaks.narrowPeak", "w") as f:
        detect.peaks.write_to_narrowPeak(
            f, name=options.name.encode(), score_column="pscore", trackline=options.trackline
        )


def _run_macs3(batch: list[list[str]], reads: list[tuple] | None = None) -> None:
    """Run ``macs3`` with each argument list, in a child Python process if other threads run.

    With ``reads``, job ``i`` calls peaks on the arrays ``reads[i]`` instead of its files.
    """
    if threading.active_count() > 1:
        # MACS3 runs peak calling in forked workers only from a process with one Python thread.
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
            Path(tmp, "batch.json").write_text(json.dumps(batch))
            for i, (codes, labels, starts, ends) in enumerate(reads or []):
                np.savez(
                    Path(tmp, f"{i}.npz"), codes=codes, labels=labels, starts=starts, ends=ends
                )
            subprocess.run([sys.executable, "-m", "abcmodel.peaks", tmp], check=True)
        return
    cli = runpy.run_path(_macs3_script(), run_name="macs3_cli")
    from MACS3.Commands.callpeak_cmd import run
    from MACS3.Utilities.OptValidator import opt_validate_callpeak

    for i, args in enumerate(batch):
        log.info("running macs3 %s", " ".join(args))
        options = cli["prepare_argparser"]().parse_args(args)
        if reads is None:
            run(options)
        else:
            _callpeak_reads(opt_validate_callpeak(options), *reads[i])


def _macs3_script() -> str:
    """The ``macs3`` script of this Python environment, else the one on ``PATH``."""
    script = Path(sys.executable).with_name("macs3")
    if script.is_file():
        return str(script)
    found = shutil.which("macs3")
    if found is None:
        raise RuntimeError("macs3 is not installed")
    return found


if __name__ == "__main__":
    tmp = Path(sys.argv[1])
    batch = json.loads((tmp / "batch.json").read_text())
    files = [tmp / f"{i}.npz" for i in range(len(batch))]
    keys = ["codes", "labels", "starts", "ends"]
    reads = [[np.load(f)[k] for k in keys] for f in files if f.exists()]
    _run_macs3(batch, reads or None)
