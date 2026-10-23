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

    Read 1 is ``[start, mid)`` on the + strand and read 2 ``[mid + 1, end)`` on the - strand.
    Other arguments are passed to :func:`call`.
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
    all groups in one process.
    """
    with tempfile.TemporaryDirectory(dir=workdir or os.environ.get("TMPDIR")) as tmp:
        jobs = {}
        for i, (name, (chroms, starts, ends)) in enumerate(groups.items()):
            path = Path(tmp) / f"{i}.tagAlign.bed"
            _write_reads(path, chroms, starts, ends)
            jobs[name] = ([path], Path(tmp) / str(i))
            jobs[name][1].mkdir()
        if executable != "macs3":
            return {
                name: call(files, outdir, name=str(name), pvalue=pvalue, genome_size=genome_size,
                           executable=executable)
                for name, (files, outdir) in jobs.items()
            }  # fmt: skip
        extra = ["--threads", str(threads)] if threads else []
        batch = [
            callpeak_args(files, outdir, name=str(name), pvalue=pvalue, genome_size=genome_size)
            + extra
            for name, (files, outdir) in jobs.items()
        ]
        _run_macs3(batch)
        return {
            name: io.read_narrowpeak(outdir / f"{name}_peaks.narrowPeak")
            for name, (_, outdir) in jobs.items()
        }


def _write_reads(path: Path, chroms: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> None:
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
    reads.to_csv(path, sep="\t", header=False, index=False)


def _run_macs3(batch: list[list[str]]) -> None:
    """Run ``macs3`` with each argument list, in a child Python process if other threads run."""
    if threading.active_count() > 1:
        # MACS3 runs peak calling in forked workers only from a process with one Python thread.
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(batch, f)
        try:
            subprocess.run([sys.executable, "-m", "abcmodel.peaks", f.name], check=True)
        finally:
            os.unlink(f.name)
        return
    cli = runpy.run_path(_macs3_script(), run_name="macs3_cli")
    from MACS3.Commands.callpeak_cmd import run

    for args in batch:
        log.info("running macs3 %s", " ".join(args))
        run(cli["prepare_argparser"]().parse_args(args))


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
    with open(sys.argv[1]) as f:
        _run_macs3(json.load(f))
