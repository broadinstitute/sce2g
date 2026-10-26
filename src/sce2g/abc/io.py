"""Readers and writers for genomic tables."""

from __future__ import annotations

import gzip
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from sce2g.abc import _cpus

PathLike = str | os.PathLike

BED3 = ["chr", "start", "end"]
NARROWPEAK = [*BED3, "name", "score", "strand", "signal", "pvalue", "qvalue", "summit"]
GENE_BED = [*BED3, "gene_name", "score", "strand", "gene_id", "gene_type"]


def _open_text(path: PathLike):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return path.open()


def _header_lines(path: PathLike) -> int:
    with _open_text(path) as f:
        first = f.readline()
    return int(first.startswith(("track", "browser")))


def read_bed(path: PathLike, names: Sequence[str] | None = None) -> pd.DataFrame:
    """Read a BED-like file.

    Parameters
    ----------
    path
        Plain or gzipped file. ``#`` comments and a leading ``track`` line are skipped.
    names
        Column names. By default ``chr``, ``start``, ``end``, ``name``, ``score``, ``strand``
        and ``col<i>`` for further columns.
    """
    try:
        df = pd.read_csv(
            path,
            sep="\t",
            header=None,
            comment="#",
            skiprows=_header_lines(path),
            dtype={0: str},
        )
    except pd.errors.EmptyDataError:
        df = pd.DataFrame(columns=range(len(names or BED3)))
    if names is None:
        default = [*BED3, "name", "score", "strand"]
        names = default[: df.shape[1]] + [f"col{i}" for i in range(len(default), df.shape[1])]
    df = df.iloc[:, : len(names)].copy()
    df.columns = list(names)
    df["start"] = df["start"].astype(np.int64)
    df["end"] = df["end"].astype(np.int64)
    return df


def read_narrowpeak(path: PathLike) -> pd.DataFrame:
    """Read a MACS narrowPeak file."""
    return read_bed(path, NARROWPEAK)


def read_peaks(path: PathLike) -> pd.DataFrame:
    """Read peaks from a narrowPeak file, or from a BED file with the peak center as summit."""
    peaks = read_bed(path)
    if peaks.shape[1] >= len(NARROWPEAK):
        return peaks.iloc[:, : len(NARROWPEAK)].set_axis(NARROWPEAK, axis=1)
    peaks = peaks[BED3].copy()
    peaks["summit"] = (peaks["end"] - peaks["start"]) // 2
    return peaks


def read_chrom_sizes(path: PathLike) -> dict[str, int]:
    """Read a two-column chromosome sizes file, keeping its order."""
    df = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1], dtype={0: str, 1: np.int64})
    return dict(zip(df[0], df[1], strict=True))


def read_genes(path: PathLike) -> pd.DataFrame:
    """Read a gene BED file whose columns 7 and 8 are the Ensembl ID and gene type."""
    genes = read_bed(path, GENE_BED)
    ids = genes["gene_id"]
    if ids.isna().all() or not ids.astype(str).str.contains("EN").all():
        raise ValueError(f"{path}: column 7 must hold Ensembl gene IDs")
    return genes


def read_expression(path: PathLike) -> pd.Series:
    """Read a headerless two-column table of gene id and expression.

    Duplicate gene ids keep their maximum value.
    """
    df = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1], names=["gene", "value"])
    values = pd.to_numeric(df["value"], errors="coerce")
    bad = values.isna() & df["value"].notna()
    if bad.any():
        raise ValueError(f"{path}: non-numeric expression value {df['value'][bad].iloc[0]!r}")
    return values.groupby(df["gene"].astype(str)).max()


def read_gene_list(path: PathLike) -> list[str]:
    """Read one gene name per line."""
    with _open_text(path) as f:
        return [line.strip() for line in f if line.strip()]


def write_table(
    df: pd.DataFrame, path: PathLike, *, na_rep: str = "", threads: int | None = None
) -> None:
    """Write a tab-separated table with a header and floats at 6 decimals.

    The text is the same as pandas ``to_csv`` with ``float_format="%.6f"``. It is formatted and,
    for ``.gz`` paths, gzip-compressed on ``threads`` threads (default: available CPUs).
    """
    write_tables(df, {path: None}, na_rep=na_rep, threads=threads)


def write_tables(
    df: pd.DataFrame,
    outputs: Mapping[PathLike, np.ndarray | None],
    *,
    na_rep: str = "",
    threads: int | None = None,
) -> None:
    """Write rows of ``df`` to several files, as :func:`write_table`.

    ``outputs`` maps each path to a boolean mask of its rows, or None for all rows.
    """
    from sce2g.abc import _tsv

    threads = threads or _cpus.available()
    table = None if _tsv.special(na_rep) else _tsv.columns(df)
    for path, rows in outputs.items():
        with _binary_writer(path, threads) as out:
            if table is None:
                part = df if rows is None else df[rows]
                out.write(_pandas_text(part, na_rep))
            else:
                index = None if rows is None else np.flatnonzero(rows)
                for piece in _tsv.chunks(table, na_rep, threads, index):
                    out.write(piece)


def format_table(df: pd.DataFrame, *, na_rep: str = "") -> str:
    """Tab-separated text of a table, as written by :func:`write_table`."""
    from sce2g.abc import _tsv

    table = None if _tsv.special(na_rep) else _tsv.columns(df)
    if table is None:
        return _pandas_text(df, na_rep).decode()
    return b"".join(_tsv.chunks(table, na_rep, _cpus.available())).decode()


def _pandas_text(df: pd.DataFrame, na_rep: str) -> bytes:
    return df.to_csv(sep="\t", index=False, float_format="%.6f", na_rep=na_rep).encode()


def _binary_writer(path: PathLike, threads: int):
    if str(path).endswith(".gz"):
        from isal import igzip_threaded

        return igzip_threaded.open(path, "wb", compresslevel=2, threads=threads)
    return open(path, "wb")


def write_bed(df: pd.DataFrame, path: PathLike) -> None:
    """Write a headerless tab-separated file."""
    df.to_csv(path, sep="\t", index=False, header=False)
