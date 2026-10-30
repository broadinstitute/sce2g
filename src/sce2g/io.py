"""Table writer and the sample table reader."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numba
import numpy as np
import pandas as pd

from sce2g.abc import _cpus

PathLike = str | os.PathLike


def write_table(
    df: pd.DataFrame,
    path: PathLike,
    *,
    significant: int | None = None,
    threads: int | None = None,
) -> None:
    """Write a table as Parquet (``.parquet``) or tab-separated text (``.gz``: gzip).

    ``significant`` rounds floats to that many significant digits. In text, floats are written in
    their shortest exact form and missing values as empty fields; text is formatted and compressed
    on ``threads`` threads (default: available CPUs).
    """
    import pyarrow as pa

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if significant is not None:
        df = df.copy(deep=False)
        for col in df.columns:
            if df[col].dtype.kind == "f":
                df[col] = round_significant(df[col].to_numpy(), significant)
    table = pa.Table.from_pandas(df, preserve_index=False)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        pq.write_table(table, path, compression="zstd")
        return
    threads = threads or _cpus.available()
    with _writer(path, threads) as out:
        out.write(("\t".join(table.column_names) + "\n").encode())
        for piece in _csv_chunks(table, threads):
            out.write(piece)


def read_table(path: PathLike, columns: list[str] | None = None) -> pd.DataFrame:
    """A table written by :func:`write_table` (or a legacy tab-separated file); all or ``columns``."""
    if Path(path).suffix == ".parquet":
        return pd.read_parquet(path, columns=columns)
    return pd.read_csv(path, sep="\t", float_precision="round_trip", usecols=columns)


def round_significant(values: np.ndarray, digits: int) -> np.ndarray:
    """``values`` rounded to ``digits`` significant digits; zeros and non-finite values kept."""
    return _round_significant(np.asarray(values, dtype=np.float64), digits)


@numba.njit(parallel=True, cache=True)
def _round_significant(values, digits):
    out = np.empty_like(values)
    for i in numba.prange(len(values)):
        x = values[i]
        if x == 0 or not np.isfinite(x):
            out[i] = x
        else:
            scale = 10.0 ** (digits - 1 - np.floor(np.log10(abs(x))))
            out[i] = np.round(x * scale) / scale
    return out


def _writer(path: Path, threads: int):
    if path.suffix == ".gz":
        from isal import igzip_threaded

        return igzip_threaded.open(path, "wb", compresslevel=2, threads=threads)
    return open(path, "wb")


def _csv_chunks(table, threads: int, rows: int = 200_000):
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow as pa
    import pyarrow.csv as pacsv

    options = pacsv.WriteOptions(include_header=False, delimiter="\t", quoting_style="none")

    def text(start: int) -> bytes:
        sink = pa.BufferOutputStream()
        pacsv.write_csv(table.slice(start, rows), sink, options)
        return sink.getvalue().to_pybytes()

    with ThreadPoolExecutor(threads) as pool:
        yield from pool.map(text, range(0, table.num_rows, rows))


@dataclass
class ClusterSpec:
    """One row of the cluster table."""

    name: str
    fragments: Path
    rna: Path | None = None
    hic: Path | str | None = None
    hic_resolution: int | None = None
    tss: Path | None = None
    genes: Path | None = None
    models: list[str] = field(default_factory=list)


def read_samples(path: PathLike) -> list[ClusterSpec]:
    """Read a sample table; relative paths are taken from its folder.

    Columns: ``sample`` and ``fragments``, and optionally ``rna``, ``hic`` (a ``.hic`` file or URL,
    or a cache directory, see :class:`sce2g.abc.contact.HiC`), ``hic_resolution``, ``tss``,
    ``genes`` and ``models`` (comma-separated model names or directories).
    """
    root = Path(path).parent
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    unknown = set(table.columns) - {"sample", "fragments", *SAMPLE_COLUMNS}
    if unknown:
        raise ValueError(f"{path}: unknown columns {sorted(unknown)}")
    if table["sample"].duplicated().any():
        raise ValueError(f"{path}: sample names must be unique")

    def file(value: str | None) -> Path | None:
        return root / value if value else None

    return [
        ClusterSpec(
            name=row["sample"],
            fragments=file(row["fragments"]),
            rna=file(row.get("rna")),
            hic=row["hic"] if "://" in row.get("hic", "") else file(row.get("hic")),
            hic_resolution=int(row["hic_resolution"]) if row.get("hic_resolution") else None,
            tss=file(row.get("tss")),
            genes=file(row.get("genes")),
            models=model_list(row.get("models", ""), root),
        )
        for row in table.to_dict("records")
    ]


SAMPLE_COLUMNS = ("rna", "hic", "hic_resolution", "tss", "genes", "models")


def model_list(value, root: Path) -> list[str]:
    """Model names or directories (relative to ``root``), from a list or comma-separated text."""
    items = value.split(",") if isinstance(value, str) else list(value)
    return [str(root / m) if (root / m).is_dir() else m for m in items if m]
