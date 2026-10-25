"""Table writer and readers for the legacy config and cluster table."""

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
    hic: Path | None = None
    hic_resolution: int | None = None
    tss: Path | None = None
    genes: Path | None = None
    models: list[str] = field(default_factory=list)


def read_clusters(path: PathLike, root: PathLike | None = None) -> list[ClusterSpec]:
    """Read a legacy cluster table; relative paths are taken from ``root`` (default: its folder).

    Model directories whose last path component names a model of the reference directory load
    that model. Only ``.hic`` contact files (``HiC_type`` empty or ``hic``) are supported.
    """
    from sce2g import model

    known = set(model.available())
    root = Path(root) if root is not None else Path(path).parent
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if table["cluster"].duplicated().any():
        raise ValueError(f"{path}: cluster names must be unique")

    def file(value: str | None) -> Path | None:
        return root / value if value else None

    out = []
    for row in table.to_dict("records"):
        if row.get("HiC_file") and row.get("HiC_type", "hic") not in ("", "hic"):
            raise ValueError(
                f"{path}: cluster {row['cluster']}: HiC_type {row['HiC_type']!r} is not supported; "
                "only 'hic' files are"
            )
        models = [m for m in row.get("model_dir", "").split(",") if m]
        out.append(
            ClusterSpec(
                name=row["cluster"],
                fragments=file(row["atac_frag_file"]),
                rna=file(row.get("rna_matrix_file")),
                hic=file(row.get("HiC_file")),
                hic_resolution=int(row["HiC_resolution"]) if row.get("HiC_resolution") else None,
                tss=file(row.get("alt_TSS")),
                genes=file(row.get("alt_genes")),
                models=[Path(m).name if Path(m).name in known else str(root / m) for m in models],
            )
        )
    return out
