"""Enhancer-promoter contact: powerlaw and Hi-C."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_GAMMA = 1.024238616787792
DEFAULT_SCALE = 5.9594510043736655
REFERENCE_GAMMA = 0.87

log = logging.getLogger(__name__)
_STRAW_RECORD = np.dtype([("x", np.int64), ("y", np.int64), ("v", np.float64)])


def powerlaw(distance, gamma: float, scale: float, min_distance: float = 5000):
    """Contact frequency ``exp(scale - gamma * log(max(d, min_distance) + 1))``."""
    if gamma <= 0 or scale <= 0:
        raise ValueError("gamma and scale must be positive")
    d = np.clip(distance, min_distance, np.inf)
    return np.exp(scale + -1 * gamma * np.log(d + 1))


def reference_scale(gamma: float) -> float:
    """Powerlaw scale matching ``gamma``, from a regression across Hi-C datasets."""
    return -4.80 + 11.63 * gamma


@dataclass
class HiC:
    """SCALE-normalized observed contacts from a ``.hic`` file (local path or URL) or its cache.

    Contacts are read chromosome by chromosome. Each diagonal bin is replaced by the larger of
    its two neighbours, and all values are divided by the mean row sum of the matrix.

    ``backend`` is ``"hictkpy"`` (local files), ``"hicstraw"`` (local files and URLs),
    ``"table"`` (a cache directory) or ``"auto"``: ``"table"`` for a directory, hictkpy for local
    files when installed, hicstraw otherwise. hictkpy and hicstraw give the same normalized counts;
    the mean row sum can differ in the last bits because records are summed in a different order.

    A cache directory (written by ``validation/hic/cache_hic.py``) holds the output of
    :meth:`matrix` within a maximum distance, one ``<chrom>.parquet`` per chromosome (``bin1``,
    ``bin2``, ``contact``), and a ``manifest.json`` with the source, ``resolution``,
    ``normalization``, ``tss_hic_contribution``, ``max_distance`` and chromosome lengths. Its
    values are used as they are; the parameters must match the manifest. Queries for bins farther
    apart than ``max_distance`` raise ``ValueError``.

    With ``cache``, each chromosome is read once and kept in memory, for repeated queries such as
    one prediction per group of cells. A chromosome missing from the file has no contacts.
    """

    path: str
    resolution: int = 5000
    normalization: str = "SCALE"
    rows_per_query: int = 8000
    tss_hic_contribution: float = 100.0
    backend: str = "auto"
    cache: bool = False

    def __post_init__(self):
        self.path = str(self.path)
        if self.backend not in ("auto", "hictkpy", "hicstraw", "table"):
            raise ValueError("backend must be 'auto', 'hictkpy', 'hicstraw' or 'table'")
        if self.backend == "auto":
            if _local(self.path) and Path(self.path).is_dir():
                self.backend = "table"
            else:
                self.backend = "hictkpy" if _local(self.path) and _has("hictkpy") else "hicstraw"
        if self.backend == "table":
            self._manifest = json.loads((Path(self.path) / "manifest.json").read_text())
            for key in ("resolution", "normalization", "tss_hic_contribution"):
                cached, given = self._manifest[key], getattr(self, key)
                if cached != given:
                    raise ValueError(f"{self.path} has {key} {cached!r}, not {given!r}")
        self._cached = {}

    def contacts(self, chrom: str, bin1: np.ndarray, bin2: np.ndarray) -> np.ndarray:
        """Normalized contact between bins ``bin1 <= bin2``; NaN where the matrix has no entry.

        For a cache directory, raises ``ValueError`` if bins are farther apart than its
        ``max_distance``.
        """
        bin1, bin2 = np.asarray(bin1, np.int64), np.asarray(bin2, np.int64)
        self._check_distance(np.max(bin2 - bin1, initial=0) * self.resolution)
        query = _bin_key(bin1, bin2)
        out = np.full(len(query), np.nan)
        for keys, values in self._normalized(chrom):
            pos = np.minimum(np.searchsorted(keys, query), len(keys) - 1)
            found = keys[pos] == query
            out[found] = values[pos[found]]
        return out

    def matrix(self, chrom: str, max_distance: float = np.inf) -> pd.DataFrame:
        """Normalized upper-triangle contacts (``bin1``, ``bin2``, ``contact``) within ``max_distance``.

        For a cache directory, raises ``ValueError`` if ``max_distance`` exceeds its own.
        """
        self._check_distance(max_distance)
        parts = []
        for keys, values in self._normalized(chrom):
            b1, b2 = keys >> 32, keys & 0xFFFFFFFF
            near = (b2 - b1) * self.resolution <= max_distance
            parts.append(
                pd.DataFrame({"bin1": b1[near], "bin2": b2[near], "contact": values[near]})
            )
        if not parts:
            return pd.DataFrame(columns=["bin1", "bin2", "contact"])
        table = pd.concat(parts, ignore_index=True).drop_duplicates(["bin1", "bin2"])
        return table.reset_index(drop=True)

    def chromosomes(self) -> dict[str, int]:
        """Chromosome names and lengths in the file (the source file of a cache directory)."""
        if self.backend == "table":
            return dict(self._manifest["chromosomes"])
        if self.backend == "hictkpy":
            import hictkpy

            return dict(hictkpy.File(self.path, self.resolution).chromosomes())
        import hicstraw

        return {c.name: c.length for c in hicstraw.HiCFile(self.path).getChromosomes()}

    def _check_distance(self, distance: float) -> None:
        """Raise if a cache directory holds no contacts at ``distance``."""
        limit = self._manifest["max_distance"] if self.backend == "table" else np.inf
        if distance > limit:
            raise ValueError(f"{self.path} holds contacts within {limit} bp")

    def _normalized(self, chrom: str) -> list[tuple[np.ndarray, np.ndarray]]:
        """Non-empty blocks of sorted bin keys and normalized values, from the cache if kept."""
        if chrom in self._cached:
            return self._cached[chrom]
        if self.backend == "table":
            blocks = self._table(chrom)
        else:
            rows = _RowSums()
            blocks = [(keys, values) for keys, values in self._chunks(chrom, rows) if len(keys)]
            mean = rows.mean()
            blocks = [(keys, values / mean) for keys, values in blocks]
        if self.cache:
            self._cached[chrom] = blocks
        return blocks

    def _table(self, chrom: str) -> list[tuple[np.ndarray, np.ndarray]]:
        """A chromosome of a cache directory as one block, values as stored."""
        name = _match_chrom(chrom, self._manifest["chromosomes"])
        if name is None:
            return []
        table = pd.read_parquet(Path(self.path) / f"{name}.parquet")
        keys = _bin_key(table["bin1"].to_numpy(np.int64), table["bin2"].to_numpy(np.int64))
        order = np.argsort(keys, kind="stable")
        values = table["contact"].to_numpy(np.float64)[order]
        return [(keys[order], values)] if len(keys) else []

    def _chunks(self, chrom: str, rows: _RowSums):
        """Yield sorted bin keys and diagonal-filled values per block of rows, updating ``rows``."""
        if self.backend == "hictkpy":
            yield from self._hictk_chunks(chrom, rows)
        else:
            yield from self._straw_chunks(chrom, rows)

    def _hictk_chunks(self, chrom: str, rows: _RowSums):
        import hictkpy

        res = self.resolution
        hic = hictkpy.File(self.path, res)
        sizes = hic.chromosomes()
        name = _match_chrom(chrom, sizes)
        if name is None:
            return
        offset = hic.bins().get_id(name, 0)
        weights = np.asarray(hic.weights(self.normalization), dtype=np.float64)
        pixels = hic.fetch(name, normalization="NONE", count_type="float").to_df()
        b1 = pixels["bin1_id"].to_numpy()
        b2 = pixels["bin2_id"].to_numpy()
        # same arithmetic as hic-straw: float32(count / (w1 * w2))
        v = np.float32(pixels["count"].to_numpy() / (weights[b1] * weights[b2])).astype(np.float64)
        keep = np.isfinite(v)
        b1, b2, v = b1[keep] - offset, b2[keep] - offset, v[keep]
        rows.resize(sizes[name] // res + 2)
        rows.add(b1, b2, v)
        keys = _bin_key(b1, b2)
        order = np.argsort(keys, kind="stable")
        keys, values = keys[order], v[order]
        yield keys, _fill_diagonal(keys, values, res, self.tss_hic_contribution)

    def _straw_chunks(self, chrom: str, rows: _RowSums):
        import hicstraw

        hic = hicstraw.HiCFile(self.path)
        sizes = {c.name: c.length for c in hic.getChromosomes()}
        name = _match_chrom(chrom, sizes)
        if name is None:
            return
        size, res = sizes[name], self.resolution
        matrix = hic.getMatrixZoomData(name, name, "observed", self.normalization, "BP", res)
        rows.resize(size // res + 2)
        step = self.rows_per_query * res
        for start in range(0, size, step):
            end = start + step - res
            records = matrix.getRecords(start, end, 0, size)
            if not records:
                continue
            rec = ((r.binX, r.binY, r.counts) for r in records)
            arr = np.fromiter(rec, _STRAW_RECORD, len(records))
            x, y, v = arr["x"], arr["y"], arr["v"]
            rows.add(x // res, y // res, np.where((x < start) | (y > end), v / 2, v))
            keys = _bin_key(x // res, y // res)
            order = np.argsort(keys, kind="stable")
            keys, values = keys[order], v[order]
            yield keys, _fill_diagonal(keys, values, res, self.tss_hic_contribution)


@dataclass
class PowerlawFit:
    """Powerlaw ``contact = exp(scale) * distance ** -gamma`` fitted to Hi-C."""

    gamma: float
    scale: float
    mean_contact: pd.Series


def fit_powerlaw(
    hic: HiC,
    chromosomes,
    *,
    min_distance: int = 5000,
    max_distance: int = 1_000_000,
) -> PowerlawFit:
    """Fit log mean contact against log distance over the given chromosomes.

    The mean contact at a distance is the summed contact divided by the number of bin pairs at
    one-bin distance, and the fit is a least-squares line in log-log space.
    """
    from scipy import stats

    tables = []
    for chrom in chromosomes:
        table = hic.matrix(chrom, max_distance)
        table["distance"] = (table["bin2"] - table["bin1"]) * hic.resolution
        tables.append(table[table["distance"] >= min_distance])
    data = pd.concat(tables, ignore_index=True)
    total = data.groupby("distance")["contact"].sum()
    mean = total / (data["distance"] == hic.resolution).sum()
    fit = stats.linregress(np.log(mean.index + 1e-6), np.log(mean.to_numpy() + 1e-6))
    return PowerlawFit(gamma=-fit.slope, scale=fit.intercept, mean_contact=mean)


class _RowSums:
    """Row sums of a symmetric matrix from upper-triangle records, in record order."""

    def __init__(self, n: int = 0):
        self.resize(n)

    def resize(self, n: int) -> None:
        self.sums = np.zeros(n)
        self.first = np.full(n, np.iinfo(np.int64).max)
        self.seen = 0

    def add(self, x: np.ndarray, y: np.ndarray, v: np.ndarray) -> None:
        off = x != y
        slots = np.arange(len(x)) + np.cumsum(off) - off
        keys = np.empty(len(x) + off.sum(), np.int64)
        values = np.empty(len(keys))
        keys[slots], values[slots] = x, v
        keys[slots[off] + 1], values[slots[off] + 1] = y[off], v[off]
        np.add.at(self.sums, keys, values)
        order = self.seen + np.arange(len(keys))
        np.minimum.at(self.first, keys, order)
        self.seen += len(keys)

    def mean(self) -> float:
        rows = np.flatnonzero(self.first < np.iinfo(np.int64).max)
        rows = rows[np.argsort(self.first[rows], kind="stable")]
        return float(np.mean(self.sums[rows])) if len(rows) else np.nan


def scale_to_reference(hic, powerlaw_contact, powerlaw_reference):
    """Rescale Hi-C contacts from the sample powerlaw to the reference powerlaw."""
    return hic * (powerlaw_reference / powerlaw_contact)


def _local(path: str) -> bool:
    return "://" not in path


def _has(module: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(module) is not None


def _bin_key(bin1: np.ndarray, bin2: np.ndarray) -> np.ndarray:
    return bin1 * (1 << 32) + bin2


def _match_chrom(chrom: str, sizes: dict[str, int]) -> str | None:
    for name in (chrom, chrom.removeprefix("chr"), f"chr{chrom}"):
        if name in sizes:
            return name
    log.warning("%s not found in Hi-C file", chrom)
    return None


def _fill_diagonal(keys: np.ndarray, values: np.ndarray, resolution: int, contribution: float):
    """Replace diagonal bins by the largest neighbouring bin within 5 kb (at least one bin)."""
    out = values.copy()
    b1, b2 = keys >> 32, keys & 0xFFFFFFFF
    diag = np.flatnonzero(b1 == b2)
    if not len(diag):
        return out
    reach = math.ceil(5000 / resolution) if resolution < 5000 else 1
    best = np.zeros(len(diag))
    for i in range(1, reach + 1):
        for nb1, nb2 in ((b1[diag] - i, b1[diag]), (b1[diag], b1[diag] + i)):
            query = _bin_key(nb1, nb2)
            pos = np.minimum(np.searchsorted(keys, query), len(keys) - 1)
            hit = keys[pos] == query
            best[hit] = np.maximum(best[hit], np.nan_to_num(values[pos[hit]], nan=0.0))
    out[diag] = best * contribution / 100
    return out
