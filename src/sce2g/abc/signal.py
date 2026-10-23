"""Read counts and signal over genomic regions."""

from __future__ import annotations

import functools
import gzip
import os
import sys
import threading
from array import array
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from abcmodel import _cpus, _intervals

PathLike = str | os.PathLike


@dataclass
class Reads:
    """Read intervals per chromosome, sorted for overlap counting.

    ``starts`` and ``ends`` are sorted independently; ``name`` is used in column names and
    ``total`` is the library size for RPM normalization.
    """

    name: str
    starts: dict[str, np.ndarray]
    ends: dict[str, np.ndarray]
    total: float

    @classmethod
    def from_intervals(
        cls, name: str, chroms: np.ndarray, starts: np.ndarray, ends: np.ndarray, total: float
    ) -> Reads:
        """Build from unsorted read intervals; zero-length reads count as 1 bp each side."""
        starts, ends = _intervals._padded(starts, ends)
        codes, labels = pd.factorize(chroms)
        order = np.argsort(codes, kind="stable")
        bounds = np.searchsorted(codes[order], np.arange(len(labels) + 1))
        by_start, by_end = {}, {}
        for i, chrom in enumerate(labels):
            rows = order[bounds[i] : bounds[i + 1]]
            by_start[str(chrom)] = np.sort(starts[rows])
            by_end[str(chrom)] = np.sort(ends[rows])
        return cls(name, by_start, by_end, float(total))

    def count(self, regions: pd.DataFrame) -> np.ndarray:
        """Number of reads overlapping each region."""
        out = np.zeros(len(regions), dtype=np.int64)
        for chrom, idx in _intervals.by_chrom(regions):
            if chrom in self.starts:
                out[idx] = _intervals.count_overlaps(
                    self.starts[chrom],
                    self.ends[chrom],
                    regions["start"].to_numpy()[idx],
                    regions["end"].to_numpy()[idx],
                )
        return out


@dataclass
class BigWig:
    """Signal track; region counts are exact sums of the signal."""

    name: str
    path: str
    total: float

    @classmethod
    def open(cls, path: PathLike) -> BigWig:
        """Open a bigWig file and compute its total signal."""
        with _bigwig(path) as bw:
            total = 0.0
            for chrom, size in bw.chroms().items():
                total += bw.stats(chrom, 0, size, type="sum", exact=True)[0] or 0.0
        return cls(Path(path).name, str(path), total)

    def count(self, regions: pd.DataFrame) -> np.ndarray:
        """Sum of the signal over each region."""
        out = np.zeros(len(regions), dtype=np.float64)
        with _bigwig(self.path) as bw:
            chroms = bw.chroms()
            for chrom, idx in _intervals.by_chrom(regions):
                if chrom not in chroms:
                    continue
                starts = regions["start"].to_numpy()[idx]
                ends = regions["end"].to_numpy()[idx]
                out[idx] = [
                    bw.stats(chrom, int(s), int(e), type="sum", exact=True)[0] or 0.0
                    for s, e in zip(starts, ends, strict=True)
                ]
        return out


@dataclass
class PairedInsertions:
    """Fragments counted once per region when either Tn5 insertion falls inside it."""

    name: str
    left: dict[str, np.ndarray]
    right: dict[str, np.ndarray]
    total: float

    def count(self, regions: pd.DataFrame) -> np.ndarray:
        """Fragments with at least one insertion in each region."""
        out = np.zeros(len(regions), dtype=np.int64)
        for chrom, idx in _intervals.by_chrom(regions):
            if chrom not in self.left:
                continue
            a = regions["start"].to_numpy()[idx]
            b = regions["end"].to_numpy()[idx]
            left, right = self.left[chrom], self.right[chrom]
            in_left = _in_range(np.sort(left), a, b)
            in_right = _in_range(np.sort(right), a, b)
            out[idx] = in_left + in_right - _count_inside(left, right, a, b)
        return out


Source = Reads | BigWig | PairedInsertions


def read_bam(path: PathLike, *, threads: int | None = None) -> Reads:
    """Load read intervals from an indexed BAM file.

    Every alignment record placed on a reference is counted. Its interval is
    ``[pos, pos + aligned length)``, at least 1 bp long (htslib's ``bam_endpos``). The library
    size is the number of mapped records in the index. ``threads`` defaults to the available
    CPUs.
    """
    import pysam

    from abcmodel import _bam

    threads = threads or _cpus.available()
    with pysam.AlignmentFile(str(path)) as bam:
        total = bam.mapped
    try:
        names, tids, starts, ends = _bam.read_intervals(path, threads)
    except _bam.Unsupported:
        return _read_bam_pysam(path, total, threads)
    if np.any(tids[1:] < tids[:-1]):
        order = np.argsort(tids, kind="stable")
        tids, starts, ends = tids[order], starts[order], ends[order]
    bounds = np.searchsorted(tids, np.arange(len(names) + 1))
    present = [i for i in range(len(names)) if bounds[i + 1] > bounds[i]]

    def sort(i):
        rows = slice(bounds[i], bounds[i + 1])
        return np.sort(starts[rows]), np.sort(ends[rows])

    with ThreadPoolExecutor(threads) as pool:
        parts = list(pool.map(sort, present))
    by_start = {names[i]: s for i, (s, _) in zip(present, parts, strict=True)}
    by_end = {names[i]: e for i, (_, e) in zip(present, parts, strict=True)}
    return Reads(Path(path).name, by_start, by_end, float(total))


def _read_bam_pysam(path: PathLike, total: int, threads: int) -> Reads:
    """:func:`read_bam` with pysam, one process per chromosome (at most 8).

    Chromosomes are read in this process when other Python threads are running.
    """
    import pysam

    with pysam.AlignmentFile(str(path)) as bam:
        stats = sorted(bam.get_index_statistics(), key=lambda s: -(s.mapped + s.unmapped))
        chroms = [s.contig for s in stats if s.mapped + s.unmapped > 0]
        order = {name: i for i, name in enumerate(bam.references)}
    workers = min(threads, 8, len(chroms)) if threading.active_count() == 1 else 1
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=_process_context()) as pool:
            parts = list(pool.map(_bam_chrom, [str(path)] * len(chroms), chroms))
    else:
        parts = [_bam_chrom(str(path), c) for c in chroms]
    by_start, by_end = {}, {}
    for chrom, (s, e) in sorted(zip(chroms, parts, strict=True), key=lambda x: order[x[0]]):
        if len(s):
            by_start[chrom], by_end[chrom] = np.sort(s), np.sort(e)
    return Reads(Path(path).name, by_start, by_end, float(total))


def _bam_chrom(path: str, chrom: str) -> tuple[np.ndarray, np.ndarray]:
    import pysam

    s, e = array("q"), array("q")
    with pysam.AlignmentFile(path) as bam:
        for read in bam.fetch(chrom):
            begin = read.reference_start
            stop = read.reference_end
            s.append(begin)
            e.append(stop if stop is not None and stop > begin else begin + 1)
    return np.frombuffer(s, dtype=np.int64), np.frombuffer(e, dtype=np.int64)


def _process_context():
    """Fork on Linux, so scripts without a ``__main__`` guard work; spawn elsewhere."""
    return get_context("fork" if sys.platform.startswith("linux") else "spawn")


def read_tagalign(path: PathLike) -> Reads:
    """Load reads from a (gzipped) tagAlign or BED file; the library size is the number of reads."""
    import pyarrow.csv as pacsv

    table = pacsv.read_csv(
        path,
        read_options=pacsv.ReadOptions(autogenerate_column_names=True),
        parse_options=pacsv.ParseOptions(delimiter="\t"),
        convert_options=pacsv.ConvertOptions(
            include_columns=["f0", "f1", "f2"],
            column_types={"f0": "string", "f1": "int64", "f2": "int64"},
        ),
    )
    chroms = table.column("f0").to_numpy(zero_copy_only=False).astype(object)
    starts = table.column("f1").to_numpy()
    ends = table.column("f2").to_numpy()
    return Reads.from_intervals(Path(path).name, chroms, starts, ends, len(chroms))


def load(path: PathLike) -> Source:
    """Load a signal file, choosing the reader from its name.

    BAM, tagAlign/BED, bigWig and fragment files (read with the ``"abc"`` flavor) are supported.
    """
    name = Path(path).name
    if name.endswith(".bam"):
        return read_bam(path)
    if name.endswith((".bw", ".bigWig", ".bigwig")):
        return BigWig.open(path)
    if is_fragments(path):
        return read_fragments(path)["all"]
    if "tagAlign" in name or name.endswith((".bed", ".bed.gz")):
        return read_tagalign(path)
    raise ValueError(f"{path}: expected a .bam, tagAlign or bigWig file")


def is_fragments(path: PathLike) -> bool:
    """Whether a file is a fragment file (named ``*fragments*.tsv[.gz]``)."""
    name = Path(path).name
    return "fragments" in name and name.endswith((".tsv", ".tsv.gz"))


def count(
    source: Source,
    regions: pd.DataFrame,
    *,
    double_sex_chromosomes: bool = True,
) -> np.ndarray:
    """Counts of ``source`` over ``regions``; chrX and chrY counts are doubled by default."""
    values = source.count(regions)
    if double_sex_chromosomes:
        values = values * np.where(sex_chromosomes(regions["chr"]), 2, 1)
    return values


def mean_count(
    sources: Sequence[Source],
    regions: pd.DataFrame,
    *,
    double_sex_chromosomes: bool = True,
) -> np.ndarray:
    """Counts averaged over several sources."""
    total = count(sources[0], regions, double_sex_chromosomes=double_sex_chromosomes)
    if len(sources) == 1:
        return total
    for source in sources[1:]:
        total = total + count(source, regions, double_sex_chromosomes=double_sex_chromosomes)
    return total / len(sources)


def sex_chromosomes(chroms: pd.Series) -> np.ndarray:
    """Chromosomes whose name ends in X or Y."""
    return chroms.astype(str).str.endswith(("X", "Y")).to_numpy()


def load_all(paths: Mapping[str, Sequence[PathLike]]) -> dict[str, list[Source]]:
    """Load the signal files of each assay."""
    cache: dict[str, Source] = {}
    out = {}
    for assay, files in paths.items():
        out[assay] = [cache.setdefault(str(p), load(p)) for p in files]
    return out


class _bigwig:
    def __init__(self, path: PathLike):
        import pyBigWig

        self.bw = pyBigWig.open(str(path))

    def __enter__(self):
        return self.bw

    def __exit__(self, *exc):
        self.bw.close()


FLAVORS = ("abc", "fragment", "insertion", "paired-insertion")


def read_fragments(
    path: PathLike,
    *,
    groups: Mapping[str, str] | pd.Series | None = None,
    flavor: str = "abc",
) -> dict[str, Source]:
    """Pseudobulk sources from a fragment file (chrom, start, end, barcode, ...).

    Parameters
    ----------
    path
        Fragment file, plain or gzipped; ``#`` header lines are skipped.
    groups
        Group of each barcode, e.g. ``adata.obs["leiden"]``; fragments of other barcodes are
        ignored. Without it, all fragments form one group named ``"all"``.
    flavor
        How fragments are counted over regions:

        ``"abc"``
            Each fragment is split into two reads, ``[start, mid)`` and ``[mid + 1, end)``,
            as in the ABC scATAC-seq tagAlign conversion. Library size: reads.
        ``"fragment"``
            Fragments overlapping the region. Library size: fragments.
        ``"insertion"``
            Tn5 insertions (``start`` and ``end - 1``) in the region. Library size: insertions.
        ``"paired-insertion"``
            Fragments with at least one insertion in the region. Library size: fragments.
    """
    if flavor not in FLAVORS:
        raise ValueError(f"flavor must be one of {FLAVORS}, not {flavor!r}")
    chroms, starts, ends, codes, labels = _read_fragment_table(path, groups)
    out = {}
    base = Path(path).name
    for i, label in enumerate(labels):
        rows = np.flatnonzero(codes == i)
        name = f"{base}.{label}" if groups is not None else base
        c, s, e = chroms[rows], starts[rows], ends[rows]
        out[str(label)] = _fragment_source(name, c, s, e, flavor)
    return out


def count_fragments(
    path: PathLike,
    regions: pd.DataFrame,
    *,
    groups: Mapping[str, str] | pd.Series | None = None,
    flavor: str = "abc",
) -> pd.DataFrame:
    """Counts of a fragment file over ``regions``, one column per group.

    See :func:`read_fragments` for ``groups`` and ``flavor``. Library sizes are stored in
    ``.attrs["total"]``.
    """
    sources = read_fragments(path, groups=groups, flavor=flavor)
    counts = pd.DataFrame(
        {label: src.count(regions) for label, src in sources.items()}, index=regions.index
    )
    counts.attrs["total"] = {label: src.total for label, src in sources.items()}
    return counts


def _fragment_source(name, chroms, starts, ends, flavor) -> Source:
    n = len(starts)
    if flavor == "abc":
        mid = (starts + ends) // 2
        return Reads.from_intervals(
            name,
            np.concatenate([chroms, chroms]),
            np.concatenate([starts, mid + 1]),
            np.concatenate([mid, ends]),
            2 * n,
        )
    if flavor == "fragment":
        return Reads.from_intervals(name, chroms, starts, ends, n)
    if flavor == "insertion":
        cuts = np.concatenate([starts, ends - 1])
        return Reads.from_intervals(name, np.concatenate([chroms, chroms]), cuts, cuts + 1, 2 * n)
    left, right = {}, {}
    codes, labels = pd.factorize(chroms)
    for i, chrom in enumerate(labels):
        rows = codes == i
        left[str(chrom)] = starts[rows]
        right[str(chrom)] = ends[rows] - 1
    return PairedInsertions(name, left, right, float(n))


def _read_fragment_table(path, groups):
    import pyarrow.compute as pc
    import pyarrow.csv as pacsv

    skip = 0
    with gzip.open(path, "rt") if str(path).endswith(".gz") else open(path) as f:
        for line in f:
            if not line.startswith("#"):
                break
            skip += 1
    table = pacsv.read_csv(
        path,
        read_options=pacsv.ReadOptions(skip_rows=skip, autogenerate_column_names=True),
        parse_options=pacsv.ParseOptions(delimiter="\t"),
        convert_options=pacsv.ConvertOptions(
            include_columns=["f0", "f1", "f2", "f3"],
            column_types={"f0": "string", "f1": "int64", "f2": "int64", "f3": "string"},
        ),
    )
    chroms = table.column("f0").to_numpy(zero_copy_only=False).astype(object)
    starts = table.column("f1").to_numpy()
    ends = table.column("f2").to_numpy()
    if groups is None:
        return chroms, starts, ends, np.zeros(len(starts), np.int64), ["all"]
    groups = pd.Series(groups)
    barcodes = pc.dictionary_encode(table.column("f3")).combine_chunks()
    labels = list(pd.unique(groups.astype(str)))
    lookup = groups.astype(str).map({g: i for i, g in enumerate(labels)})
    per_barcode = (
        pd.Series(barcodes.dictionary.to_pylist())
        .map(lookup)
        .fillna(-1)
        .astype(np.int64)
        .to_numpy()
    )
    codes = per_barcode[barcodes.indices.to_numpy(zero_copy_only=False)]
    return chroms, starts, ends, codes, labels


def _in_range(sorted_positions: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.searchsorted(sorted_positions, b, side="left") - np.searchsorted(
        sorted_positions, a, side="left"
    )


def _count_inside(left: np.ndarray, right: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Number of fragments with ``a <= left`` and ``right < b`` for each region."""
    values = np.unique(right)
    order = np.argsort(-left, kind="stable")
    point_rank = np.searchsorted(values, right[order]) + 1
    query_rank = np.searchsorted(values, b, side="left")
    return _dominance()(left[order], point_rank, a, query_rank, len(values))


def _dominance_counts(left_desc, rank_desc, a, query_rank, n_ranks):
    tree = np.zeros(n_ranks + 1, np.int64)
    out = np.zeros(len(a), np.int64)
    j = 0
    for q in np.argsort(-a):
        while j < len(left_desc) and left_desc[j] >= a[q]:
            i = rank_desc[j]
            while i <= n_ranks:
                tree[i] += 1
                i += i & -i
            j += 1
        total = 0
        i = query_rank[q]
        while i > 0:
            total += tree[i]
            i -= i & -i
        out[q] = total
    return out


@functools.cache
def _dominance():
    from numba import njit

    return njit(cache=True)(_dominance_counts)
