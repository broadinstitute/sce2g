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

from sce2g.abc import _cpus, _intervals

PathLike = str | os.PathLike


@dataclass
class Reads:
    """Read intervals per chromosome, sorted for overlap counting.

    ``starts`` and ``ends`` are sorted independently; ``name`` labels the source (a file or a
    cell group) and ``total`` is the library size for RPM normalization. ``midpoints``, when
    built (``_source(..., midpoints=True)``), are the sorted read midpoints.
    """

    name: str
    starts: dict[str, np.ndarray]
    ends: dict[str, np.ndarray]
    total: float
    midpoints: dict[str, np.ndarray] | None = None

    @classmethod
    def from_intervals(
        cls, name: str, chroms: np.ndarray, starts: np.ndarray, ends: np.ndarray, total: float
    ) -> Reads:
        """Build from unsorted read intervals; zero-length reads count as 1 bp each side."""
        reads = _fragment_source(name, chroms, starts, ends, "fragment")
        reads.total = float(total)
        return reads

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

    def count_midpoints(self, regions: pd.DataFrame) -> np.ndarray:
        """Number of reads whose midpoint is in each region, so book-ended regions share none."""
        if self.midpoints is None:
            raise ValueError(f"{self.name}: the reads were built without midpoints")
        out = np.zeros(len(regions), dtype=np.int64)
        for chrom, idx in _intervals.by_chrom(regions):
            if chrom in self.midpoints:
                out[idx] = _in_range(
                    self.midpoints[chrom],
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
    """Fragments counted once per region when either Tn5 insertion falls inside it.

    ``left`` and ``right`` are the sorted insertions per chromosome; ``right_by_left`` holds the
    right insertions in the order of ``left``.
    """

    name: str
    left: dict[str, np.ndarray]
    right: dict[str, np.ndarray]
    right_by_left: dict[str, np.ndarray]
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
            inside = _count_inside(left, self.right_by_left[chrom], right, a, b)
            out[idx] = _in_range(left, a, b) + _in_range(right, a, b) - inside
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

    from sce2g.abc import _bam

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
    reads = Fragments.read(path, barcodes=False)
    return _source(reads.name, reads, "fragment")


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
    midpoints: bool = False,
) -> np.ndarray:
    """Counts of ``source`` over ``regions``; chrX and chrY counts are doubled by default.

    With ``midpoints``, reads are counted by their midpoint (:meth:`Reads.count_midpoints`);
    bigWig sums are additive already and unchanged.
    """
    if midpoints and not isinstance(source, BigWig):
        values = source.count_midpoints(regions)
    else:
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


def load_all(
    paths: Mapping[str, Sequence[PathLike]], cache: dict[str, Source] | None = None
) -> dict[str, list[Source]]:
    """Load the signal files of each assay, each file once.

    ``cache`` holds sources already loaded, by path; newly loaded ones are added to it.
    """
    cache = {} if cache is None else cache
    out = {}
    for assay, files in paths.items():
        for p in files:
            if str(p) not in cache:
                cache[str(p)] = load(p)
        out[assay] = [cache[str(p)] for p in files]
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


@dataclass
class Fragments:
    """Fragments of a fragment file, with chromosomes and barcodes as integer codes.

    Fragment ``i`` is ``[starts[i], ends[i])`` on chromosome ``chroms[chrom_codes[i]]``, from
    cell ``barcodes[barcode_codes[i]]``. Rows are in file order. Codes are int32; positions are
    int32 unless a position needs int64. ``chroms`` and ``barcodes`` are object arrays of the
    distinct names in order of first appearance; ``barcode_codes`` and ``barcodes`` are ``None``
    when barcodes were not read. ``name`` is the file name.

    Examples
    --------
    Keep the fragments of some cells on some chromosomes, then count them:

    >>> frags = Fragments.read("fragments.tsv.gz")
    >>> on_chrom = np.isin(frags.chroms, ["chr1", "chr2"])[frags.chrom_codes]
    >>> in_cells = pd.Index(cells).get_indexer(frags.barcodes)[frags.barcode_codes] >= 0
    >>> sources = read_fragments(frags.take(on_chrom & in_cells))
    """

    name: str
    chrom_codes: np.ndarray
    chroms: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    barcode_codes: np.ndarray | None = None
    barcodes: np.ndarray | None = None

    @classmethod
    def read(cls, path: PathLike, *, barcodes: bool = True) -> Fragments:
        """Read a fragment file (chrom, start, end, barcode, ...), plain or gzipped.

        ``#`` header lines are skipped. Without ``barcodes``, the fourth column is not read, so
        BED and tagAlign files can be read too.
        """
        import pyarrow as pa
        import pyarrow.csv as pacsv

        skip = 0
        with gzip.open(path, "rt") if str(path).endswith(".gz") else open(path) as f:
            for line in f:
                if not line.startswith("#"):
                    break
                skip += 1
        names = pa.dictionary(pa.int32(), pa.string())
        types = {"f0": names, "f1": "int32", "f2": "int32"} | ({"f3": names} if barcodes else {})

        def read_csv(types):
            return pacsv.read_csv(
                path,
                read_options=pacsv.ReadOptions(
                    skip_rows=skip, autogenerate_column_names=True, block_size=64 << 20
                ),
                parse_options=pacsv.ParseOptions(delimiter="\t"),
                convert_options=pacsv.ConvertOptions(
                    include_columns=list(types), column_types=types
                ),
            )

        try:
            table = read_csv(types)
        except pa.ArrowInvalid:  # positions beyond int32
            table = read_csv(types | {"f1": "int64", "f2": "int64"})
        chroms = table.column("f0").combine_chunks()
        out = cls(
            Path(path).name,
            chroms.indices.to_numpy(),
            chroms.dictionary.to_numpy(zero_copy_only=False),
            table.column("f1").to_numpy(),
            table.column("f2").to_numpy(),
        )
        if barcodes:
            cells = table.column("f3").combine_chunks()
            out.barcode_codes = cells.indices.to_numpy()
            out.barcodes = cells.dictionary.to_numpy(zero_copy_only=False)
        return out

    def __len__(self) -> int:
        return len(self.starts)

    def take(self, rows) -> Fragments:
        """The fragments at ``rows`` (positions, a slice or a boolean mask)."""
        cells = None if self.barcode_codes is None else self.barcode_codes[rows]
        return Fragments(
            self.name,
            self.chrom_codes[rows],
            self.chroms,
            self.starts[rows],
            self.ends[rows],
            cells,
            self.barcodes,
        )

    def group_codes(self, groups: Mapping[str, str] | pd.Series) -> tuple[np.ndarray, list[str]]:
        """Group index of each fragment and the group labels.

        ``groups`` maps barcodes to groups. Fragments of barcodes without a group (missing, NaN
        or None) get -1.
        """
        groups = pd.Series(groups).dropna().astype(str)
        labels = list(pd.unique(groups))
        lookup = groups.map({g: i for i, g in enumerate(labels)})
        per_barcode = pd.Series(self.barcodes).map(lookup).fillna(-1).to_numpy(np.int32)
        return per_barcode[self.barcode_codes], labels


def read_fragments(
    path: PathLike | Fragments,
    *,
    groups: Mapping[str, str] | pd.Series | None = None,
    flavor: str = "abc",
) -> dict[str, Source]:
    """Pseudobulk sources from a fragment file (chrom, start, end, barcode, ...).

    Parameters
    ----------
    path
        Fragment file, plain or gzipped (``#`` header lines are skipped), or :class:`Fragments`.
    groups
        Group of each barcode, e.g. ``adata.obs["leiden"]``; fragments of other barcodes, or of
        barcodes whose group is missing, are ignored. Without it, all fragments form one group
        named ``"all"``.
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
    frags = (
        path if isinstance(path, Fragments) else Fragments.read(path, barcodes=groups is not None)
    )
    if groups is None:
        return {"all": _source(frags.name, frags, flavor)}
    codes, labels = frags.group_codes(groups)
    rows = _split(codes, len(labels))
    return {
        label: _source(f"{frags.name}.{label}", frags.take(r), flavor)
        for label, r in zip(labels, rows, strict=True)
    }


def count_fragments(
    path: PathLike | Fragments,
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


DENSITY_BIN, DENSITY_SIGMA = 10, 100  # bp


def density(fragments: Fragments, regions: pd.DataFrame) -> np.ndarray:
    """Peak smoothed cut-site density of each region, per 500 bp and million cut sites.

    Tn5 cut sites (fragment ``start`` and ``end - 1``) are counted in 10 bp bins and smoothed
    with a Gaussian of 100 bp truncated at 4 sigma; a region gets the maximum over its bins (0
    without bins). chrX and chrY are doubled, as read counts are.
    """
    from scipy import ndimage

    chrom_rows = _split(fragments.chrom_codes, len(fragments.chroms))
    rows = dict(zip(fragments.chroms, chrom_rows, strict=True))
    out = np.zeros(len(regions))
    for chrom, idx in _intervals.by_chrom(regions):
        if chrom not in rows:
            continue
        r = rows[chrom]
        cuts = np.concatenate([fragments.starts[r], fragments.ends[r] - 1]) // DENSITY_BIN
        lo = regions["start"].to_numpy()[idx] // DENSITY_BIN
        hi = (regions["end"].to_numpy()[idx] - 1) // DENSITY_BIN + 1
        counts = np.bincount(cuts, minlength=hi.max()).astype(float)
        smooth = ndimage.gaussian_filter1d(
            counts, DENSITY_SIGMA / DENSITY_BIN, truncate=4.0, mode="constant"
        )
        out[idx] = [smooth[a:b].max() if b > a else 0.0 for a, b in zip(lo, hi, strict=True)]
    out *= np.where(sex_chromosomes(regions["chr"]), 2, 1)
    return 1e6 * out * (500 / DENSITY_BIN) / (2 * len(fragments))


def _split(codes: np.ndarray, n: int) -> list[slice | np.ndarray]:
    """Rows of each code ``0..n-1`` in input order; negative codes are dropped."""
    bounds = np.cumsum(np.bincount(codes + 1, minlength=n + 1))
    if np.all(codes[1:] >= codes[:-1]):
        return [slice(bounds[i], bounds[i + 1]) for i in range(n)]
    order = np.argsort(codes, kind="stable")
    return [order[bounds[i] : bounds[i + 1]] for i in range(n)]


def _source(name: str, fragments: Fragments, flavor: str, *, midpoints: bool = False) -> Source:
    """Source of ``flavor``, built and sorted per chromosome on threads.

    With ``midpoints``, reads also keep their midpoints ``start + (end - start) // 2``.
    """
    if midpoints and flavor == "paired-insertion":
        raise ValueError("paired insertions have no read midpoints")
    rows = _split(fragments.chrom_codes, len(fragments.chroms))
    present = [i for i, r in enumerate(rows) if fragments.starts[r].size]

    def build(i):
        s, e = fragments.starts[rows[i]], fragments.ends[rows[i]]
        if flavor == "paired-insertion":
            order = np.argsort(s, kind="stable")
            right = e[order] - 1
            return s[order], np.sort(right), right
        if flavor == "abc":
            mid = s + (e - s) // 2
            s, e = np.concatenate([s, mid + 1]), np.concatenate([mid, e])
        elif flavor == "insertion":
            s = np.concatenate([s, e - 1])
            e = s + 1
        s, e = _intervals._padded(s, e)
        if midpoints:
            return np.sort(s), np.sort(e), np.sort(s + (e - s) // 2)
        return np.sort(s), np.sort(e)

    with ThreadPoolExecutor(_cpus.available()) as pool:
        parts = list(pool.map(build, present))
    chroms = [str(fragments.chroms[i]) for i in present]
    width = 3 if flavor == "paired-insertion" or midpoints else 2
    columns = [{c: p[k] for c, p in zip(chroms, parts, strict=True)} for k in range(width)]
    n = len(fragments)
    if flavor == "paired-insertion":
        return PairedInsertions(name, *columns, float(n))
    total = float(2 * n if flavor in ("abc", "insertion") else n)
    return Reads(name, columns[0], columns[1], total, *columns[2:])


def _fragment_source(name, chroms, starts, ends, flavor) -> Source:
    """:func:`_source` from an array of chromosome names (as used by sce2g)."""
    codes, labels = pd.factorize(chroms)
    labels = np.asarray(labels, dtype=object)
    return _source(name, Fragments(name, codes, labels, starts, ends), flavor)


def _in_range(sorted_positions: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = _intervals.like(a, sorted_positions), _intervals.like(b, sorted_positions)
    return np.searchsorted(sorted_positions, b, side="left") - np.searchsorted(
        sorted_positions, a, side="left"
    )


def _count_inside(
    left: np.ndarray, right_by_left: np.ndarray, right: np.ndarray, a: np.ndarray, b: np.ndarray
) -> np.ndarray:
    """Number of fragments with ``a <= left`` and ``right < b`` for each region.

    ``left`` and ``right`` are sorted; ``right_by_left`` is ``right`` in the order of ``left``.
    """
    values = right[np.r_[True, right[1:] != right[:-1]]]
    point_rank = np.searchsorted(values, right_by_left[::-1]) + 1
    query_rank = np.searchsorted(values, _intervals.like(b, values), side="left")
    return _dominance()(left[::-1], point_rank, a, query_rank, len(values))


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
