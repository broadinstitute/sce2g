"""Single-cell helpers for AnnData and SnapATAC2 workflows.

Cells are pseudobulked by group (e.g. ``adata.obs["leiden"]``) and ABC runs on each group's
ATAC signal.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from sce2g import reference
from sce2g.abc import activity, contact, io, peaks, predict, regions, score
from sce2g.abc import signal as _signal

log = logging.getLogger(__name__)


def pseudobulk(
    fragments: io.PathLike,
    groups: Mapping[str, str] | pd.Series,
    *,
    flavor: str = "abc",
) -> dict[str, _signal.Source]:
    """Per-group signal from a fragment file; see :func:`sce2g.abc.signal.read_fragments`."""
    return _signal.read_fragments(fragments, groups=groups, flavor=flavor)


def predict_groups(
    fragments: io.PathLike,
    groups: Mapping[str, str] | pd.Series,
    *,
    flavor: str = "abc",
    genome: str = "hg38",
    genes: pd.DataFrame | io.PathLike | None = None,
    tss: pd.DataFrame | io.PathLike | None = None,
    chrom_sizes: io.PathLike | None = None,
    exclusion_list: pd.DataFrame | io.PathLike | None = None,
    qnorm: pd.DataFrame | io.PathLike | None = None,
    ubiquitous_genes: io.PathLike | None = None,
    candidate_regions: pd.DataFrame | None = None,
    group_peaks: Mapping[str, pd.DataFrame] | None = None,
    hic: contact.HiC | None = None,
    threshold: float | None = None,
    n_strongest: int = 150_000,
    min_reads: int = 0,
    keep_all: bool = False,
    workdir: io.PathLike | None = None,
    split_summits: bool = False,
    qnorm_method: str | None = "rank",
    accessibility_measure: str = "reads",
) -> pd.DataFrame:
    """ABC predictions for each group of cells.

    Parameters
    ----------
    fragments
        Fragment file of all cells.
    groups
        Group of each barcode, e.g. ``adata.obs["leiden"]``.
    flavor
        Counting flavor, see :func:`sce2g.abc.signal.read_fragments`.
    genome
        Genome of the reference files used for arguments left as ``None``.
    genes, tss
        Gene annotation and promoter regions.
    chrom_sizes, exclusion_list, qnorm, ubiquitous_genes
        Chromosome sizes, regions excluded from candidates, quantile-normalization reference and
        ubiquitously expressed genes.
    candidate_regions
        Shared candidate regions for all groups. Without them, candidate regions are built per
        group from peaks.
    group_peaks
        narrowPeak tables per group. Missing groups get peaks from MACS3, called on the group's
        fragments split into reads as in ABC's scATAC-seq tagAlign conversion, all in one
        process.
    hic
        Hi-C contacts; without it, contact is the powerlaw. Each chromosome is read once and
        kept in memory for all groups.
    threshold
        Score threshold; defaults to the recommended threshold for ATAC without H3K27ac.
    n_strongest
        Peak clusters kept per group.
    min_reads
        Groups whose library size is smaller are skipped.
    keep_all
        Return all scored pairs instead of the thresholded ones.
    workdir
        Directory for MACS3 files (a temporary directory by default).
    split_summits, qnorm_method, accessibility_measure
        Element and activity options, see :func:`sce2g.elements.abc`; ``split_summits`` builds
        the candidates from peaks, so not with ``candidate_regions``.

    Returns
    -------
    Predictions of all groups, with a ``group`` column.
    """
    if flavor not in _signal.FLAVORS:
        raise ValueError(f"flavor must be one of {_signal.FLAVORS}, not {flavor!r}")
    regions.check_split(split_summits, qnorm_method)
    if split_summits and candidate_regions is not None:
        raise ValueError("split_summits builds candidates from peaks, not candidate_regions")
    ref = reference.load(genome)
    sizes = io.read_chrom_sizes(chrom_sizes or ref.chrom_sizes)
    gene_table = genes if isinstance(genes, pd.DataFrame) else io.read_genes(genes or ref.genes)
    gene_table = activity.prepare_genes(gene_table, sizes)
    include = tss if tss is not None else ref.tss
    qnorm = None if qnorm_method is None else (ref.qnorm if qnorm is None else qnorm)
    kind = "hic" if hic is not None else "powerlaw"
    cutoff = threshold if threshold is not None else score.default_threshold("ATAC", False, kind)
    ubiquitous = io.read_gene_list(ubiquitous_genes or ref.ubiquitous_genes)
    if hic is not None:
        hic = dataclasses.replace(hic, cache=True)
    frags = _signal.Fragments.read(fragments)
    codes, labels = frags.group_codes(groups)
    group_peaks = dict(group_peaks or {})
    kept, missing, kept_fragments = {}, {}, {}
    options = {"midpoints": True} if split_summits else {}
    for group, rows in zip(labels, _signal._split(codes, len(labels)), strict=True):
        sub = frags.take(rows)
        source = _signal._source(f"{frags.name}.{group}", sub, flavor, **options)
        if source.total < min_reads:
            log.info("skipping group %s: library size %d", group, source.total)
            continue
        kept[group] = source
        if accessibility_measure == "density":
            kept_fragments[group] = sub
        if candidate_regions is None and group not in group_peaks:
            chroms = pd.Categorical.from_codes(sub.chrom_codes, sub.chroms)
            missing[group] = chroms, sub.starts, sub.ends
    del frags, codes
    if missing:
        group_peaks.update(peaks.call_fragment_groups(missing, workdir=workdir))
        del missing
    tables = []
    for group, source in kept.items():
        cand = candidate_regions
        if cand is None:
            cand = regions.candidates(
                group_peaks[group],
                [source],
                sizes,
                exclusion_list=ref.exclusion_list if exclusion_list is None else exclusion_list,
                include=include,
                n_strongest=n_strongest,
                split_summits=split_summits,
            )
        signals = {"ATAC": [source]}
        genes_q = activity.genes(
            gene_table, signals, sizes, accessibility="ATAC", ubiquitous=ubiquitous
        )
        enh = activity.enhancers(
            cand,
            signals,
            gene_table,
            sizes,
            accessibility="ATAC",
            qnorm=qnorm,
            qnorm_method=qnorm_method,
            accessibility_measure=accessibility_measure,
            midpoints=split_summits,
            fragments=kept_fragments.get(group),
        )
        pred = predict.run(enh, genes_q, accessibility="ATAC", hic=hic)
        if not keep_all:
            pred = score.filter_predictions(pred, cutoff)
        tables.append(pred.assign(group=str(group)))
    if not tables:
        log.warning("no group has at least %d reads", min_reads)
        return pd.DataFrame()
    return pd.concat(tables, ignore_index=True)


def link_matrix(
    pred: pd.DataFrame, *, score_column: str = "abc_score", group: str | None = None
) -> pd.DataFrame:
    """Sparse element-by-gene (Ensembl ID) table of scores (0 where there is no prediction)."""
    from scipy import sparse

    if group is not None:
        pred = pred[pred["group"] == group]
    element = pred["chr"] + ":" + pred["start"].astype(str) + "-" + pred["end"].astype(str)
    rows, elements = pd.factorize(element, sort=True)
    cols, genes = pd.factorize(pred["gene_id"], sort=True)
    scores = pd.DataFrame({"row": rows, "col": cols, "score": pred[score_column].to_numpy()})
    keep = (rows >= 0) & (cols >= 0) & scores["score"].notna().to_numpy()
    best = scores[keep].groupby(["row", "col"])["score"].max().reset_index()
    matrix = sparse.csc_matrix(
        (best["score"], (best["row"], best["col"])), shape=(len(elements), len(genes))
    )
    out = pd.DataFrame.sparse.from_spmatrix(matrix, index=elements, columns=genes).fillna(0.0)
    return out.rename_axis(index="element", columns="gene_id")


def write_tracks(
    fragments: io.PathLike,
    groups: Mapping[str, str] | pd.Series,
    outdir: io.PathLike,
    *,
    flavor: str = "abc",
    genome: str = "hg38",
    chrom_sizes: io.PathLike | None = None,
    cpm: bool = True,
) -> dict[str, Path]:
    """Write one bigWig coverage track per group (requires ``figwig``).

    Coverage counts the reads of ``flavor`` (``"abc"`` reads, ``"fragment"`` or
    ``"insertion"``) over each base, scaled to counts per million with ``cpm``. Chromosome sizes
    default to the reference file of ``genome``.
    """
    from figwig import BigWigWriter

    if flavor not in ("abc", "fragment", "insertion"):
        raise ValueError("tracks support the 'abc', 'fragment' and 'insertion' flavors")
    sizes = io.read_chrom_sizes(chrom_sizes or reference.load(genome).chrom_sizes)
    frags = _signal.Fragments.read(fragments)
    codes, labels = frags.group_codes(groups)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for group, rows in zip(labels, _signal._split(codes, len(labels)), strict=True):
        source = _signal._source(str(group), frags.take(rows), flavor)
        present = [c for c in sizes if c in source.starts]
        scale = 1e6 / source.total if cpm and source.total else 1.0
        path = outdir / f"{group}.bw"
        with BigWigWriter(str(path), {c: sizes[c] for c in present}) as writer:
            for chrom in present:
                s, e, v = _coverage(source.starts[chrom], source.ends[chrom], sizes[chrom])
                if len(s):
                    writer.write(chrom, s, v * scale, ends=e)
        paths[str(group)] = path
    return paths


def _coverage(starts: np.ndarray, ends: np.ndarray, size: int):
    """Piecewise-constant read coverage as (starts, ends, values) of covered segments."""
    starts, ends = np.clip(starts, 0, size), np.clip(ends, 0, size)
    pos = np.concatenate([starts, ends])
    delta = np.concatenate([np.ones(len(starts)), -np.ones(len(ends))])
    order = np.argsort(pos, kind="stable")
    pos, depth = pos[order], np.cumsum(delta[order])
    last = np.r_[pos[1:] != pos[:-1], True]
    pos, depth = pos[last], depth[last]
    seg_start, seg_end, seg_value = pos[:-1], pos[1:], depth[:-1]
    keep = (seg_value > 0) & (seg_end > seg_start)
    return seg_start[keep], seg_end[keep], seg_value[keep].astype(np.float32)


def parse_regions(names) -> pd.DataFrame:
    """Regions from ``chr:start-end`` strings, e.g. the ``Peaks`` column of SnapATAC2 peak tables."""
    parts = pd.Series(list(names), dtype=str).str.extract(
        r"^(?P<chr>[^:]+):(?P<start>\d+)-(?P<end>\d+)$"
    )
    if parts.isna().any().any():
        raise ValueError("regions must look like 'chr1:100-600'")
    return parts.astype({"start": np.int64, "end": np.int64})
