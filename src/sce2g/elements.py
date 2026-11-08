"""Candidate elements and ABC scores of one cell cluster, with :mod:`sce2g.abc`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from sce2g import features, reference
from sce2g.abc import activity, io, peaks, predict, regions
from sce2g.abc import signal as _signal
from sce2g.abc.signal import Fragments


@dataclass
class ABC:
    """ABC results of a cluster: peaks, candidate elements, element and gene tables, all pairs."""

    peaks: pd.DataFrame
    regions: pd.DataFrame
    enhancers: pd.DataFrame
    genes: pd.DataFrame
    pred: pd.DataFrame


def read_fragments(path, chrom_sizes: Mapping[str, int]) -> Fragments:
    """Fragments of a fragment file on the ``chrom_sizes`` chromosomes."""
    frags = Fragments.read(path)
    keep = pd.Index(list(chrom_sizes)).get_indexer(frags.chroms)[frags.chrom_codes] >= 0
    return frags if keep.all() else frags.take(keep)


def abc(
    fragments: Fragments,
    *,
    name: str,
    genes: pd.DataFrame,
    tss: pd.DataFrame,
    chrom_sizes: Mapping[str, int],
    genome: str = "hg38",
    cluster_peaks: pd.DataFrame | None = None,
    hic=None,
    workdir=None,
    threads: int | None = None,
    split_summits: bool = False,
    qnorm_method: str | None = "rank",
    accessibility_measure: str = "reads",
) -> ABC:
    """ABC for one cluster from its fragments (:func:`read_fragments`), each split into two reads.

    ``genes`` is a gene BED table (:func:`sce2g.abc.io.read_genes`) and ``tss`` the TSS regions
    added to the candidates. Peaks are called with MACS3 unless ``cluster_peaks`` are given.
    ``split_summits`` cuts elements between summits (:func:`sce2g.abc.regions.candidates`) and
    counts each read in the element holding its midpoint. ``qnorm_method`` is ``"rank"``,
    ``"quantile"`` or ``None`` (no quantile normalization) and ``accessibility_measure``
    ``"reads"`` or ``"density"`` (:func:`sce2g.abc.activity.enhancers`).
    """
    regions.check_split(split_summits, qnorm_method)
    ref = reference.load(genome)
    options = {"midpoints": True} if split_summits else {}
    source = _signal._source(f"{name}.tagAlign", fragments, "abc", **options)
    if cluster_peaks is None:
        chroms = pd.Categorical.from_codes(fragments.chrom_codes, fragments.chroms)
        cluster_peaks = peaks.call_fragments(
            chroms, fragments.starts, fragments.ends, name=name, workdir=workdir, threads=threads
        )
    cand = regions.candidates(
        cluster_peaks, [source], chrom_sizes, exclusion_list=ref.exclusion_list, include=tss,
        split_summits=split_summits,
    )  # fmt: skip
    gene_table = activity.prepare_genes(genes, chrom_sizes)
    signals = {"ATAC": [source]}
    gene_activity = activity.genes(
        gene_table, signals, chrom_sizes, accessibility="ATAC",
        ubiquitous=io.read_gene_list(ref.ubiquitous_genes),
    )  # fmt: skip
    enhancers = activity.enhancers(
        cand, signals, gene_table, chrom_sizes, accessibility="ATAC",
        qnorm=None if qnorm_method is None else ref.qnorm, qnorm_method=qnorm_method,
        accessibility_measure=accessibility_measure, midpoints=split_summits, fragments=fragments,
    )  # fmt: skip
    pred = predict.run(enhancers, gene_activity, accessibility="ATAC", hic=hic)
    pred["is_self_genic"] = features.self_genic(pred, gene_table)
    return ABC(cluster_peaks, cand, enhancers, gene_activity, pred)
