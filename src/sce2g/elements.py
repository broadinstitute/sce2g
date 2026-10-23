"""Candidate elements and ABC scores of one cell cluster, with abc-model."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from abcmodel import activity, io, peaks, predict, reference, regions
from abcmodel import signal as _signal

from sce2g import features


@dataclass
class ABC:
    """ABC results of a cluster: peaks, candidate elements, element and gene tables, all pairs."""

    peaks: pd.DataFrame
    regions: pd.DataFrame
    enhancers: pd.DataFrame
    genes: pd.DataFrame
    pred: pd.DataFrame
    reads: _signal.Source


@dataclass
class Fragments:
    """Fragments as arrays of chromosomes, starts, ends and cell barcodes."""

    chroms: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    barcodes: np.ndarray

    def __iter__(self):
        return iter((self.chroms, self.starts, self.ends, self.barcodes))

    def __len__(self) -> int:
        return len(self.chroms)

    def cells(self, cells) -> Fragments:
        """The fragments of ``cells``."""
        keep = pd.Index(pd.unique(np.asarray(cells, dtype=object))).get_indexer(self.barcodes) >= 0
        return Fragments(*(a[keep] for a in self))


def read_fragments(path, chrom_sizes: Mapping[str, int]) -> Fragments:
    """Fragments of a fragment file on the ``chrom_sizes`` chromosomes."""
    import pyarrow.csv as pacsv

    table = pacsv.read_csv(
        path,
        read_options=pacsv.ReadOptions(autogenerate_column_names=True),
        parse_options=pacsv.ParseOptions(delimiter="\t"),
        convert_options=pacsv.ConvertOptions(
            include_columns=["f0", "f1", "f2", "f3"],
            column_types={"f0": "string", "f1": "int64", "f2": "int64", "f3": "string"},
        ),
    )
    chroms = table.column("f0").to_numpy(zero_copy_only=False).astype(object)
    keep = pd.Index(list(chrom_sizes)).get_indexer(chroms) >= 0
    return Fragments(
        chroms[keep],
        table.column("f1").to_numpy()[keep],
        table.column("f2").to_numpy()[keep],
        table.column("f3").to_numpy(zero_copy_only=False).astype(object)[keep],
    )


def abc(
    chroms: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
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
) -> ABC:
    """ABC for one cluster from its fragments, each split into two reads as in scE2G.

    ``genes`` is a gene BED table (:func:`abcmodel.io.read_genes`) and ``tss`` the TSS regions
    added to the candidates. Peaks are called with MACS3 unless ``cluster_peaks`` are given.
    """
    ref = reference.load(genome)
    source = _signal._fragment_source(f"{name}.tagAlign", chroms, starts, ends, "abc")
    if cluster_peaks is None:
        cluster_peaks = peaks.call_fragments(
            chroms, starts, ends, name=name, workdir=workdir, threads=threads
        )
    cand = regions.candidates(
        cluster_peaks, [source], chrom_sizes, exclusion_list=ref.exclusion_list, include=tss
    )
    gene_table = activity.prepare_genes(genes, chrom_sizes)
    signals = {"ATAC": [source]}
    gene_activity = activity.genes(
        gene_table, signals, chrom_sizes, accessibility="ATAC",
        ubiquitous=io.read_gene_list(ref.ubiquitous_genes),
    )  # fmt: skip
    enhancers = activity.enhancers(
        cand, signals, gene_table, chrom_sizes, accessibility="ATAC", qnorm=ref.qnorm
    )
    pred = predict.run(enhancers, gene_activity, accessibility="ATAC", hic=hic, cell_type=name)
    pred["isSelfGenic"] = features.self_genic(pred, gene_table)
    return ABC(cluster_peaks, cand, enhancers, gene_activity, pred, source)
