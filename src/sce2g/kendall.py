"""Kendall rank correlation between element accessibility and gene expression."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import scipy.sparse as sp

from sce2g import rna as _rna
from sce2g.abc import _cpus, _intervals
from sce2g.features import GENE


@dataclass
class Matrices:
    """Log-normalized expression and binary accessibility of the same cells, for :func:`tau`.

    ``expression`` is cells by genes, one column per Ensembl ID of ``genes``; ``accessibility``
    is cells by peaks, one column per ``peak_id`` of ``peaks``. Both are CSC.
    """

    expression: sp.csc_matrix
    genes: np.ndarray
    accessibility: sp.csc_matrix
    peaks: np.ndarray


def pairs(peaks: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Peak-gene pairs: each peak with the target genes of the ABC elements it overlaps.

    Pairs are unique per peak and gene Ensembl ID. Peaks are named ``chr-start-end`` (``peak_id``);
    rows are sorted by ``<peak_id>_<gene_id>``.
    """
    peaks = peaks[["chr", "start", "end"]].drop_duplicates(ignore_index=True)
    elements = pred[["chr", "start", "end"]].reset_index(drop=True)
    ip, ie = _intervals.overlap_pairs(peaks, elements)
    gene, genes = pd.factorize(pred[GENE].to_numpy()[ie])
    gene_names = pred["gene_name"].to_numpy()[ie]
    _, first = np.unique(ip.astype(np.int64) * len(genes) + gene, return_index=True)
    names = (
        peaks["chr"] + "-" + peaks["start"].astype(str) + "-" + peaks["end"].astype(str)
    ).to_numpy(object)[ip[first]]
    targets = np.asarray(genes, dtype=object)[gene[first]]
    pair_name = pc.binary_join_element_wise(
        pa.array(names, pa.string()), pa.array(targets, pa.string()), "_"
    )
    order = pc.sort_indices(pair_name).to_numpy()
    out = peaks.iloc[ip[first][order]].reset_index(drop=True)
    out["gene_name"] = gene_names[first][order]
    out[GENE] = targets[order]
    out["peak_id"] = names[order]
    return out


def correlations(
    pair_table: pd.DataFrame,
    expression: sp.csc_matrix,
    genes,
    accessibility: sp.csc_matrix,
    peaks,
    *,
    threads: int | None = None,
) -> np.ndarray:
    """Kendall tau-b of each pair's gene expression and binary peak accessibility across cells.

    ``expression`` is genes by cells and ``accessibility`` peaks by cells, with the same cells.
    Pairs whose gene or peak is missing get NaN. ``threads`` defaults to the available CPUs; the
    first call in a process fixes it.
    """
    gene_index = pd.Index(genes).get_indexer(pair_table[GENE])
    peak_index = pd.Index(peaks).get_indexer(pair_table["peak_id"])
    found = (gene_index >= 0) & (peak_index >= 0)
    out = np.full(len(pair_table), np.nan)
    if found.any():
        out[found] = tau(
            sp.csc_matrix(expression.T), sp.csc_matrix(accessibility.T),
            gene_index[found], peak_index[found], threads=threads,
        )  # fmt: skip
    return out


def tau(
    expression: sp.csc_matrix,
    accessibility: sp.csc_matrix,
    genes: np.ndarray,
    peaks: np.ndarray,
    *,
    threads: int | None = None,
) -> np.ndarray:
    """Kendall tau-b of the columns ``genes`` of ``expression`` and ``peaks`` of ``accessibility``.

    ``expression`` is cells by genes and ``accessibility`` cells by peaks (see :class:`Matrices`);
    ``genes`` and ``peaks`` are column indices, one pair per correlation. ``threads`` defaults to
    the available CPUs; the first call in a process fixes it.
    """
    import os

    os.environ["RAYON_NUM_THREADS"] = str(threads or _cpus.available())
    from fast_kendall_sc import batch_kendall_tau

    return batch_kendall_tau(expression, accessibility, genes, peaks)


def expression_pairs(
    pair_table: pd.DataFrame,
    counts: _rna.Counts,
    accessibility: sp.csc_matrix,
    *,
    gene_ids: np.ndarray,
    threads: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kendall correlations and expression metrics of the pairs, and the per-gene metrics.

    ``counts`` holds the cells of ``accessibility``, in its order; ``gene_ids`` is the Ensembl ID
    of each of its rows in the gene annotation, None when it has none (see
    :func:`sce2g.rna.gene_ids`). Metrics are indexed by Ensembl ID.
    """
    table, metrics, _ = expression_tests(
        pair_table, counts, accessibility, gene_ids=gene_ids, threads=threads
    )
    return table, metrics


def expression_tests(
    pair_table: pd.DataFrame,
    counts: _rna.Counts,
    accessibility: sp.csc_matrix,
    *,
    gene_ids: np.ndarray,
    threads: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, Matrices]:
    """:func:`expression_pairs`, also returning the matrices the correlations come from.

    The matrices hold the genes with an Ensembl ID and the peaks of ``pair_table``, for more
    correlations of the same cells (:mod:`sce2g.background`).
    """
    normalized = _rna.log_normalize(counts.matrix)
    metrics = _rna.metrics(counts.matrix, normalized, counts.genes)
    ids = pd.Series(gene_ids, dtype=object)
    rows = np.flatnonzero(ids.notna().to_numpy() & ~ids.duplicated().to_numpy())
    ids = ids.to_numpy(object)[rows]
    metrics = metrics.iloc[rows].set_axis(pd.Index(ids, name=GENE))
    peak_names = pair_table["peak_id"].drop_duplicates().to_numpy()
    matrices = Matrices(
        sp.csc_matrix(normalized[rows].T), ids, sp.csc_matrix(accessibility.T), peak_names
    )
    del normalized
    out = pair_table[pair_table[GENE].isin(ids)].copy()
    out["kendall"] = tau(
        matrices.expression, matrices.accessibility, pd.Index(ids).get_indexer(out[GENE]),
        pd.Index(peak_names).get_indexer(out["peak_id"]), threads=threads,
    )  # fmt: skip
    for col in ("rna_mean_log_norm", "rna_pct_cells", "rna_tpm"):
        out[col] = metrics[col].reindex(out[GENE]).to_numpy()
    out = out.sort_values(["chr", "start", "end", "gene_name"], kind="stable")
    cols = ["chr", "start", "end", "gene_name", GENE, "peak_id",
            "rna_mean_log_norm", "rna_pct_cells", "rna_tpm", "kendall"]  # fmt: skip
    return out[cols].reset_index(drop=True), metrics, matrices
