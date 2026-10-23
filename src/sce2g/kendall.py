"""Kendall rank correlation between element accessibility and gene expression."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import scipy.sparse as sp
from abcmodel import _intervals

from sce2g import rna as _rna
from sce2g.features import GENE


def pairs(peaks: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Peak-gene pairs: each peak with the target genes of the ABC elements it overlaps.

    Pairs are unique per peak and gene Ensembl ID. Peaks are named ``chr-start-end`` and pairs
    ``<peak>_<Ensembl ID>``; rows are sorted by pair name.
    """
    peaks = peaks[["chr", "start", "end"]].drop_duplicates(ignore_index=True)
    elements = pred[["chr", "start", "end"]].reset_index(drop=True)
    ip, ie = _intervals.overlap_pairs(peaks, elements)
    gene, genes = pd.factorize(pred[GENE].to_numpy()[ie])
    gene_names = pred["TargetGene"].to_numpy()[ie]
    _, first = np.unique(ip.astype(np.int64) * len(genes) + gene, return_index=True)
    names = pa.array(
        (
            peaks["chr"] + "-" + peaks["start"].astype(str) + "-" + peaks["end"].astype(str)
        ).to_numpy(),
        pa.string(),
    )
    peak_name = names.take(pa.array(ip[first]))
    target = pa.array(genes, pa.string()).take(pa.array(gene[first]))
    pair_name = pc.binary_join_element_wise(peak_name, target, "_")
    order = pc.sort_indices(pair_name).to_numpy()
    out = peaks.iloc[ip[first][order]].reset_index(drop=True)
    out["TargetGene"] = gene_names[first][order]
    for col, values in ((GENE, target), ("PeakName", peak_name), ("PairName", pair_name)):
        out[col] = values.take(order).to_numpy(zero_copy_only=False)
    return out


def correlations(
    pair_table: pd.DataFrame,
    expression: sp.csc_matrix,
    genes,
    accessibility: sp.csc_matrix,
    peaks,
    *,
    threads: int = 1,
) -> np.ndarray:
    """Kendall tau-b of each pair's gene expression and binary peak accessibility across cells.

    ``expression`` is genes by cells and ``accessibility`` peaks by cells, with the same cells.
    Pairs whose gene or peak is missing get NaN.
    """
    import os

    os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, threads)))
    from fast_kendall_sc import batch_kendall_tau

    gene_index = pd.Index(genes).get_indexer(pair_table[GENE])
    peak_index = pd.Index(peaks).get_indexer(pair_table["PeakName"])
    found = (gene_index >= 0) & (peak_index >= 0)
    out = np.full(len(pair_table), np.nan)
    if found.any():
        out[found] = batch_kendall_tau(
            sp.csc_matrix(expression.T), sp.csc_matrix(accessibility.T),
            gene_index[found], peak_index[found],
        )  # fmt: skip
    return out


def expression_pairs(
    pair_table: pd.DataFrame,
    counts: _rna.Counts,
    accessibility: sp.csc_matrix,
    *,
    gene_ids: np.ndarray,
    threads: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kendall correlations and expression metrics of the pairs, and the per-gene metrics.

    ``counts`` holds the cells of ``accessibility``, in its order; ``gene_ids`` is the Ensembl ID
    of each of its rows in the gene annotation, None when it has none (see
    :func:`sce2g.rna.gene_ids`). Metrics are indexed by Ensembl ID.
    """
    normalized = _rna.log_normalize(counts.matrix)
    metrics = _rna.metrics(counts.matrix, normalized, counts.genes)
    ids = pd.Series(gene_ids, dtype=object)
    rows = np.flatnonzero(ids.notna().to_numpy() & ~ids.duplicated().to_numpy())
    ids = ids.to_numpy(object)[rows]
    metrics = metrics.iloc[rows].set_axis(pd.Index(ids, name=GENE))
    peak_names = pair_table["PeakName"].drop_duplicates().to_numpy()
    in_data = pair_table[GENE].isin(ids) & pair_table["PeakName"].isin(peak_names)
    out = pair_table[in_data].copy()
    out["Kendall"] = correlations(
        out, normalized[rows], ids, accessibility, peak_names, threads=threads
    )
    for col in ("mean_log_normalized_rna", "RnaDetectedPercent", "RnaPseudobulkTPM"):
        out[col] = metrics[col].reindex(out[GENE]).to_numpy()
    out = out.sort_values(["chr", "start", "end", "TargetGene"], kind="stable")
    cols = ["chr", "start", "end", "TargetGene", GENE, "PeakName", "PairName",
            "mean_log_normalized_rna", "RnaDetectedPercent", "RnaPseudobulkTPM", "Kendall"]  # fmt: skip
    return out[cols].reset_index(drop=True), metrics
