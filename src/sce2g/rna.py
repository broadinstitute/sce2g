"""RNA normalization and per-gene expression metrics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from numba import njit

PathLike = str | Path


@dataclass
class Counts:
    """A genes by cells count matrix (CSC) with gene names, cell names and, when known, Ensembl IDs."""

    matrix: sp.csc_matrix
    genes: np.ndarray
    cells: np.ndarray
    gene_ids: np.ndarray | None = None

    def cells_subset(self, cells) -> Counts:
        """The columns of ``cells``, in that order."""
        index = pd.Index(self.cells).get_indexer(cells)
        if (index < 0).any():
            raise KeyError("cells missing from the RNA matrix")
        return Counts(
            self.matrix[:, index].tocsc(),
            self.genes,
            np.asarray(cells, dtype=object),
            self.gene_ids,
        )


def read_counts(source, *, layer: str | None = None) -> Counts:
    """RNA counts from an AnnData object (e.g. from scanpy) or a file.

    Files can be ``.h5ad``, 10x ``.h5``, a 10x matrix directory (``Gene Expression`` features
    only) or ``.csv``/``.csv.gz`` (genes as rows, names in the first column, cells as columns;
    gzipped or not, whatever the name). For AnnData, ``layer`` selects the raw counts (default:
    ``X``).
    """
    if hasattr(source, "obs_names"):
        return from_anndata(source, layer=layer)
    path = Path(source)
    if path.is_dir():
        return _read_10x_dir(path)
    if path.suffix == ".h5ad":
        import anndata

        return from_anndata(anndata.read_h5ad(path), layer=layer)
    if path.suffix == ".h5":
        return _read_10x_h5(path)
    if path.name.endswith((".csv", ".csv.gz")):
        with open(path, "rb") as f:
            gzipped = f.read(2) == b"\x1f\x8b"
        df = pd.read_csv(path, index_col=0, compression="gzip" if gzipped else None)
        return Counts(
            sp.csc_matrix(df.to_numpy(np.float64)),
            df.index.to_numpy(object),
            df.columns.to_numpy(object),
        )
    raise ValueError(f"{path}: unsupported RNA matrix format")


def from_anndata(adata, *, layer: str | None = None) -> Counts:
    """RNA counts of a cells-by-genes AnnData object; ``layer`` holds raw counts if not ``X``."""
    x = adata.X if layer is None else adata.layers[layer]
    names = adata.var_names.to_numpy(object)
    ids = None
    if "gene_ids" in adata.var:
        ids = adata.var["gene_ids"].to_numpy(object)
    elif all(str(n).startswith("ENS") for n in names):
        ids = names
    return Counts(
        sp.csc_matrix(x.T, dtype=np.float64), names, adata.obs_names.to_numpy(object), ids
    )


def log_normalize(counts: sp.csc_matrix, scale: float = 10_000) -> sp.csc_matrix:
    """``log1p(x / cell total * scale)``, as Seurat's ``NormalizeData``."""
    counts = sp.csc_matrix(counts, dtype=np.float64)
    totals = np.asarray(counts.sum(axis=0)).ravel()
    data = _log_norm(counts.data, counts.indptr, totals, float(scale))
    return sp.csc_matrix((data, counts.indices.copy(), counts.indptr.copy()), shape=counts.shape)


def metrics(counts: sp.csc_matrix, normalized: sp.csc_matrix, genes) -> pd.DataFrame:
    """Mean log-normalized expression, fraction of cells detected and pseudobulk TPM per gene."""
    n_cells = counts.shape[1]
    row_sums = _row_sums(counts.data, counts.indices, counts.shape[0])
    detected = np.bincount(counts.indices[counts.data > 0], minlength=counts.shape[0])
    return pd.DataFrame(
        {
            "rna_mean_log_norm": _row_sums(normalized.data, normalized.indices, counts.shape[0])
            / n_cells,
            "rna_pct_cells": detected / n_cells,
            "rna_tpm": row_sums / counts.data.sum() * 10**6,
        },
        index=pd.Index(genes, name="gene"),
    )


def gene_ids(counts: Counts, genes: pd.DataFrame, names: pd.DataFrame | None = None) -> np.ndarray:
    """Ensembl ID in ``genes`` of each row of ``counts``; None for rows without one.

    Rows are matched by their Ensembl IDs (version removed) when the matrix has them. Otherwise
    gene names are mapped through ``names`` (``gene_name`` and ``gene_id`` of the RNA
    matrix's annotation, see :func:`gene_names`), keeping IDs that have a single name there; a name
    with several such IDs takes the first in ``genes`` order.
    """
    known = pd.Index(genes["gene_id"])
    if counts.gene_ids is not None:
        ids = pd.Series(counts.gene_ids, dtype=object).str.replace(r"\.\d+$", "", regex=True)
        return np.where(known.get_indexer(ids) >= 0, ids.to_numpy(object), None)
    names = gene_names() if names is None else names
    ref = names[names["gene_id"].isin(known)]
    ref = ref[ref.groupby("gene_id")["gene_id"].transform("size") == 1]
    ref = ref.iloc[np.argsort(known.get_indexer(ref["gene_id"]), kind="stable")]
    ref = ref.drop_duplicates("gene_name")
    key = pd.Series(ref["gene_id"].to_numpy(object), index=ref["gene_name"].to_numpy(object))
    return key.reindex(counts.genes).to_numpy(object)


def gene_names(gtf: PathLike | None = None) -> pd.DataFrame:
    """Gene names and Ensembl IDs (without version) of a GTF; default: GENCODE v43 (reference directory)."""
    if gtf is None:
        from sce2g import reference

        return pd.read_csv(reference.load().gene_names, sep="\t")
    return _gtf_genes(gtf)


def _gtf_genes(gtf: PathLike) -> pd.DataFrame:
    table = pd.read_csv(
        gtf, sep="\t", comment="#", header=None, usecols=[2, 8], names=["type", "attributes"],
        dtype=str,
    )  # fmt: skip
    attributes = table.loc[table["type"] == "gene", "attributes"]
    ref = pd.DataFrame(
        {
            "gene_name": attributes.str.extract(r'(?:^|\s)gene_name "?([^";\s]*)', expand=False),
            "gene_id": attributes.str.extract(r'(?:^|\s)gene_id "?([^";\s]*)', expand=False),
        }
    )
    ref["gene_id"] = ref["gene_id"].str.replace(r"\.\d+$", "", regex=True)
    return ref.drop_duplicates(ignore_index=True)


def _read_10x_dir(path: Path) -> Counts:
    import scipy.io

    def first(*names):
        return next(path / n for n in names if (path / n).exists())

    matrix = scipy.io.mmread(first("matrix.mtx.gz", "matrix.mtx")).tocsc()
    genes = pd.read_csv(
        first("features.tsv.gz", "genes.tsv.gz", "features.tsv", "genes.tsv"), sep="\t", header=None
    )
    cells = pd.read_csv(first("barcodes.tsv.gz", "barcodes.tsv"), sep="\t", header=None)
    if genes.shape[1] > 2:
        keep = (genes[2] == "Gene Expression").to_numpy()
        matrix, genes = matrix[keep], genes[keep]
    names = genes[1 if genes.shape[1] > 1 else 0].to_numpy(object)
    ids = genes[0].to_numpy(object) if genes.shape[1] > 1 else None
    return Counts(matrix.astype(np.float64), names, cells[0].to_numpy(object), ids)


def _read_10x_h5(path: Path) -> Counts:
    import h5py

    with h5py.File(path, "r") as f:
        g = f["matrix"]
        shape = tuple(g["shape"][:])
        matrix = sp.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=shape)
        features = g["features"]
        names = features["name"][:] if "name" in features else features["id"][:]
        ids = features["id"][:]
        cells = g["barcodes"][:]
        if "feature_type" in features:
            keep = features["feature_type"][:] == b"Gene Expression"
            matrix, names, ids = matrix[keep], names[keep], ids[keep]
    decode = np.vectorize(lambda b: b.decode())
    return Counts(
        matrix.astype(np.float64), decode(names).astype(object), decode(cells).astype(object),
        decode(ids).astype(object),
    )  # fmt: skip


@njit(cache=True)
def _log_norm(data, indptr, totals, scale):
    out = np.empty_like(data)
    for j in range(len(indptr) - 1):
        for k in range(indptr[j], indptr[j + 1]):
            out[k] = np.log1p(data[k] / totals[j] * scale)
    return out


@njit(cache=True)
def _row_sums(data, indices, n_rows):
    """Row sums of a CSC matrix, adding the columns in order."""
    out = np.zeros(n_rows)
    for k in range(len(data)):
        out[indices[k]] += data[k]
    return out
