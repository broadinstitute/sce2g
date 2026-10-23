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
    """A genes by cells count matrix (CSC) with gene and cell names."""

    matrix: sp.csc_matrix
    genes: np.ndarray
    cells: np.ndarray

    def cells_subset(self, cells) -> Counts:
        """The columns of ``cells``, in that order."""
        index = pd.Index(self.cells).get_indexer(cells)
        if (index < 0).any():
            raise KeyError("cells missing from the RNA matrix")
        return Counts(self.matrix[:, index].tocsc(), self.genes, np.asarray(cells, dtype=object))


def read_counts(source, *, layer: str | None = None) -> Counts:
    """RNA counts from an AnnData object (e.g. from scanpy) or a file.

    Files can be ``.h5ad``, 10x ``.h5``, a 10x matrix directory or ``.csv.gz`` (genes as rows,
    names in the first column, cells as columns). For AnnData, ``layer`` selects the raw counts
    (default: ``X``).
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
    if path.name.endswith(".csv.gz"):
        df = pd.read_csv(path, index_col=0)
        return Counts(
            sp.csc_matrix(df.to_numpy(np.float64)),
            df.index.to_numpy(object),
            df.columns.to_numpy(object),
        )
    raise ValueError(f"{path}: unsupported RNA matrix format")


def from_anndata(adata, *, layer: str | None = None) -> Counts:
    """RNA counts of a cells-by-genes AnnData object; ``layer`` holds raw counts if not ``X``."""
    x = adata.X if layer is None else adata.layers[layer]
    return Counts(
        sp.csc_matrix(x.T, dtype=np.float64),
        adata.var_names.to_numpy(object),
        adata.obs_names.to_numpy(object),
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
            "mean_log_normalized_rna": _row_sums(
                normalized.data, normalized.indices, counts.shape[0]
            )
            / n_cells,
            "RnaDetectedPercent": detected / n_cells,
            "RnaPseudobulkTPM": row_sums / counts.data.sum() * 10**6,
        },
        index=pd.Index(genes, name="gene"),
    )


def gene_key(names: pd.DataFrame, genes: pd.DataFrame) -> dict[str, str]:
    """Map RNA gene names to the names of ``genes`` through Ensembl IDs shared one to one.

    ``names`` has the ``gene_ref_name`` and ``Ensembl_ID`` of the RNA matrix's annotation (see
    :func:`gene_names`).
    """
    abc = genes[["name", "Ensembl_ID"]].merge(names, on="Ensembl_ID", how="left")
    abc = abc[abc["gene_ref_name"].notna()]
    abc = abc[abc.groupby("Ensembl_ID")["Ensembl_ID"].transform("size") == 1]
    key = {}
    for ref_name, name in zip(abc["gene_ref_name"], abc["name"], strict=True):
        key.setdefault(ref_name, name)
    return key


def gene_names(gtf: PathLike | None = None) -> pd.DataFrame:
    """Gene names and Ensembl IDs (without version) of a GTF; default: GENCODE v43, packaged."""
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
            "gene_ref_name": attributes.str.extract(
                r'(?:^|\s)gene_name "?([^";\s]*)', expand=False
            ),
            "Ensembl_ID": attributes.str.extract(r'(?:^|\s)gene_id "?([^";\s]*)', expand=False),
        }
    )
    ref["Ensembl_ID"] = ref["Ensembl_ID"].str.replace(r"\.\d+$", "", regex=True)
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
    return Counts(matrix.astype(np.float64), genes[0].to_numpy(object), cells[0].to_numpy(object))


def _read_10x_h5(path: Path) -> Counts:
    import h5py

    with h5py.File(path, "r") as f:
        g = f["matrix"]
        shape = tuple(g["shape"][:])
        matrix = sp.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=shape)
        features = g["features"]
        names = features["name"][:] if "name" in features else features["id"][:]
        cells = g["barcodes"][:]
    decode = np.vectorize(lambda b: b.decode())
    return Counts(
        matrix.astype(np.float64), decode(names).astype(object), decode(cells).astype(object)
    )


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
