"""Enhancer and promoter activity."""

from __future__ import annotations

import itertools
import operator
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from abcmodel import _intervals, io
from abcmodel import signal as _signal

ACCESSIBILITY = ("DHS", "ATAC")
NORMALIZED = {"DHS": "normalized_dhs", "ATAC": "normalized_atac", "H3K27ac": "normalized_h3K27ac"}
Signals = Mapping[str, Sequence[_signal.Source]]


def load_signals(
    paths: Mapping[str, Sequence[io.PathLike]], cache: dict[str, _signal.Source] | None = None
) -> dict[str, list[_signal.Source]]:
    """Load signal files per assay, ordered H3K27ac, ATAC, DHS, then other assays.

    ``cache`` holds sources already loaded, see :func:`abcmodel.signal.load_all`.
    """
    order = ["H3K27ac", "ATAC", "DHS"]
    ordered = {a: paths[a] for a in order if paths.get(a)}
    ordered.update({a: f for a, f in paths.items() if a not in order and f})
    return _signal.load_all(ordered, cache)


def quantify(regions: pd.DataFrame, signals: Signals) -> pd.DataFrame:
    """Add read counts, RPM, RPKM and their quantiles per file and per assay.

    Columns are named ``<assay>.<file>.<measure>`` and ``<assay>.<measure>``; assay values are
    means over files.
    """
    out = regions.copy()
    n = float(len(out))
    length = (out["end"] - out["start"]).astype(float).to_numpy()
    for assay, sources in signals.items():
        rpm_cols, rpkm_cols = [], []
        for source in sources:
            prefix = f"{assay}.{source.name}"
            counts = _signal.count(source, out)
            rpm = 1e6 * counts / float(source.total)
            rpkm = 1e3 * rpm / length
            out[f"{prefix}.readCount"] = counts
            out[f"{prefix}.RPM"] = rpm
            out[f"{prefix}.readCount.quantile"] = _rank(counts) / n
            out[f"{prefix}.RPM.quantile"] = _rank(rpm) / n
            out[f"{prefix}.RPKM"] = rpkm
            out[f"{prefix}.RPKM.quantile"] = _rank(rpkm) / n
            rpm_cols.append(f"{prefix}.RPM")
            rpkm_cols.append(f"{prefix}.RPKM")
        out[f"{assay}.RPM"] = _row_mean(out, rpm_cols)
        out[f"{assay}.RPM.quantile"] = _rank(out[f"{assay}.RPM"]) / n
        out[f"{assay}.RPKM"] = _row_mean(out, rpkm_cols)
        out[f"{assay}.RPKM.quantile"] = _rank(out[f"{assay}.RPKM"]) / n
    return out


def prepare_genes(
    genes: pd.DataFrame,
    chrom_sizes: Mapping[str, int],
    *,
    name_fields: Sequence[str] = ("symbol",),
    primary: str = "symbol",
) -> pd.DataFrame:
    """Keep genes inside ``chrom_sizes``, sort them, split names and add the TSS.

    The ``name`` column holds ``;``-separated identifiers named by ``name_fields``; ``primary``
    becomes the gene name. Genes are identified by ``Ensembl_ID`` (version removed), which must
    be unique. The TSS is ``start`` on + strand, ``end`` on -.
    """
    if primary not in name_fields:
        raise ValueError(f"primary identifier {primary!r} is not in {list(name_fields)}")
    genes = genes[_intervals.in_bounds(genes, chrom_sizes)]
    genes = _intervals.sort(genes, chrom_sizes).drop_duplicates(ignore_index=True)
    names = genes["name"].astype(str).str.split(";", expand=True)
    if names.shape[1] != len(name_fields):
        raise ValueError(f"gene names have {names.shape[1]} fields, expected {len(name_fields)}")
    names.columns = list(name_fields)
    genes = pd.concat([genes, names], axis=1)
    genes["name"] = genes[primary]
    genes["Ensembl_ID"] = genes["Ensembl_ID"].astype(str).str.replace(r"\.\d+$", "", regex=True)
    genes["tss"] = genes["start"].where(genes["strand"] != "-", genes["end"])
    duplicated = genes["Ensembl_ID"][genes["Ensembl_ID"].duplicated()]
    if len(duplicated):
        raise ValueError(f"gene Ensembl IDs are not unique, e.g. {duplicated.iloc[0]!r}")
    return genes


def tss_windows(genes: pd.DataFrame, width: int, chrom_sizes: Mapping[str, int]) -> pd.DataFrame:
    """``tss ± width`` around each gene, clipped to the chromosome."""
    windows = genes[["chr", "tss", "tss", "name", "score", "strand"]].copy()
    windows.columns = ["chr", "start", "end", "name", "score", "strand"]
    return _intervals.slop(windows, width, chrom_sizes)


def genes(
    genes: pd.DataFrame,
    signals: Signals,
    chrom_sizes: Mapping[str, int],
    *,
    accessibility: str,
    expression: Sequence[pd.Series] | None = None,
    ubiquitous: Sequence[str] | None = None,
    cell_type: str | None = None,
    tss_slop: int = 500,
) -> pd.DataFrame:
    """Gene table with gene-body and promoter signal and the promoter activity quantile.

    Parameters
    ----------
    genes
        Gene table from :func:`prepare_genes`.
    signals
        Loaded signal sources per assay, see :func:`load_signals`.
    chrom_sizes
        Chromosome sizes.
    accessibility
        ``"DHS"`` or ``"ATAC"``.
    expression
        Expression tables indexed by Ensembl ID (version removed) or, for genes whose ID is
        not in a table, gene name; their mean is stored in ``Expression``.
    ubiquitous
        Ensembl IDs or names of ubiquitously expressed genes, flagged in ``is_ue``.
    cell_type
        Value of the ``cellType`` column.
    tss_slop
        Promoter half-width in bp.
    """
    _check_accessibility(accessibility, signals)
    out = genes.copy()
    if expression:
        cols = []
        for i, table in enumerate(expression):
            col = f"{table.name or f'expression{i}'}.Expression"
            out[col] = _by_gene(out, table)
            cols.append(col)
        out["Expression"] = out[cols].mean(axis=1)
        out["Expression.quantile"] = out["Expression"].rank(
            method="average", na_option="top", ascending=True, pct=True
        )
    else:
        out["Expression"] = np.nan
    if ubiquitous is not None:
        listed = set(ubiquitous)
        out["is_ue"] = out["Ensembl_ID"].isin(listed) | (
            ~out["Ensembl_ID"].isin(listed) & out["name"].isin(listed)
        )
    out["cellType"] = cell_type
    body = quantify(out, signals)
    promoter = quantify(tss_windows(out, tss_slop, chrom_sizes), signals)
    new = [
        c for c in promoter.columns if c not in ("chr", "start", "end", "name", "score", "strand")
    ]
    promoter = promoter[new].rename(columns=lambda c: f"{c}.TSS1Kb")
    out = pd.concat([body, promoter.set_axis(body.index)], axis=1)
    quantile = 0.0001 + out[f"{accessibility}.RPKM.quantile.TSS1Kb"]
    if "H3K27ac.RPKM.quantile.TSS1Kb" in out:
        quantile = (0.0001 + out["H3K27ac.RPKM.quantile.TSS1Kb"]) * quantile
    out["PromoterActivityQuantile"] = quantile.rank(
        method="average", na_option="top", ascending=True, pct=True
    )
    return out


def enhancers(
    regions: pd.DataFrame,
    signals: Signals,
    genes: pd.DataFrame,
    chrom_sizes: Mapping[str, int],
    *,
    accessibility: str,
    qnorm: pd.DataFrame | io.PathLike | None = None,
    cell_type: str | None = None,
    tss_slop: int = 500,
) -> pd.DataFrame:
    """Candidate elements with signal, class, normalized signal and activity.

    Parameters
    ----------
    regions
        Candidate regions from :func:`abcmodel.regions.candidates`.
    signals
        Loaded signal sources per assay, see :func:`load_signals`.
    genes
        Gene table from :func:`prepare_genes`, used to classify elements.
    chrom_sizes
        Chromosome sizes.
    accessibility
        ``"DHS"`` or ``"ATAC"``.
    qnorm
        Quantile-normalization reference; without it the normalized signal is the RPM.
    cell_type
        Value of the ``cellType`` column.
    tss_slop
        Elements within this distance of a TSS are promoters.
    """
    _check_accessibility(accessibility, signals)
    out = quantify(regions[["chr", "start", "end"]].reset_index(drop=True), signals)
    if cell_type is not None:
        out["cellType"] = cell_type
    out = classify(out, genes, chrom_sizes, tss_slop=tss_slop)
    out = normalize(out, qnorm)
    return add_activity(out, accessibility)


def classify(
    elements: pd.DataFrame,
    genes: pd.DataFrame,
    chrom_sizes: Mapping[str, int],
    *,
    tss_slop: int = 500,
) -> pd.DataFrame:
    """Label elements as promoter (near a TSS), genic (in a gene body) or intergenic."""
    out = elements.copy()
    promoter = _overlapping_symbols(out, tss_windows(genes, tss_slop, chrom_sizes), genes)
    genic = _overlapping_symbols(out, genes, genes)
    cls = np.where(promoter != "", "promoter", np.where(genic != "", "genic", "intergenic"))
    out["class"] = cls
    out["isPromoterElement"] = cls == "promoter"
    out["isGenicElement"] = cls == "genic"
    out["isIntergenicElement"] = cls == "intergenic"
    out["promoterSymbol"] = promoter
    out["genicSymbol"] = genic
    out["name"] = (
        out["class"]
        + "|"
        + out["chr"]
        + ":"
        + out["start"].astype(str)
        + "-"
        + out["end"].astype(str)
    )
    return out


def normalize(elements: pd.DataFrame, reference: pd.DataFrame | io.PathLike | None) -> pd.DataFrame:
    """Quantile-normalize assay RPMs to a reference, separately for promoters and the rest.

    Adds ``normalized_<assay>``; without a reference it equals the RPM.
    """
    out = elements.copy()
    assays = [a for a in NORMALIZED if f"{a}.RPM" in out]
    if reference is None:
        for assay in assays:
            out[NORMALIZED[assay]] = out[f"{assay}.RPM"]
        return out
    if not isinstance(reference, pd.DataFrame):
        reference = pd.read_csv(reference, sep="\t")
    reference = reference.copy()
    is_promoter = out["class"].isin(["promoter", "tss"]).to_numpy()
    for assay in assays:
        col = f"{assay}.RPM"
        if col not in reference and assay == "ATAC":
            reference[col] = reference["DHS.RPM"]
        for group, rows in (("promoter", is_promoter), ("nonpromoter", ~is_promoter)):
            ref = reference[reference["enh_class"] == group]
            n = int(rows.sum())
            quantile = _rank(out.loc[rows, col]) / n
            out.loc[rows, f"{col}{group}.quantile"] = quantile
            values = _interp_extrapolate(
                ref["rank"].to_numpy(float), ref[col].to_numpy(float), (1 - quantile) * n
            )
            out.loc[rows, NORMALIZED[assay]] = np.clip(values, 0, None)
    return out


def add_activity(elements: pd.DataFrame, accessibility: str) -> pd.DataFrame:
    """Activity: geometric mean of normalized accessibility and H3K27ac, or accessibility alone."""
    out = elements.copy()
    access = NORMALIZED[accessibility]
    if "H3K27ac.RPM" in out:
        out["activity_base"] = np.sqrt(out["normalized_h3K27ac"] * out[access])
        out["activity_base_no_qnorm"] = np.sqrt(out["H3K27ac.RPM"] * out[f"{accessibility}.RPM"])
    else:
        out["activity_base"] = out[access]
        out["activity_base_no_qnorm"] = out[f"{accessibility}.RPM"]
    return out


def expressed(
    genes: pd.DataFrame,
    *,
    expression_cutoff: float = 1.0,
    activity_quantile_cutoff: float = 0.3,
) -> pd.Series:
    """Genes with expression ≥ cutoff, or without expression and an active promoter."""
    expr = genes["Expression"].astype(float)
    return (expr >= expression_cutoff) | (
        expr.isna() & (genes["PromoterActivityQuantile"] >= activity_quantile_cutoff)
    )


def read_expression_tables(paths: Sequence[io.PathLike]) -> list[pd.Series]:
    """Read expression tables, named after their files."""
    return [io.read_expression(p).rename(Path(p).name) for p in paths]


def _check_accessibility(accessibility: str, signals: Signals) -> None:
    if accessibility not in ACCESSIBILITY:
        raise ValueError(f"accessibility must be one of {ACCESSIBILITY}, not {accessibility!r}")
    if accessibility not in signals:
        raise ValueError(f"no {accessibility} signal provided")


def _by_gene(genes: pd.DataFrame, table: pd.Series) -> np.ndarray:
    """Values of ``table`` for each gene: by Ensembl ID, else by name."""
    index = table.index.astype(str).str.replace(r"\.\d+$", "", regex=True)
    by_id = pd.Series(table.to_numpy(), index=index)
    by_id = by_id[~by_id.index.duplicated()]
    values = genes["Ensembl_ID"].map(by_id).astype(float)
    missing = values.isna() & ~genes["Ensembl_ID"].isin(by_id.index)
    values[missing] = genes.loc[missing, "symbol"].map(table).astype(float)
    return values.to_numpy()


def _rank(values) -> np.ndarray:
    return pd.Series(np.asarray(values, dtype=float)).rank().to_numpy()


def _row_mean(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    total = df[cols[0]].to_numpy(float)
    for col in cols[1:]:
        total = total + df[col].to_numpy(float)
    return total / len(cols)


def _overlapping_symbols(elements: pd.DataFrame, features: pd.DataFrame, genes: pd.DataFrame):
    """Sorted, comma-separated symbols of the features overlapping each element."""
    ie, ig = _intervals.overlap_pairs(elements, features)
    pairs = sorted(set(zip(ie.tolist(), genes["symbol"].to_numpy()[ig].tolist(), strict=True)))
    out = np.full(len(elements), "", dtype=object)
    for element, group in itertools.groupby(pairs, key=operator.itemgetter(0)):
        out[element] = ",".join(symbol for _, symbol in group)
    return out


def _interp_extrapolate(x: np.ndarray, y: np.ndarray, xnew: np.ndarray) -> np.ndarray:
    """Linear interpolation with linear extrapolation (as ``scipy.interpolate.interp1d``)."""
    order = np.argsort(x, kind="mergesort")
    x, y = x[order], y[order]
    hi = np.clip(np.searchsorted(x, xnew), 1, len(x) - 1)
    lo = hi - 1
    slope = (y[hi] - y[lo]) / (x[hi] - x[lo])
    return slope * (xnew - x[lo]) + y[lo]
