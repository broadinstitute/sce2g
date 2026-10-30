"""Enhancer and promoter activity."""

from __future__ import annotations

import itertools
import operator
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from sce2g.abc import _intervals, io
from sce2g.abc import signal as _signal

ACCESSIBILITY = ("DHS", "ATAC")
NORMALIZED = {a: f"element_{a.lower()}_normalized" for a in ("DHS", "ATAC", "H3K27ac")}
QNORM_METHODS = ("rank", "quantile")
MEASURES = ("reads", "density")
Signals = Mapping[str, Sequence[_signal.Source]]


def load_signals(
    paths: Mapping[str, Sequence[io.PathLike]], cache: dict[str, _signal.Source] | None = None
) -> dict[str, list[_signal.Source]]:
    """Load signal files per assay, ordered H3K27ac, ATAC, DHS, then other assays.

    ``cache`` holds sources already loaded, see :func:`sce2g.abc.signal.load_all`.
    """
    order = ["H3K27ac", "ATAC", "DHS"]
    ordered = {a: paths[a] for a in order if paths.get(a)}
    ordered.update({a: f for a, f in paths.items() if a not in order and f})
    return _signal.load_all(ordered, cache)


def quantify(
    regions: pd.DataFrame, signals: Signals, entity: str, *, midpoints: bool = False
) -> pd.DataFrame:
    """Add reads, RPM, RPKM and RPM and RPKM quantiles per assay, as ``<entity>_<assay>_<measure>``.

    Reads are summed over the files of an assay, RPM and RPKM averaged. Regions without reads
    have quantile 0. With ``midpoints``, each read counts in the region holding its midpoint
    (sources built with midpoints).
    """
    out = regions.copy()
    n = float(len(out))
    length = (out["end"] - out["start"]).astype(float).to_numpy()
    for assay, sources in signals.items():
        prefix = f"{entity}_{assay.lower()}"
        reads, rpm, rpkm = 0, 0.0, 0.0
        for source in sources:
            counts = _signal.count(source, out, midpoints=midpoints)
            reads = reads + counts
            rpm_file = 1e6 * counts / float(source.total)
            rpm = rpm + rpm_file
            rpkm = rpkm + 1e3 * rpm_file / length
        out[f"{prefix}_reads"] = reads
        out[f"{prefix}_rpm"] = rpm / len(sources)
        out[f"{prefix}_rpm_quantile"] = _zero_without_signal(_rank(rpm) / n, reads)
        out[f"{prefix}_rpkm"] = rpkm / len(sources)
        out[f"{prefix}_rpkm_quantile"] = _zero_without_signal(_rank(rpkm) / n, reads)
    return out


def prepare_genes(genes: pd.DataFrame, chrom_sizes: Mapping[str, int]) -> pd.DataFrame:
    """Keep genes inside ``chrom_sizes``, sort them and add the TSS.

    Genes are identified by ``gene_id`` (Ensembl, version removed), which must be unique;
    ``gene_name`` is the symbol. The TSS is ``start`` on + strand, ``end`` on -.
    """
    genes = genes[_intervals.in_bounds(genes, chrom_sizes)]
    genes = _intervals.sort(genes, chrom_sizes).drop_duplicates(ignore_index=True)
    genes["gene_id"] = genes["gene_id"].astype(str).str.replace(r"\.\d+$", "", regex=True)
    genes["gene_tss"] = genes["start"].where(genes["strand"] != "-", genes["end"])
    duplicated = genes["gene_id"][genes["gene_id"].duplicated()]
    if len(duplicated):
        raise ValueError(f"gene Ensembl IDs are not unique, e.g. {duplicated.iloc[0]!r}")
    return genes


def tss_windows(genes: pd.DataFrame, width: int, chrom_sizes: Mapping[str, int]) -> pd.DataFrame:
    """``gene_tss ± width`` around each gene, clipped to the chromosome."""
    windows = genes[["chr", "gene_tss", "gene_tss", "gene_name", "strand"]].copy()
    windows.columns = ["chr", "start", "end", "gene_name", "strand"]
    return _intervals.slop(windows, width, chrom_sizes)


def genes(
    genes: pd.DataFrame,
    signals: Signals,
    chrom_sizes: Mapping[str, int],
    *,
    accessibility: str,
    expression: Sequence[pd.Series] | None = None,
    ubiquitous: Sequence[str] | None = None,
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
        not in a table, gene name; their mean is stored in ``gene_expression``.
    ubiquitous
        Ensembl IDs or names of ubiquitously expressed genes, flagged in ``gene_is_ubiquitous``.
    tss_slop
        Promoter half-width in bp.
    """
    _check_accessibility(accessibility, signals)
    out = genes.drop(columns="score", errors="ignore")
    if expression:
        values = pd.DataFrame([_by_gene(out, table) for table in expression]).mean()
        out["gene_expression"] = values.to_numpy()
        out["gene_expression_quantile"] = out["gene_expression"].rank(
            method="average", na_option="top", ascending=True, pct=True
        )
    else:
        out["gene_expression"] = np.nan
    if ubiquitous is not None:
        listed = set(ubiquitous)
        out["gene_is_ubiquitous"] = out["gene_id"].isin(listed) | (
            ~out["gene_id"].isin(listed) & out["gene_name"].isin(listed)
        )
    body = quantify(out, signals, "gene")
    windows = tss_windows(out, tss_slop, chrom_sizes)
    promoter = quantify(windows, signals, "promoter").drop(columns=windows.columns)
    out = pd.concat([body, promoter.set_axis(body.index)], axis=1)
    quantile = 0.0001 + out[f"promoter_{accessibility.lower()}_rpkm_quantile"]
    if "promoter_h3k27ac_rpkm_quantile" in out:
        quantile = (0.0001 + out["promoter_h3k27ac_rpkm_quantile"]) * quantile
    rank = quantile.rank(method="average", na_option="top", ascending=True, pct=True)
    reads = out[f"promoter_{accessibility.lower()}_reads"]
    if "promoter_h3k27ac_reads" in out:
        reads = reads * out["promoter_h3k27ac_reads"]
    out["promoter_activity_quantile"] = _zero_without_signal(rank.to_numpy(), reads)
    return out


def enhancers(
    regions: pd.DataFrame,
    signals: Signals,
    genes: pd.DataFrame,
    chrom_sizes: Mapping[str, int],
    *,
    accessibility: str,
    qnorm: pd.DataFrame | io.PathLike | None = None,
    tss_slop: int = 500,
    qnorm_method: str | None = "rank",
    accessibility_measure: str = "reads",
    midpoints: bool = False,
    fragments: _signal.Fragments | None = None,
) -> pd.DataFrame:
    """Candidate elements with signal, class, normalized signal and activity.

    Parameters
    ----------
    regions
        Candidate regions from :func:`sce2g.abc.regions.candidates`.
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
    tss_slop
        Elements within this distance of a TSS are promoters.
    qnorm_method
        ``"rank"`` or ``"quantile"``, see :func:`normalize`.
    accessibility_measure
        Accessibility signal that is normalized: ``"reads"`` (the RPM) or ``"density"``, the
        cut-site density of ``fragments`` (:func:`sce2g.abc.signal.density`), added as
        ``element_<accessibility>_density``.
    midpoints
        Count each read in the element holding its midpoint, for book-ended elements (sources
        built with midpoints).
    fragments
        Fragments of the accessibility signal, for the density.
    """
    _check_accessibility(accessibility, signals)
    regions = regions[["chr", "start", "end"]].reset_index(drop=True)
    out = quantify(regions, signals, "element", midpoints=midpoints)
    if accessibility_measure == "density":
        if fragments is None:
            raise ValueError("accessibility_measure='density' needs the fragments")
        out[f"element_{accessibility.lower()}_density"] = _signal.density(fragments, out)
    out = classify(out, genes, chrom_sizes, tss_slop=tss_slop)
    out = normalize(out, qnorm, method=qnorm_method, accessibility_measure=accessibility_measure)
    return add_activity(out, accessibility)


def classify(
    elements: pd.DataFrame,
    genes: pd.DataFrame,
    chrom_sizes: Mapping[str, int],
    *,
    tss_slop: int = 500,
) -> pd.DataFrame:
    """Label elements as promoter (near a TSS), genic (in a gene body) or intergenic.

    ``overlapping_promoters`` and ``overlapping_genes`` list the IDs of the genes whose promoter or
    body overlaps the element.
    """
    out = elements.copy()
    promoter = _overlapping_genes(out, tss_windows(genes, tss_slop, chrom_sizes), genes)
    genic = _overlapping_genes(out, genes, genes)
    cls = np.where(promoter != "", "promoter", np.where(genic != "", "genic", "intergenic"))
    out["element_class"] = cls
    out["overlapping_promoters"] = promoter
    out["overlapping_genes"] = genic
    out["element_id"] = (
        out["element_class"]
        + "|"
        + out["chr"]
        + ":"
        + out["start"].astype(str)
        + "-"
        + out["end"].astype(str)
    )
    return out


def normalize(
    elements: pd.DataFrame,
    reference: pd.DataFrame | io.PathLike | None,
    *,
    method: str | None = "rank",
    accessibility_measure: str = "reads",
) -> pd.DataFrame:
    """Quantile-normalize assay signals to a reference, separately for promoters and the rest.

    Adds ``element_<assay>_normalized`` from ``element_<assay>_rpm``, or for DHS and ATAC from
    ``element_<assay>_density`` with ``accessibility_measure="density"``; without a reference it
    equals that signal. Elements without reads get 0. ``method="rank"`` matches each element's
    rank to the reference ``rank``, ``"quantile"`` its quantile within the class to the
    reference ``quantile``. The reference has ``element_class`` (``promoter``,
    ``nonpromoter``), ``rank``, ``quantile`` and ``<assay>_rpm`` columns; ATAC uses ``dhs_rpm``
    when it has no ``atac_rpm``.
    """
    if accessibility_measure not in MEASURES:
        raise ValueError(f"accessibility_measure must be one of {MEASURES}")
    out = elements.copy()
    assays = [a for a in NORMALIZED if f"element_{a.lower()}_rpm" in out]
    measure = "density" if accessibility_measure == "density" else "rpm"
    signal = {a: f"element_{a.lower()}_{measure if a in ACCESSIBILITY else 'rpm'}" for a in assays}
    if reference is None:
        for assay in assays:
            rpm = out[f"element_{assay.lower()}_rpm"]
            out[NORMALIZED[assay]] = _zero_without_signal(out[signal[assay]].to_numpy(), rpm)
        return out
    if method not in QNORM_METHODS:
        raise ValueError(f"the qnorm method must be one of {QNORM_METHODS}, not {method!r}")
    if not isinstance(reference, pd.DataFrame):
        reference = pd.read_csv(reference, sep="\t")
    reference = reference.copy()
    if "element_class" not in reference:
        raise ValueError(
            "the qnorm reference needs element_class, rank and <assay>_rpm columns; "
            "convert a legacy reference with sce2g.legacy.convert_table(source, target, 'qnorm')"
        )
    if method not in reference:
        raise ValueError(f"the qnorm method {method!r} needs a {method!r} column in the reference")
    is_promoter = (out["element_class"] == "promoter").to_numpy()
    for assay in assays:
        col = f"{assay.lower()}_rpm"
        if col not in reference and assay == "ATAC":
            reference[col] = reference["dhs_rpm"]
        for group, rows in (("promoter", is_promoter), ("nonpromoter", ~is_promoter)):
            ref = reference[reference["element_class"] == group]
            n = int(rows.sum())
            rpm = out.loc[rows, f"element_{assay.lower()}_rpm"]
            quantile = _rank(out.loc[rows, signal[assay]]) / n
            at = (1 - quantile) * n if method == "rank" else quantile
            values = _interp_extrapolate(ref[method].to_numpy(float), ref[col].to_numpy(float), at)
            out.loc[rows, NORMALIZED[assay]] = _zero_without_signal(np.clip(values, 0, None), rpm)
    return out


def add_activity(elements: pd.DataFrame, accessibility: str) -> pd.DataFrame:
    """Activity: geometric mean of normalized accessibility and H3K27ac, or accessibility alone."""
    out = elements.copy()
    access = NORMALIZED[accessibility]
    if "element_h3k27ac_rpm" in out:
        out["element_activity"] = np.sqrt(out["element_h3k27ac_normalized"] * out[access])
    else:
        out["element_activity"] = out[access]
    return out


def expressed(
    genes: pd.DataFrame,
    *,
    expression_cutoff: float = 1.0,
    activity_quantile_cutoff: float = 0.3,
) -> pd.Series:
    """Genes with expression ≥ cutoff, or without expression and an active promoter."""
    expr = genes["gene_expression"].astype(float)
    return (expr >= expression_cutoff) | (
        expr.isna() & (genes["promoter_activity_quantile"] >= activity_quantile_cutoff)
    )


def read_expression_tables(paths: Sequence[io.PathLike]) -> list[pd.Series]:
    """Read expression tables."""
    return [io.read_expression(p) for p in paths]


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
    values = genes["gene_id"].map(by_id).astype(float)
    missing = values.isna() & ~genes["gene_id"].isin(by_id.index)
    values[missing] = genes.loc[missing, "gene_name"].map(table).astype(float)
    return values.to_numpy()


def _zero_without_signal(values: np.ndarray, signal) -> np.ndarray:
    """``values``, 0 where ``signal`` is 0 (no reads)."""
    return np.where(np.asarray(signal) == 0, 0.0, values)


def _rank(values) -> np.ndarray:
    return pd.Series(np.asarray(values, dtype=float)).rank().to_numpy()


def _overlapping_genes(elements: pd.DataFrame, features: pd.DataFrame, genes: pd.DataFrame):
    """Sorted, comma-separated gene IDs of the features overlapping each element."""
    ie, ig = _intervals.overlap_pairs(elements, features)
    pairs = sorted(set(zip(ie.tolist(), genes["gene_id"].to_numpy()[ig].tolist(), strict=True)))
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
