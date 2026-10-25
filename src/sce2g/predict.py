"""scE2G predictions for one cell cluster: ABC, Kendall and ARC-E2G, features and E2G scores."""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from abcmodel import io
from abcmodel import reference as abc_reference
from abcmodel import signal as _signal

from sce2g import arc, elements, features, kendall, matrix, model, rna
from sce2g import reference as _reference

DEFAULT_MODELS = ("multiome_powerlaw_v3", "scATAC_powerlaw_v3")
EXTERNAL_AGGREGATE = {
    "mean_log_normalized_rna": "mean", "RnaPseudobulkTPM": "mean", "RnaDetectedPercent": "mean",
    "Kendall": "max", "ARC.E2G.Score": "mean",
}  # fmt: skip


@dataclass
class Result:
    """Everything computed for a cluster."""

    abc: elements.ABC
    features: pd.DataFrame
    predictions: dict[str, pd.DataFrame]
    thresholded: dict[str, pd.DataFrame]
    kendall: pd.DataFrame | None = None
    arc: pd.DataFrame | None = None
    gene_expression: pd.DataFrame | None = None
    cells: list[str] = field(default_factory=list)
    fragment_count: int = 0
    umi_count: int = 0


def cluster(
    fragments,
    *,
    rna_counts=None,
    name: str = "cluster",
    models: Sequence[str | model.Model] = DEFAULT_MODELS,
    peaks: pd.DataFrame | None = None,
    genes: pd.DataFrame | None = None,
    tss: pd.DataFrame | None = None,
    gene_classes: pd.DataFrame | None = None,
    gtf=None,
    chrom_sizes: Mapping[str, int] | None = None,
    max_cells: int = 20_000,
    rna_cells_only: bool = True,
    hic=None,
    cv: bool = False,
    tss_anchor: str = "midpoint",
    score_column: str = "E2G.Score.qnorm",
    workdir=None,
    threads: int | None = None,
) -> Result:
    """Predict enhancer-gene links of one cluster.

    Parameters
    ----------
    fragments
        Fragment file of the cluster's cells, or :class:`abcmodel.signal.Fragments`.
    rna_counts
        RNA counts of the cluster (AnnData, :class:`sce2g.rna.Counts` or a file), for models that
        use Kendall correlations and ARC-E2G. Without them, those models are skipped.
    name
        Cluster name, used in the ``CellType`` column.
    models
        Model names from the reference directory (``sce2g models``), model directories or
        loaded models.
    peaks
        Peaks with summits; called with MACS3 when not given.
    genes, tss, gene_classes
        Gene bodies, TSS regions and gene classes; default to the reference directory (:mod:`sce2g.reference`).
    gtf
        GTF of the RNA matrix gene names, to find their Ensembl IDs when the matrix has none
        (default: the reference directory's GENCODE v43 name table).
    chrom_sizes
        Chromosome sizes (default: abc-model's hg38).
    max_cells
        At most this many cells are used for Kendall correlations, drawn as legacy scE2G does.
    rna_cells_only
        Use all cells of the RNA matrix; otherwise only those also in the fragment file.
    hic
        Hi-C contacts (:class:`abcmodel.contact.HiC`); without them contact is the powerlaw.
    cv
        Also compute held-out-chromosome scores (``E2G.Score.cv``).
    tss_anchor
        Element position that ``numTSSEnhGene`` counts from (see
        :func:`sce2g.features.num_tss_enh_gene`).
    score_column
        Score that pairs are thresholded on (legacy ``final_score_col``).
    workdir, threads
        Directory for MACS3 files and number of threads.
    """
    ref = _reference.load()
    sizes = chrom_sizes or io.read_chrom_sizes(abc_reference.load("hg38").chrom_sizes)
    genes = genes if genes is not None else io.read_genes(ref.genes)
    tss = tss if tss is not None else io.read_bed(ref.tss)
    gene_classes = (
        gene_classes if gene_classes is not None else pd.read_csv(ref.gene_classes, sep="\t")
    )
    gene_classes = features.gene_classes_by_id(gene_classes, genes)
    loaded = [m if isinstance(m, model.Model) else model.Model.load(m) for m in models]
    needs_rna = [features.uses_rna(m.features) for m in loaded]
    if rna_counts is None:
        loaded = [m for m, uses in zip(loaded, needs_rna, strict=True) if not uses]
        if not loaded:
            raise ValueError("all models need RNA counts")
    if not isinstance(fragments, elements.Fragments):
        fragments = elements.read_fragments(fragments, sizes)
    abc = elements.abc(
        fragments, name=name, genes=genes, tss=tss, chrom_sizes=sizes,
        cluster_peaks=peaks, hic=hic, workdir=workdir, threads=threads,
    )  # fmt: skip
    pred = abc.pred[abc.pred["TargetGeneIsExpressed"].astype(bool)]
    table = features.combine_feature_tables([m.feature_table for m in loaded])
    activity = features.activity_only(
        pred, table, tss_regions=tss, elements=abc.enhancers, chrom_sizes=sizes,
        gene_classes=gene_classes, tss_anchor=tss_anchor,
    )  # fmt: skip
    result = Result(abc, activity, {}, {}, fragment_count=len(fragments))
    if any(features.uses_rna(m.features) for m in loaded):
        counts = rna_counts_of(rna_counts)
        cells = list(counts.cells)
        if not rna_cells_only:
            seen = np.bincount(fragments.barcode_codes, minlength=len(fragments.barcodes)) > 0
            present = set(fragments.barcodes[seen])
            cells = [c for c in cells if c in present]
        cells = matrix.select_cells(cells, max_cells)
        pairs = kendall.pairs(abc.peaks, pred)
        unique = pairs.drop_duplicates("PeakName")[["chr", "start", "end"]]
        access = matrix.accessibility(fragments, unique, cells)
        names = rna.gene_names(gtf) if gtf is not None and counts.gene_ids is None else None
        ids = rna.gene_ids(counts, genes, names)
        used = counts.cells_subset(cells)
        result.kendall, result.gene_expression = kendall.expression_pairs(
            pairs, used, access, gene_ids=ids, threads=threads
        )
        result.umi_count = int(used.matrix.sum())
        abc_column = "ABC.Score" if hic is not None else "powerlaw.Score"
        result.arc = arc.arc_predictions(pred, result.kendall, abc_column)
        result.cells = cells
        columns = {c: c for c in EXTERNAL_AGGREGATE}
        activity = features.add_external(activity, result.arc, columns, EXTERNAL_AGGREGATE)
    result.features = features.final_features(activity, table)
    for m in loaded:
        scored = model.predict(result.features, m, cv=cv)
        result.predictions[m.name] = scored
        result.thresholded[m.name] = model.threshold(scored, m.score_threshold, score_column)
    return result


def groups(
    fragments,
    cell_groups,
    *,
    rna=None,
    fragment_groups=None,
    layer: str | None = None,
    names: Sequence[str] | None = None,
    chrom_sizes: Mapping[str, int] | None = None,
    **kwargs,
) -> Iterator[tuple[str, Result]]:
    """Predict each cell group from one fragment file, yielding ``(group, result)``.

    ``cell_groups`` maps cell barcodes to groups: a Series, or the name of an ``rna.obs`` column
    when ``rna`` is an AnnData object with the RNA counts of all groups. ABC uses the fragments
    of all cells of a group in ``fragment_groups`` (default: ``cell_groups``), which can include
    cells without RNA; Kendall correlations use the group's cells with RNA (groups without any
    run the models that need no RNA). ``names`` selects
    groups (default: all, in order of appearance). Other arguments are passed to
    :func:`cluster`.
    """
    if isinstance(cell_groups, str):
        cell_groups = rna.obs[cell_groups]
    cell_groups = pd.Series(cell_groups).astype(str)
    fragment_groups = (
        cell_groups if fragment_groups is None else pd.Series(fragment_groups).astype(str)
    )
    sizes = chrom_sizes or io.read_chrom_sizes(abc_reference.load("hg38").chrom_sizes)
    if not isinstance(fragments, elements.Fragments):
        fragments = elements.read_fragments(fragments, sizes)
    codes, labels = fragments.group_codes(fragment_groups)
    unlabeled = np.unique(fragments.barcode_codes[codes < 0]).size
    if unlabeled:
        warnings.warn(
            f"{unlabeled} barcodes of the fragment file have no group and are left "
            "out of ABC; give their groups in fragment_groups",
            stacklevel=2,
        )
    rows = dict(zip(labels, _signal._split(codes, len(labels)), strict=True))
    del codes
    if rna is not None:
        rna = rna_counts_of(rna, layer)
        rna_groups = cell_groups.reindex(rna.cells).to_numpy()
    for name in names or labels:
        counts = None
        if rna is not None and (rna_groups == name).any():
            counts = rna.cells_subset(rna.cells[rna_groups == name])
        yield (
            name,
            cluster(
                fragments.take(rows[name]), rna_counts=counts, name=name, chrom_sizes=sizes,
                **kwargs,
            ),
        )  # fmt: skip


def rna_counts_of(source, layer: str | None = None) -> rna.Counts:
    """RNA counts of an AnnData object, :class:`sce2g.rna.Counts` or a file."""
    return source if isinstance(source, rna.Counts) else rna.read_counts(source, layer=layer)
