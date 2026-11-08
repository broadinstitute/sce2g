"""scE2G predictions for one cell cluster: ABC, Kendall and ARC-E2G, features and E2G scores."""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from sce2g import background, elements, features, kendall, matrix, model, predictors, rna
from sce2g import reference as _reference
from sce2g.abc import io, regions
from sce2g.abc import signal as _signal
from sce2g.features import GENE
from sce2g.store import Store

DEFAULT_MODELS = ("multiome_powerlaw_v3", "scATAC_powerlaw_v3")


@dataclass
class Result:
    """Everything computed for a cluster."""

    abc: elements.ABC
    predictions: dict[str, pd.DataFrame]
    thresholded: dict[str, pd.DataFrame]
    genes: pd.DataFrame | None = None
    kendall: pd.DataFrame | None = None
    cells: list[str] = field(default_factory=list)
    fragment_count: int = 0
    umi_count: int = 0
    specificity: dict[str, pd.DataFrame] | None = None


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
    score_column: str = "e2g_score_qnorm",
    kendall_null: str | None = None,
    specificity: bool = False,
    store=None,
    workdir=None,
    threads: int | None = None,
    split_summits: bool = False,
    qnorm_method: str | None = "rank",
    accessibility_measure: str = "reads",
) -> Result:
    """Predict enhancer-gene links of one cluster.

    Parameters
    ----------
    fragments
        Fragment file of the cluster's cells, or :class:`sce2g.abc.signal.Fragments`.
    rna_counts
        RNA counts of the cluster (AnnData, :class:`sce2g.rna.Counts` or a file), for models that
        use Kendall correlations and ARC-E2G. Without them, those models are skipped.
    name
        Cluster name.
    models
        Model names from the reference directory (``sce2g models``), model directories or
        loaded models. Features are computed with the predictor parameters the models were
        trained with (``Model.params``), which must agree.
    peaks
        Peaks with summits; called with MACS3 when not given.
    genes, tss, gene_classes
        Gene bodies, TSS regions and gene classes (one row per ``gene_id``); default to the
        reference directory (:mod:`sce2g.reference`).
    gtf
        GTF of the RNA matrix gene names, to find their Ensembl IDs when the matrix has none
        (default: the reference directory's GENCODE v43 name table).
    chrom_sizes
        Chromosome sizes (default: the reference directory's hg38).
    max_cells
        At most this many cells are used for Kendall correlations, drawn as legacy scE2G does.
    rna_cells_only
        Use all cells of the RNA matrix; otherwise only those also in the fragment file.
    hic
        Hi-C contacts (:class:`sce2g.abc.contact.HiC`); without them contact is the powerlaw.
    cv
        Also compute held-out-chromosome scores (``e2g_score_cv``); implied by a
        ``score_column`` starting with ``e2g_score_cv``.
    score_column
        Score that pairs are thresholded on (legacy ``final_score_col``).
    kendall_null
        Kendall background computed with the Kendall correlations: ``trans``, ``far_cis`` or
        ``both`` (:func:`sce2g.background.nulls`). Its statistics are added to the genes, for
        the ``kendall_z_*`` and ``arc_z_*`` predictors. Ignored, with a warning, without RNA
        counts and a model that uses Kendall correlations.
    specificity
        Also compute the specificity report of each ``kendall_null`` (``Result.specificity``).
    store
        Directory to write the cluster's feature store to (see :mod:`sce2g.store`); features
        are then computed through it.
    workdir, threads
        Directory for MACS3 files and number of threads.
    split_summits, qnorm_method, accessibility_measure
        ABC options (:func:`sce2g.elements.abc`), recorded in the store's provenance.
    """
    regions.check_split(split_summits, qnorm_method)
    ref = _reference.load()
    sizes = chrom_sizes or io.read_chrom_sizes(ref.chrom_sizes)
    genes = genes if genes is not None else io.read_genes(ref.genes)
    tss = tss if tss is not None else io.read_bed(ref.tss)
    gene_classes = (
        gene_classes if gene_classes is not None else pd.read_csv(ref.gene_classes, sep="\t")
    )
    if GENE not in gene_classes or gene_classes[GENE].duplicated().any():
        raise ValueError(
            "gene classes need one row per gene_id; legacy tables (by gene name) convert with "
            "sce2g.legacy.convert_table(source, target, 'gene_classes', genes)"
        )
    if kendall_null not in (None, *background.NULLS, "both"):
        raise ValueError(f"kendall_null must be {', '.join(background.NULLS)} or both")
    if specificity and kendall_null is None:
        raise ValueError("the specificity report needs a kendall_null")
    loaded = [m if isinstance(m, model.Model) else model.Model.load(m) for m in models]
    if rna_counts is None:
        loaded = [m for m in loaded if not features.uses_rna(m.scoring_table)]
        if not loaded:
            raise ValueError("all models need RNA counts")
    cv = cv or score_column.startswith(f"{model.SCORE}_cv")
    fragments_source = fragments if not isinstance(fragments, elements.Fragments) else "in memory"
    if not isinstance(fragments, elements.Fragments):
        fragments = elements.read_fragments(fragments, sizes)
    options = {
        "split_summits": split_summits,
        "qnorm_method": qnorm_method,
        "accessibility_measure": accessibility_measure,
    }
    abc = elements.abc(
        fragments, name=name, genes=genes, tss=tss, chrom_sizes=sizes,
        cluster_peaks=peaks, hic=hic, workdir=workdir, threads=threads, **options,
    )  # fmt: skip
    pred = abc.pred[abc.pred["gene_is_expressed"].astype(bool)]
    classes = [c for c in predictors.gene_classes.COLUMNS if c in gene_classes]
    gene_table = abc.genes.merge(gene_classes[[GENE, *classes]], on=GENE, how="left")
    inputs = predictors.Inputs(
        pred.reset_index(drop=True), elements=abc.enhancers, tss=tss, chrom_sizes=sizes,
        genes=gene_table,
    )  # fmt: skip
    result = Result(abc, {}, {}, fragment_count=len(fragments))
    if any(features.uses_rna(m.scoring_table) for m in loaded):
        counts = rna_counts_of(rna_counts)
        cells = list(counts.cells)
        if not rna_cells_only:
            seen = np.bincount(fragments.barcode_codes, minlength=len(fragments.barcodes)) > 0
            present = set(fragments.barcodes[seen])
            cells = [c for c in cells if c in present]
        cells = matrix.select_cells(cells, max_cells)
        pairs = kendall.pairs(abc.peaks, pred)
        unique = pairs.drop_duplicates("peak_id")[["chr", "start", "end"]]
        names = rna.gene_names(gtf) if gtf is not None and counts.gene_ids is None else None
        ids = rna.gene_ids(counts, genes, names)
        used = counts.cells_subset(cells)
        result.kendall, metrics, matrices = kendall.expression_tests(
            pairs, used, matrix.accessibility(fragments, unique, cells), gene_ids=ids,
            threads=threads,
        )  # fmt: skip
        metrics = metrics[list(predictors.expression.COLUMNS)].rename_axis(GENE).reset_index()
        gene_table = gene_table.merge(metrics, on=GENE, how="left")
        gene_table["gene_is_in_rna"] = gene_table["rna_tpm"].notna()
        if kendall_null is not None:
            stats, result.specificity = background.nulls(
                result.kendall, matrices, gene_table, kendall_null, specificity=specificity,
                threads=threads,
            )  # fmt: skip
            gene_table = gene_table.merge(stats, on=GENE, how="left")
        del matrices
        inputs.genes = gene_table
        result.umi_count = int(used.matrix.sum())
        result.cells = cells
        inputs.kendall = result.kendall
    elif kendall_null is not None:
        warnings.warn(
            f"{name}: kendall_null is ignored without RNA counts and a model that uses Kendall "
            "correlations",
            stacklevel=2,
        )
    result.genes = gene_table
    params = model_params(loaded)
    columns = features.union([m.scoring_table for m in loaded])
    if store is None:
        table = features.inputs_table(inputs, columns, params)
    else:
        source = {
            "cluster": name,
            "fragments": str(fragments_source),
            "peaks": "given" if peaks is not None else "MACS3",
            "hic": None if hic is None else str(getattr(hic, "path", hic)),
            "abc": options,
        }
        table = Store.create(store, inputs, source).inputs_table(columns, params)
    for m in loaded:
        scored = model.predict(features.final_features(table, m.scoring_table), m, cv=cv)
        result.predictions[m.name] = scored
        result.thresholded[m.name] = model.threshold(scored, m.score_threshold, score_column)
    return result


def model_params(models: Sequence[model.Model]) -> dict:
    """The predictor parameters of ``models``; models trained with different ones raise."""
    params = {}
    for m in models:
        for key, value in m.params.items():
            if params.setdefault(key, value) != value:
                raise ValueError(
                    f"models were trained with different predictor parameters: {key}="
                    f"{params[key]!r} and {m.name} {key}={value!r}; predict them separately"
                )
    return params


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
    sizes = chrom_sizes or io.read_chrom_sizes(_reference.load().chrom_sizes)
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
    unknown = [n for n in names or () if n not in set(labels)]
    if unknown:
        raise ValueError(f"groups without fragments: {unknown}")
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
