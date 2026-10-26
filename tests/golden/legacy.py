"""Run sce2g on the inputs of legacy scE2G runs, re-creating the legacy behaviours sce2g fixes.

With ``shims=True`` any remaining difference from the legacy outputs is a regression.
"""

from __future__ import annotations

import io as _io
import os
import re
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from sce2g import arc, elements, features, kendall, matrix, predictors, reference, rna
from sce2g import legacy as column_names
from sce2g.abc import _intervals, activity, io, regions, score
from sce2g.abc import predict as abc_predict
from sce2g.abc import signal as sig
from sce2g.features import GENE
from sce2g.model import Model
from tests.abc.golden.legacy import legacy_scores, legacy_zero_without_signal
from tests.golden import fwrite

WORK = Path(os.environ.get("SCE2G_WORK", f"/scratch/{os.environ.get('USER', '')}/sce2g"))
LEGACY = Path(os.environ.get("SCE2G_LEGACY", WORK / "legacy-src"))
GOLDEN = Path(os.environ.get("SCE2G_GOLDEN", WORK / "golden" / "b76d206"))
GENES = LEGACY / "resources/genome_annotations/CollapsedGeneBounds.hg38.intGENCODEv43.bed"
TSS = LEGACY / "resources/genome_annotations/CollapsedGeneBounds.hg38.intGENCODEv43.TSS500bp.bed"
GTF = LEGACY / "resources/genome_annotations/gencode.v43.chr_patch_hapl_scaff.annotation.gtf.gz"
GENE_CLASSES = (
    LEGACY
    / "ENCODE_rE2G/resources/external_features"
    / "gene_promoter_class_RefSeqCurated.170308.bed.CollapsedGeneBounds.hg38.TSS500bp.tsv"
)


@dataclass
class Cluster:
    name: str
    fragments: Path
    rna: Path | None
    golden: Path
    models: tuple[str, ...] = ("multiome_powerlaw_v3", "scATAC_powerlaw_v3")
    hic: Path | None = None

    def file(self, relative: str) -> Path:
        return self.golden / relative


def chr22_clusters() -> dict[str, Cluster]:
    root = GOLDEN / "chr22"
    example = LEGACY / "resources/example_chr22_multiome_cluster"
    return {
        f"cluster{i}": Cluster(
            f"K562_chr22_cluster{i}",
            example / f"cluster{i}/atac_fragments.tsv.gz",
            example / f"cluster{i}/rna_count_matrix.csv.gz",
            root / f"K562_chr22_cluster{i}",
        )
        for i in (1, 2)
    }


HIC = Path(
    os.environ.get(
        "SCE2G_HIC", f"/scratch/{os.environ.get('USER', '')}/abc-model/hic/ENCFF621AIY.hic"
    )
)


def chr22_hic_clusters() -> dict[str, Cluster]:
    """Cluster 1 with Hi-C contacts and the megamap models (``validation/make_goldens_hic.sbatch``)."""
    base = chr22_clusters()["cluster1"]
    return {
        "cluster1_hic": Cluster(
            base.name,
            base.fragments,
            base.rna,
            GOLDEN / "chr22_hic" / base.name,
            ("multiome_megamap_v3", "scATAC_megamap_v3"),
            HIC,
        )
    }


# --- legacy behaviours (shims) ---------------------------------------------------------------

_LEGACY_CHROM = re.compile(r"chr[1-9]|chr1[0-9]|chr2[0-2]|chrX|chrY")
_SLOP = _intervals.slop
_SOURCE = sig._source
_READ_GENE_LIST = io.read_gene_list
_PREDICT = abc_predict.run


def _number_text(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def _sort_n(text: str) -> float:
    match = re.match(r"\s*(-?\d*\.?\d*)", text)
    try:
        return float(match.group(1))
    except ValueError:
        return 0.0


def legacy_strongest(peaks, counts, n, chrom_sizes):
    """Top peaks as ``sort -nr -k 4 | head`` ranks them in the C locale."""
    merged = _intervals.merge(peaks[["chr", "start", "end"]].assign(count=counts), value="count")
    text = merged["count"].map(_number_text)
    lines = (
        merged["chr"] + "\t" + merged["start"].astype(str) + "\t" + merged["end"].astype(str)
        + "\t" + text
    ).tolist()  # fmt: skip
    numeric = text.map(_sort_n).tolist()
    order = sorted(range(len(lines)), key=lambda i: (numeric[i], lines[i].encode()), reverse=True)
    return merged.iloc[order[:n]].reset_index(drop=True)


def legacy_slop(df, width, chrom_sizes):
    """bedtools ``slop``: zero-length intervals are padded by 1 bp, extended, clipped, unpadded."""
    out = _SLOP(df, width, chrom_sizes)
    empty = (df["start"] == df["end"]).to_numpy()
    size = df["chr"].map(chrom_sizes).to_numpy()
    start = np.maximum(df["start"].to_numpy() - 1 - width, 0) + 1
    end = np.minimum(df["end"].to_numpy() + 1 + width, size) - 1
    out.loc[empty, "start"] = start[empty]
    out.loc[empty, "end"] = end[empty]
    return out


def legacy_source(name, fragments, flavor):
    """tagAlign library size: lines whose text matches the legacy chromosome pattern."""
    source = _SOURCE("tagAlign.sort.gz", fragments, flavor)
    matches = np.array([bool(_LEGACY_CHROM.search(c)) for c in fragments.chroms], dtype=bool)
    source.total = float(2 * np.count_nonzero(matches[fragments.chrom_codes]))
    return source


def legacy_read_gene_list(path):
    """The first gene of the ubiquitous-gene list was read as a header."""
    genes = _READ_GENE_LIST(path)
    return genes[1:] if Path(path) == reference.load().ubiquitous_genes else genes


def round_trip(df: pd.DataFrame) -> pd.DataFrame:
    """Write at 6 decimals and read back, as legacy steps did between scripts."""
    return pd.read_csv(_io.StringIO(io.format_table(df)), sep="\t")


def legacy_predict(enhancers, genes, **kwargs):
    return _PREDICT(round_trip(enhancers), round_trip(genes), **kwargs)


def legacy_self_genic(pred, genes):
    """isSelfGenic tested whether the element contains the whole gene."""
    bounds = genes.drop_duplicates("gene_name").set_index("gene_name")[["start", "end"]]
    gene_start = bounds["start"].reindex(pred["gene_name"]).to_numpy()
    gene_end = bounds["end"].reindex(pred["gene_name"]).to_numpy()
    return (
        (pred["element_class"].to_numpy() == "genic")
        & (pred["start"].to_numpy() <= gene_start)
        & (pred["end"].to_numpy() >= gene_end)
    )


def shims() -> ExitStack:
    stack = ExitStack()
    for patch in [
        mock.patch.object(regions, "strongest", legacy_strongest),
        mock.patch.object(_intervals, "slop", legacy_slop),
        mock.patch.object(sig, "_source", legacy_source),
        mock.patch.object(io, "read_gene_list", legacy_read_gene_list),
        mock.patch.object(abc_predict, "run", legacy_predict),
        mock.patch.object(features, "self_genic", legacy_self_genic),
        mock.patch.object(activity, "_zero_without_signal", legacy_zero_without_signal),
        mock.patch.object(score, "scores", legacy_scores),
    ]:
        stack.enter_context(patch)
    return stack


def legacy_pairs(peaks: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Peak-gene pairs from closed-interval overlaps, as GenomicRanges on BED coordinates."""
    out = _PAIRS(peaks.assign(end=peaks["end"] + 1), pred.assign(end=pred["end"] + 1))
    out["end"] -= 1
    out["peak_id"] = out["chr"] + "-" + out["start"].astype(str) + "-" + out["end"].astype(str)
    name = out["peak_id"] + "_" + out["gene_name"]
    return out.iloc[np.argsort(name.to_numpy(str), kind="stable")].reset_index(drop=True)


_PAIRS = kendall.pairs
_MAX_KENDALL = arc.max_kendall


def legacy_max_kendall(pred, kendall_table):
    """Kendall of peaks matched to elements with closed-interval overlaps."""
    return _MAX_KENDALL(
        pred.assign(end=pred["end"] + 1), kendall_table.assign(end=kendall_table["end"] + 1)
    )


# --- run ---------------------------------------------------------------------------------------


def run_abc(cluster: Cluster, *, legacy: bool = True) -> elements.ABC:
    sizes = io.read_chrom_sizes(reference.load("hg38").chrom_sizes)
    fragments = elements.read_fragments(cluster.fragments, sizes)
    peaks = io.read_narrowpeak(cluster.file("Peaks/macs2_peaks.narrowPeak.sorted"))
    with shims() if legacy else ExitStack():
        return elements.abc(
            fragments, name=cluster.name, genes=io.read_genes(GENES),
            tss=io.read_bed(TSS), chrom_sizes=sizes, cluster_peaks=peaks, hic=_hic(cluster),
        )  # fmt: skip


def _hic(cluster: Cluster):
    if cluster.hic is None:
        return None
    from sce2g.abc import contact

    return contact.HiC(str(cluster.hic), resolution=5000)


def run_kendall(cluster: Cluster, abc: elements.ABC, *, legacy: bool = True) -> pd.DataFrame:
    """Kendall correlations of the cluster's peak-gene pairs, with the legacy cell order."""
    peaks = io.read_narrowpeak(cluster.file("Peaks/macs2_peaks.narrowPeak.sorted"))
    expressed = abc.pred[abc.pred["gene_is_expressed"].astype(bool)]
    pairs = (legacy_pairs if legacy else kendall.pairs)(peaks, expressed)
    unique = pairs.drop_duplicates("peak_id")[["chr", "start", "end"]]
    counts = rna.read_counts(cluster.rna)
    cells = matrix.select_cells(list(counts.cells), 20_000)
    shift = 1 if legacy else 0
    access = matrix.accessibility(
        cluster.fragments, unique.assign(start=unique["start"] - shift), cells
    )
    ids = rna.gene_ids(counts, io.read_genes(GENES))  # packaged names = the legacy GTF's
    table, _ = kendall.expression_pairs(pairs, counts.cells_subset(cells), access, gene_ids=ids)
    return table


def legacy_gene_values(table: pd.DataFrame, genes) -> pd.DataFrame:
    """R ``df[genes, ]`` on gene names: exact row names, else a unique row name starting with the gene.

    ``table`` and ``genes`` use Ensembl IDs; they are compared by their names in the annotation.
    """
    names_of = io.read_genes(GENES).set_index("gene_id")["gene_name"]
    out = _legacy_name_lookup(
        table.set_axis(names_of.reindex(table.index).to_numpy()),
        names_of.reindex(genes).to_numpy(),
    )
    return out.set_axis(pd.Index(genes))


def _legacy_name_lookup(table: pd.DataFrame, genes) -> pd.DataFrame:
    names = table.index.to_numpy(dtype=str)
    order = np.argsort(names)
    ordered = names[order]
    exact = pd.Index(names).get_indexer(genes)
    rows = exact.copy()
    missing = np.flatnonzero(exact < 0)
    if len(missing):
        query = np.asarray(genes, dtype=str)[missing]
        lo = np.searchsorted(ordered, query, side="left")
        hi = np.searchsorted(ordered, np.char.add(query, "\U0010ffff"), side="left")
        unique = (hi - lo) == 1
        rows[missing[unique]] = order[lo[unique]]
    out = table.iloc[np.where(rows < 0, 0, rows)].copy()
    out.iloc[rows < 0] = np.nan
    return out.set_axis(pd.Index(genes))


def run_arc(abc: elements.ABC, kendall_table: pd.DataFrame, *, legacy: bool = True) -> pd.DataFrame:
    """ARC-E2G of the expressed-gene pairs, from the text files legacy steps exchanged."""
    pred = abc.pred[abc.pred["gene_is_expressed"].astype(bool)]
    if not legacy:
        return arc.arc_predictions(pred, kendall_table)
    with (
        mock.patch.object(arc, "max_kendall", legacy_max_kendall),
        mock.patch.object(arc, "gene_values", legacy_gene_values),
    ):
        return arc.arc_predictions(round_trip(pred), fwrite.table(kendall_table))


# features legacy scE2G added to the genome-wide table of models that use RNA
RNA_FEATURES = pd.DataFrame(
    {
        "feature": ["rna_mean_log_norm", "rna_tpm", "rna_pct_cells", "kendall", "arc_e2g_score",
                    "abc_score", "element_atac_normalized"],
        "aggregate": ["mean", "mean", "mean", "max", "mean", "sum", "mean"],
        "fill": [0] * 7,
        "label": ["Mean log normalized RNA expression", "RNA pseudobulk TPM",
                  "RNA percent cells detected", "Kendall correlation", "ARC-E2G score",
                  "ABC score", "ATAC signal at E"],
    }
).assign(input=lambda d: d["feature"], second_input=np.nan)  # fmt: skip


def feature_table(cluster: Cluster) -> pd.DataFrame:
    """Union of the cluster's model feature tables, with the RNA features (legacy genome-wide)."""
    out = pd.concat([Model.load(m).feature_table for m in cluster.models], ignore_index=True)
    if features.uses_rna(out):
        extra = RNA_FEATURES[~RNA_FEATURES["feature"].isin(out["feature"])]
        out = pd.concat([out, extra], ignore_index=True)
    return out.drop_duplicates("feature", ignore_index=True)


def run_activity_only(cluster: Cluster, abc: elements.ABC, *, legacy: bool = True) -> pd.DataFrame:
    """ENCODE-rE2G activity-only features of the expressed-gene pairs."""
    sizes = io.read_chrom_sizes(reference.load("hg38").chrom_sizes)
    pred = abc.pred[abc.pred["gene_is_expressed"].astype(bool)]
    elements_table = abc.enhancers
    if legacy:
        pred, elements_table = round_trip(pred), round_trip(elements_table)
    inputs = predictors.Inputs(
        pred, elements=elements_table, tss=io.read_bed(TSS), chrom_sizes=sizes,
        genes=features.gene_classes_by_id(
            column_names.rename(pd.read_csv(GENE_CLASSES, sep="\t"), "gene_classes"),
            io.read_genes(GENES),
        ),
    )  # fmt: skip
    cols = [
        c for c in features.input_columns(feature_table(cluster))
        if c in predictors.REGISTRY and c not in EXTERNAL
    ]  # fmt: skip
    return features.inputs_table(inputs, cols, {"anchor": "far" if legacy else "midpoint"})


_OVERLAP_BY_GENE = features._overlap_by_gene
EXTERNAL = [
    "rna_mean_log_norm",
    "rna_tpm",
    "rna_pct_cells",
    "kendall",
    "arc_e2g_score",
]
EXTERNAL_AGGREGATE = {
    "rna_mean_log_norm": "mean", "rna_tpm": "mean", "rna_pct_cells": "mean",
    "kendall": "max", "arc_e2g_score": "mean",
}  # fmt: skip


def legacy_overlap_by_gene(a, b):
    """Closed-interval overlaps, as GenomicRanges on BED coordinates."""
    return _OVERLAP_BY_GENE(a.assign(end=a["end"] + 1), b.assign(end=b["end"] + 1))


def _r_mean(values: np.ndarray) -> float:
    if np.isnan(values).any():
        return np.nan
    x = values.astype(np.longdouble)
    mean = x.sum() / len(x)
    mean += (x - mean).sum() / len(x)
    return float(mean)


def legacy_aggregate_hits(hits, aggregate):
    """R ``mean``/``max``/``min``/``sum`` per group: NA when any value is NA, means in long double."""
    row = hits["_row"].to_numpy()
    order = np.argsort(row, kind="stable")
    sorted_rows = row[order]
    starts = np.flatnonzero(np.r_[True, sorted_rows[1:] != sorted_rows[:-1]])
    ends = np.r_[starts[1:], len(row)]
    several = np.flatnonzero(ends - starts > 1)
    out = {}
    for col in (c for c in hits.columns if c != "_row"):
        values = hits[col].to_numpy(np.float64)[order]
        fn = aggregate[col]
        result = values[starts].copy()
        for k in several:
            v = values[starts[k] : ends[k]]
            if fn == "mean":
                result[k] = _r_mean(v)
            elif np.isnan(v).any():
                result[k] = np.nan
            else:
                result[k] = {"max": np.max, "min": np.min, "sum": np.sum}[fn](v)
        out[col] = result
    return pd.DataFrame(out, index=sorted_rows[starts])


def add_external(pred, source, columns, aggregate) -> pd.DataFrame:
    """Columns of ``source`` (element-gene pairs) aggregated over the overlapping pairs of a gene."""
    keys = ["chr", "start", "end", GENE]
    src = source[keys + list(columns)].rename(columns=dict(columns)).reset_index(drop=True)
    ia, ib = features._overlap_by_gene(pred[keys].reset_index(drop=True), src)
    hits = pd.DataFrame({"_row": ia})
    for col in columns.values():
        hits[col] = src[col].to_numpy()[ib]
    agg = features.aggregate_hits(hits, aggregate)
    out = pred.copy(deep=False)
    rows = agg.index.to_numpy()
    for col in columns.values():
        values = np.full(len(out), np.nan)
        values[rows] = agg[col].to_numpy(np.float64)
        out[col] = values
    return out


def run_genomewide(cluster, activity_table, arc_table, *, legacy: bool = True) -> pd.DataFrame:
    """Features with the ARC columns merged in, renamed, interactions added and NAs filled."""
    ft = feature_table(cluster)
    columns = dict(zip(EXTERNAL, EXTERNAL, strict=True))
    if not legacy:
        merged = add_external(activity_table, arc_table, columns, EXTERNAL_AGGREGATE)
        return features.final_features(merged, ft)
    with (
        mock.patch.object(features, "_overlap_by_gene", legacy_overlap_by_gene),
        mock.patch.object(features, "aggregate_hits", legacy_aggregate_hits),
    ):
        merged = add_external(
            fwrite.table(activity_table), fwrite.table(arc_table), columns, EXTERNAL_AGGREGATE
        )
    return fwrite.table(features.final_features(fwrite.table(merged), ft), reader="pandas")
