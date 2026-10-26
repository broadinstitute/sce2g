"""Run sce2g.abc on the inputs of legacy ABC runs.

With ``shims=True`` the legacy behaviours that sce2g.abc fixes are re-created, so any remaining
difference from the legacy outputs is a regression.
"""

from __future__ import annotations

import gzip
import io as _io
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from sce2g import reference
from sce2g.abc import _intervals, activity, contact, io, predict, regions, score
from sce2g.abc import signal as sig

WORK = Path(os.environ.get("ABCMODEL_WORK", f"/scratch/{os.environ.get('USER', '')}/abc-model"))
GOLDEN = Path(os.environ.get("ABCMODEL_GOLDEN", WORK / "golden" / "92ac503"))
LEGACY = Path(os.environ.get("ABCMODEL_LEGACY", WORK / "legacy-src"))
INPUTS = Path(os.environ.get("ABCMODEL_INPUTS", WORK / "validation-inputs"))
MINI = Path(__file__).parents[1] / "data" / "mini"
EX = LEGACY / "example_chr" / "chr22"
HIC_URL = (
    "https://encode-public.s3.amazonaws.com/2022/05/15/"
    "0571c671-3645-4f92-beae-51dfd3f42c36/ENCFF621AIY.hic"
)
HIC_LOCAL = Path(os.environ.get("ABCMODEL_HIC", WORK / "hic" / "ENCFF621AIY.hic"))

LEGACY_FILES = {
    "peaks": "Peaks/macs2_peaks.narrowPeak",
    "candidates": "Peaks/macs2_peaks.narrowPeak.sorted.candidateRegions.bed",
    "enhancers": "Neighborhoods/EnhancerList.txt",
    "genes": "Neighborhoods/GeneList.txt",
    "expressed": "Predictions/EnhancerPredictionsAllPutative.tsv.gz",
    "nonexpressed": "Predictions/EnhancerPredictionsAllPutativeNonExpressedGenes.tsv.gz",
    "overlap": "Predictions/EnhancerPredictionsAllPutative.ForVariantOverlap.shrunk150bp.tsv.gz",
    "full": "Predictions/EnhancerPredictionsFull_{label}.tsv",
    "slim": "Predictions/EnhancerPredictions_{label}.tsv",
    "bedpe": "Predictions/EnhancerPredictionsFull_{label}.bedpe.gz",
    "stats": "Predictions/GenePredictionStats_{label}.tsv",
}


@dataclass
class Sample:
    name: str
    accessibility: str
    files: dict[str, list[Path]]
    threshold: float
    golden: Path
    genes: Path
    tss: Path
    hic: str | None = None
    n_strongest: int = 150_000
    expression: list[Path] = field(default_factory=list)
    flat: bool = False
    fragments: tuple[Path, Path, str] | None = None

    def golden_file(self, key: str) -> Path:
        name = LEGACY_FILES[key].format(label=f"threshold{self.threshold}_self_promoter")
        if not self.flat:
            path = self.golden / name
            if key == "peaks" and not path.exists():
                path = path.with_name("macs2_peaks.narrowPeak.sorted")
            return path
        base = Path(name).name
        if key == "candidates":
            base = "candidateRegions.bed"
        return self.golden / (base if base.endswith(".gz") else f"{base}.gz")


def chr22_samples() -> dict[str, Sample]:
    dhs = EX / "ENCFF860XAE.chr22.sorted.se.bam"
    k27 = EX / "ENCFF790GFL.chr22.sorted.se.bam"
    atac = EX / "chr22.sorted.tagAlign.gz"
    reps = [INPUTS / "dhs_rep1.bam", INPUTS / "dhs_rep2.bam"]
    common = {
        "genes": EX / "RefSeqCurated.170308.bed.CollapsedGeneBounds.chr22.hg38.bed",
        "tss": EX / "RefSeqCurated.170308.bed.CollapsedGeneBounds.chr22.hg38.TSS500bp.bed",
    }
    rows = [
        ("a_dhs_k27_hic", "main", "DHS", {"DHS": [dhs], "H3K27ac": [k27]}, 0.027, {"hic": HIC_URL}),
        ("b_atac", "main", "ATAC", {"ATAC": [atac]}, 0.013, {}),
        ("c_dhs_k27", "main", "DHS", {"DHS": [dhs], "H3K27ac": [k27]}, 0.017, {}),
        ("d_topn", "topn_C", "DHS", {"DHS": [dhs], "H3K27ac": [k27]}, 0.017, {"n_strongest": 2000}),
        ("e_dhs2_k27", "main", "DHS", {"DHS": reps, "H3K27ac": [k27]}, 0.017, {}),
        (
            "f_bigwig",
            "manual",
            "DHS",
            {"DHS": [INPUTS / "dhs.bw"], "H3K27ac": [INPUTS / "h3k27ac.bw"]},
            0.017,
            {},
        ),
        (
            "g_expression",
            "manual",
            "DHS",
            {"DHS": [dhs], "H3K27ac": [k27]},
            0.017,
            {"expression": [INPUTS / "expression.tsv"]},
        ),
        ("h_atac_k27", "main", "ATAC", {"ATAC": [atac], "H3K27ac": [k27]}, 0.016, {}),
    ]
    out = {
        name: Sample(name, acc, files, t, GOLDEN / run / name, **common, **extra)
        for name, run, acc, files, t, extra in rows
    }
    local = Sample(**{**out["a_dhs_k27_hic"].__dict__, "hic": str(HIC_LOCAL)})
    out["a_dhs_k27_hic_local"] = local
    return out


def scatac_samples() -> dict[str, Sample]:
    root = GOLDEN / "scatac"
    inputs = root / "inputs"
    common = {
        "genes": EX / "RefSeqCurated.170308.bed.CollapsedGeneBounds.chr22.hg38.bed",
        "tss": EX / "RefSeqCurated.170308.bed.CollapsedGeneBounds.chr22.hg38.TSS500bp.bed",
    }
    return {
        f"scatac_{g}": Sample(
            g,
            "ATAC",
            {"ATAC": [inputs / f"{g}.tagAlign.gz"]},
            0.013,
            root / "legacy" / g,
            fragments=(inputs / "fragments.tsv.gz", inputs / "groups.tsv", g),
            **common,
        )
        for g in ("g1", "g2")
    }


def genome_samples() -> dict[str, Sample]:
    root = WORK / "bench" / "genome"
    data = root / "data"
    ref = LEGACY / "reference" / "hg38"
    return {
        "genome_dhs_k27": Sample(
            "K562",
            "DHS",
            {
                "DHS": [data / "ENCFF860XAE.sorted.bam"],
                "H3K27ac": [data / "ENCFF790GFL.sorted.bam"],
            },
            0.017,
            root / "legacy" / "K562",
            genes=ref / "CollapsedGeneBounds.hg38.bed",
            tss=ref / "CollapsedGeneBounds.hg38.TSS500bp.bed",
        )
    }


def mini_samples() -> dict[str, Sample]:
    inputs = MINI / "inputs"
    common = {"genes": inputs / "genes.bed", "tss": inputs / "tss.bed", "flat": True}
    return {
        "mini_dhs": Sample(
            "mini_dhs",
            "DHS",
            {"DHS": [inputs / "dhs.bam"], "H3K27ac": [inputs / "h3k27ac.bam"]},
            0.017,
            MINI / "legacy" / "mini_dhs",
            **common,
        ),
        "mini_atac": Sample(
            "mini_atac",
            "ATAC",
            {"ATAC": [inputs / "atac.tagAlign.gz"]},
            0.013,
            MINI / "legacy" / "mini_atac",
            **common,
        ),
    }


# --- legacy behaviours (shims) ---------------------------------------------------------------

_LEGACY_CHROM = re.compile(rb"chr[1-9]|chr1[0-9]|chr2[0-2]|chrX|chrY")
_BIGWIG_COUNT = sig.BigWig.count


def legacy_total(source: sig.Source, path: Path) -> float:
    """Library size as computed by the legacy pipeline."""
    if isinstance(source, sig.BigWig):
        import pyBigWig

        bw = pyBigWig.open(str(path))
        total = sum(
            size * bw.stats(c, 0, size, "mean", exact=True)[0] for c, size in bw.chroms().items()
        )
        bw.close()
        return total
    if path.name.endswith(".bam"):
        return source.total
    with gzip.open(path, "rb") as f:
        return float(sum(1 for line in f if _LEGACY_CHROM.search(line)))


def legacy_bigwig_count(self, regions):
    """bigWig sums written with ``str`` and parsed back by pandas."""
    values = _BIGWIG_COUNT(self, regions)
    text = "\n".join(str(float(v)) for v in values)
    return pd.read_csv(_io.StringIO(text), header=None)[0].to_numpy(np.float64)


def _number_text(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def _sort_n(text: str) -> float:
    """Leading number of a field, as parsed by ``sort -n`` (no exponents)."""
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
        merged["chr"]
        + "\t"
        + merged["start"].astype(str)
        + "\t"
        + merged["end"].astype(str)
        + "\t"
        + text
    ).tolist()
    numeric = text.map(_sort_n).tolist()
    order = sorted(range(len(lines)), key=lambda i: (numeric[i], lines[i].encode()), reverse=True)
    return merged.iloc[order[:n]].reset_index(drop=True)


_SLOP = _intervals.slop
_SCORES = score.scores


def legacy_zero_without_signal(values, signal):
    """Regions without reads kept their quantile and normalized signal."""
    return np.asarray(values, dtype=float)


def legacy_scores(numerator, groups, self_promoter=None):
    """Self-promoters scored 1 even without activity."""
    out = _SCORES(numerator, groups)
    if self_promoter is not None:
        out[self_promoter] = 1.0
    return out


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


def legacy_ubiquitous() -> list[str]:
    return io.read_gene_list(reference.load().ubiquitous_genes)[1:]


def round_trip(df: pd.DataFrame) -> pd.DataFrame:
    """Write at 6 decimals and read back, as legacy steps did between scripts."""
    return pd.read_csv(_io.StringIO(io.format_table(df)), sep="\t")


def legacy_gene_stats(filtered: pd.DataFrame, threshold: float, score_column: str) -> pd.DataFrame:
    keys = ["chr", "gene_name", "gene_tss"]
    summ1 = filtered.groupby(keys).agg(
        gene_is_expressed=("gene_is_expressed", lambda x: set(x).pop()),
        gene_is_unscored=(score_column, lambda x: all(np.isnan(x))),
        n_elements=("element_id", "count"),
    )
    summ2 = (
        filtered.loc[filtered["element_class"] != "promoter"]
        .groupby(keys)
        .agg(n_distal_links=(score_column, lambda x: sum(x > threshold)))
    )
    return summ1.merge(summ2, left_index=True, right_index=True).reset_index()


# --- run ---------------------------------------------------------------------------------------


@dataclass
class Result:
    regions: pd.DataFrame
    enhancers: pd.DataFrame
    genes: pd.DataFrame
    pred: pd.DataFrame
    variant_overlap: pd.DataFrame
    filtered: pd.DataFrame
    gene_stats: pd.DataFrame


def run(sample: Sample, *, shims: bool = True) -> Result:
    ref = reference.load("hg38")
    sizes = io.read_chrom_sizes(ref.chrom_sizes)
    peaks = io.read_narrowpeak(sample.golden_file("peaks"))
    if sample.fragments:
        path, groups_file, group = sample.fragments
        groups = pd.read_csv(groups_file, sep="\t").set_index("barcode")["group"]
        source = sig.read_fragments(path, groups=groups, flavor="abc")[group]
        source.name = f"{group}.tagAlign.gz"
        signals = {"ATAC": [source]}
    else:
        signals = activity.load_signals({k: [str(p) for p in v] for k, v in sample.files.items()})
    patches = []
    if shims:
        for assay, sources in signals.items():
            for source, path in zip(sources, sample.files[assay], strict=True):
                source.total = legacy_total(source, path)
        patches = [
            mock.patch.object(sig.BigWig, "count", legacy_bigwig_count),
            mock.patch.object(regions, "strongest", legacy_strongest),
            mock.patch.object(_intervals, "slop", legacy_slop),
            mock.patch.object(activity, "_zero_without_signal", legacy_zero_without_signal),
            mock.patch.object(score, "scores", legacy_scores),
        ]
    for p in patches:
        p.start()
    try:
        cand = regions.candidates(
            peaks,
            signals[sample.accessibility],
            sizes,
            exclusion_list=ref.exclusion_list,
            include=sample.tss,
            n_strongest=sample.n_strongest,
        )
        genes = activity.prepare_genes(legacy_unique_ids(io.read_genes(sample.genes)), sizes)
        ubiquitous = legacy_ubiquitous() if shims else io.read_gene_list(ref.ubiquitous_genes)
        gene_table = activity.genes(
            genes,
            signals,
            sizes,
            accessibility=sample.accessibility,
            expression=activity.read_expression_tables(sample.expression) or None,
            ubiquitous=ubiquitous,
        )
        enh = activity.enhancers(
            cand, signals, genes, sizes, accessibility=sample.accessibility, qnorm=ref.qnorm
        )
        hic = contact.HiC(sample.hic) if sample.hic else None
        enh_in, genes_in = (round_trip(enh), round_trip(gene_table)) if shims else (enh, gene_table)
        pred = predict.run(enh_in, genes_in, accessibility=sample.accessibility, hic=hic)
    finally:
        for p in patches:
            p.stop()
    overlap = score.variant_overlap(pred, sizes)
    pred_in = round_trip(pred) if shims else pred
    filtered = score.filter_predictions(pred_in, sample.threshold)
    if shims:
        stats = legacy_gene_stats(filtered, sample.threshold, "abc_score")
    else:
        stats = score.gene_stats(pred_in, sample.threshold)
    enh = gene_symbols(enh, gene_table)
    gene_table, pred, overlap, filtered, stats = (
        restore_ids(t) for t in (gene_table, pred, overlap, filtered, stats)
    )
    return Result(cand, enh, gene_table, pred, overlap, filtered, stats)


def gene_symbols(enh: pd.DataFrame, genes: pd.DataFrame) -> pd.DataFrame:
    """Overlapping genes as the unique gene symbols legacy writes, instead of IDs."""
    names = dict(zip(genes["gene_id"], genes["gene_name"], strict=True))

    def symbols(ids: str) -> str:
        return ",".join(sorted({names[i] for i in ids.split(",")})) if ids else ""

    out = enh.copy()
    for col in ("overlapping_promoters", "overlapping_genes"):
        out[col] = out[col].map(symbols)
    return out


def legacy_unique_ids(genes: pd.DataFrame) -> pd.DataFrame:
    """Legacy gene tables give some genes the same Ensembl ID; tell them apart by name."""
    shared = genes["gene_id"].duplicated(keep=False)
    return genes.assign(
        gene_id=genes["gene_id"].where(~shared, genes["gene_id"] + "|" + genes["gene_name"])
    )


def restore_ids(table: pd.DataFrame) -> pd.DataFrame:
    """Ensembl IDs as written in the legacy gene table (see :func:`legacy_unique_ids`)."""
    out = table.copy(deep=False)
    for col in ("gene_id", "overlapping_promoters", "overlapping_genes"):
        if col in out:
            out[col] = out[col].astype(str).str.replace(r"\|[^,]*", "", regex=True)
    return out
