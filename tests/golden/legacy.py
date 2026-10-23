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
from abcmodel import _intervals, io, reference, regions
from abcmodel import predict as abc_predict
from abcmodel import signal as sig

from sce2g import elements, features, kendall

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


# --- legacy behaviours (shims) ---------------------------------------------------------------

_LEGACY_CHROM = re.compile(r"chr[1-9]|chr1[0-9]|chr2[0-2]|chrX|chrY")
_SLOP = _intervals.slop
_FRAGMENT_SOURCE = sig._fragment_source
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


def legacy_fragment_source(name, chroms, starts, ends, flavor):
    """tagAlign library size: lines whose text matches the legacy chromosome pattern."""
    source = _FRAGMENT_SOURCE("tagAlign.sort.gz", chroms, starts, ends, flavor)
    matches = np.array([bool(_LEGACY_CHROM.search(c)) for c in chroms])
    source.total = float(2 * matches.sum())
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
    bounds = genes.drop_duplicates("name").set_index("name")[["start", "end"]]
    gene_start = bounds["start"].reindex(pred["TargetGene"]).to_numpy()
    gene_end = bounds["end"].reindex(pred["TargetGene"]).to_numpy()
    return (
        (pred["class"].to_numpy() == "genic")
        & (pred["start"].to_numpy() <= gene_start)
        & (pred["end"].to_numpy() >= gene_end)
    )


def shims() -> ExitStack:
    stack = ExitStack()
    for patch in [
        mock.patch.object(regions, "strongest", legacy_strongest),
        mock.patch.object(_intervals, "slop", legacy_slop),
        mock.patch.object(sig, "_fragment_source", legacy_fragment_source),
        mock.patch.object(io, "read_gene_list", legacy_read_gene_list),
        mock.patch.object(abc_predict, "run", legacy_predict),
        mock.patch.object(features, "self_genic", legacy_self_genic),
    ]:
        stack.enter_context(patch)
    return stack


def legacy_pairs(peaks: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Peak-gene pairs from closed-interval overlaps, as GenomicRanges on BED coordinates."""
    out = _PAIRS(peaks.assign(end=peaks["end"] + 1), pred.assign(end=pred["end"] + 1))
    out["end"] -= 1
    out["PeakName"] = out["chr"] + "-" + out["start"].astype(str) + "-" + out["end"].astype(str)
    out["PairName"] = out["PeakName"] + "_" + out["TargetGene"]
    return out.sort_values("PairName", kind="stable").reset_index(drop=True)


_PAIRS = kendall.pairs


# --- run ---------------------------------------------------------------------------------------


def run_abc(cluster: Cluster, *, legacy: bool = True) -> elements.ABC:
    sizes = io.read_chrom_sizes(reference.load("hg38").chrom_sizes)
    chroms, starts, ends, _ = elements.read_fragments(cluster.fragments, sizes)
    peaks = io.read_narrowpeak(cluster.file("Peaks/macs2_peaks.narrowPeak.sorted"))
    with shims() if legacy else ExitStack():
        return elements.abc(
            chroms, starts, ends, name=cluster.name, genes=io.read_genes(GENES),
            tss=io.read_bed(TSS), chrom_sizes=sizes, cluster_peaks=peaks,
        )  # fmt: skip
