"""Reference annotations shipped with the package."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd

GENOMES = ("hg38", "hg19")


@dataclass(frozen=True)
class Reference:
    """Paths to the reference files of one genome build."""

    genome: str
    chrom_sizes: Path
    genes: Path
    tss: Path
    exclusion_list: Path
    qnorm: Path
    ubiquitous_genes: Path
    thresholds: Path


def load(genome: str = "hg38") -> Reference:
    """Return the packaged reference files for ``genome``."""
    if genome not in GENOMES:
        raise ValueError(f"unknown genome {genome!r}; available: {', '.join(GENOMES)}")
    data = Path(str(files("abcmodel") / "data"))
    build = data / genome
    return Reference(
        genome=genome,
        chrom_sizes=build / "chrom_sizes.tsv",
        genes=build / "genes.bed.gz",
        tss=build / "tss500bp.bed.gz",
        exclusion_list=build / "exclusion_list.bed.gz",
        qnorm=data / "qnorm_K562.tsv",
        ubiquitous_genes=data / "ubiquitous_genes.txt",
        thresholds=data / "abc_thresholds.tsv",
    )


GENE_TYPES = ("protein_coding", "lncRNA")
GENCODE = "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human"


def gencode_url(release: int | str, genome: str = "hg38") -> str:
    """URL of the GENCODE basic annotation GTF of ``release`` for ``genome``."""
    if genome == "hg38":
        return f"{GENCODE}/release_{release}/gencode.v{release}.basic.annotation.gtf.gz"
    if genome == "hg19":
        return (
            f"{GENCODE}/release_{release}/GRCh37_mapping/"
            f"gencode.v{release}lift37.basic.annotation.gtf.gz"
        )
    raise ValueError(f"no GENCODE release for genome {genome!r}")


def fetch(url: str, cache: str | Path | None = None) -> Path:
    """Download ``url`` once into ``cache``, ``$ABCMODEL_DATA`` or the user cache directory."""
    import os

    import pooch

    path = cache or os.environ.get("ABCMODEL_DATA") or pooch.os_cache("abcmodel")
    return Path(pooch.retrieve(url, known_hash=None, path=path, progressbar=False))


def genes_from_gtf(path: str | Path, gene_types: Sequence[str] = GENE_TYPES) -> pd.DataFrame:
    """Genes of a GENCODE GTF in the gene BED format of :func:`abcmodel.io.read_genes`.

    Each gene spans its Ensembl canonical transcript, or the gene record when it has none, so its
    TSS is that transcript's first base. Of genes sharing a name, protein-coding genes and genes
    off chrY are kept first. The number of genes dropped as duplicates is in ``attrs``.
    """
    gtf = pd.read_csv(
        path,
        sep="\t",
        comment="#",
        header=None,
        usecols=[0, 2, 3, 4, 6, 8],
        names=["chr", "feature", "start", "end", "strand", "attributes"],
        dtype={"chr": str},
    )
    gtf = gtf[gtf["feature"].isin(["gene", "transcript"])]
    for key in ("gene_id", "gene_name", "gene_type"):
        gtf[key] = gtf["attributes"].str.extract(f'{key} "([^"]+)"', expand=False)
    gtf = gtf[gtf["gene_type"].isin(gene_types)]
    genes = gtf[gtf["feature"] == "gene"].set_index("gene_id")
    canonical = (
        gtf[
            (gtf["feature"] == "transcript")
            & gtf["attributes"].str.contains('tag "Ensembl_canonical"', regex=False)
        ]
        .drop_duplicates("gene_id")
        .set_index("gene_id")
    )
    bounds = canonical[["start", "end"]].reindex(genes.index)
    found = bounds["start"].notna().to_numpy()
    genes.loc[found, ["start", "end"]] = bounds[found].astype(np.int64).to_numpy()
    genes = genes.reset_index()
    order = np.lexsort(
        (np.arange(len(genes)), genes["chr"] == "chrY", genes["gene_type"] != "protein_coding")
    )
    unique = genes.iloc[order].drop_duplicates("gene_name").sort_index()
    out = pd.DataFrame(
        {
            "chr": unique["chr"],
            "start": unique["start"].astype(np.int64) - 1,
            "end": unique["end"].astype(np.int64),
            "name": unique["gene_name"],
            "score": 0,
            "strand": unique["strand"],
            "Ensembl_ID": unique["gene_id"].str.split(".").str[0],
            "gene_type": unique["gene_type"],
        }
    ).reset_index(drop=True)
    out.attrs["duplicates_dropped"] = len(genes) - len(unique)
    return out


def tss_regions(genes: pd.DataFrame, width: int = 500) -> pd.DataFrame:
    """``width`` bp around each gene's TSS (``start`` on +, ``end`` on -), as the packaged files."""
    tss = genes["start"].where(genes["strand"] != "-", genes["end"])
    out = genes.copy()
    out["start"] = np.maximum(tss - width // 2, 0)
    out["end"] = tss + width // 2
    return out
