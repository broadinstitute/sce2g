"""Reference annotations shipped with the package."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

GENOMES = ("hg38", "hg19")


@dataclass(frozen=True)
class Reference:
    """Paths to the reference files of one genome build."""

    genome: str
    chrom_sizes: Path
    genes: Path
    tss: Path
    blocklist: Path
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
        blocklist=build / "blocklist.bed.gz",
        qnorm=data / "qnorm_K562.tsv",
        ubiquitous_genes=data / "ubiquitous_genes.txt",
        thresholds=data / "abc_thresholds.tsv",
    )
