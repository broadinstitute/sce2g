"""Reference files for hg38: scE2G's gene annotation, gene classes, gene names and models.

The files are not part of the package. They are read from ``$SCE2G_DATA``, else from
``/scratch/$USER/reference/sce2g-0.1`` when it exists, else from ``~/.cache/sce2g-0.1``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

GTF_URL = (
    "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_43/"
    "gencode.v43.chr_patch_hapl_scaff.annotation.gtf.gz"
)
GTF_SHA256 = "b353c450c16a0e29c0f33af088331530a6dfb804badc033c14ebdf498881277f"
SCRATCH = Path("/scratch") / os.environ.get("USER", "") / "reference" / "sce2g-0.1"


def data_dir() -> Path:
    """Directory of the reference files and models."""
    if os.environ.get("SCE2G_DATA"):
        return Path(os.environ["SCE2G_DATA"])
    if SCRATCH.is_dir():
        return SCRATCH
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "sce2g-0.1"


@dataclass(frozen=True)
class Reference:
    """Gene bodies, TSS ± 250 bp regions, gene classes and GENCODE v43 gene names."""

    genes: Path
    tss: Path
    gene_classes: Path
    gene_names: Path

    def gtf(self, cache: str | Path | None = None) -> Path:
        """GENCODE v43 GTF (gene names of RNA matrices), downloaded once."""
        import pooch

        path = cache or data_dir() / "downloads"
        return Path(pooch.retrieve(GTF_URL, known_hash=f"sha256:{GTF_SHA256}", path=path))


def load() -> Reference:
    """The hg38 reference files in :func:`data_dir`."""
    data = data_dir()
    return Reference(
        genes=data / "genes.intGENCODEv43.bed.gz",
        tss=data / "tss500bp.intGENCODEv43.bed.gz",
        gene_classes=data / "gene_classes.tsv.gz",
        gene_names=data / "gene_names.gencode43.tsv.gz",
    )
