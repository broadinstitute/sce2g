"""Reference files for hg38: scE2G's gene annotation, gene classes and the GENCODE v43 GTF."""

from __future__ import annotations

import os
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

GTF_URL = (
    "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_43/"
    "gencode.v43.chr_patch_hapl_scaff.annotation.gtf.gz"
)
GTF_SHA256 = "b353c450c16a0e29c0f33af088331530a6dfb804badc033c14ebdf498881277f"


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

        path = cache or os.environ.get("SCE2G_DATA") or pooch.os_cache("sce2g")
        return Path(pooch.retrieve(GTF_URL, known_hash=f"sha256:{GTF_SHA256}", path=path))


def load() -> Reference:
    """The packaged hg38 reference files."""
    data = Path(str(files("sce2g") / "data"))
    return Reference(
        genes=data / "genes.intGENCODEv43.bed.gz",
        tss=data / "tss500bp.intGENCODEv43.bed.gz",
        gene_classes=data / "gene_classes.tsv.gz",
        gene_names=data / "gene_names.gencode43.tsv.gz",
    )
