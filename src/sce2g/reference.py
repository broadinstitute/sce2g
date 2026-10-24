"""Reference files in local directories: abc-model's annotation, gene classes, gene names, models.

The files are not part of the package. sce2g's files are read from ``$SCE2G_DATA``, else from
``/scratch/$USER/reference/sce2g`` when it exists, else from ``~/.cache/sce2g``; gene bodies,
TSS regions and chromosome sizes come from abc-model's reference directory
(:func:`abcmodel.reference.data_dir`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from abcmodel import reference as _abc

GTF_URL = (
    "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_43/"
    "gencode.v43.chr_patch_hapl_scaff.annotation.gtf.gz"
)
GTF_SHA256 = "b353c450c16a0e29c0f33af088331530a6dfb804badc033c14ebdf498881277f"
SCRATCH = Path("/scratch") / os.environ.get("USER", "") / "reference" / "sce2g"


def data_dir() -> Path:
    """Directory of sce2g's reference files."""
    if os.environ.get("SCE2G_DATA"):
        return Path(os.environ["SCE2G_DATA"])
    if SCRATCH.is_dir():
        return SCRATCH
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "sce2g"


@dataclass(frozen=True)
class Reference:
    """Reference files of hg38; each path is checked when it is used."""

    root: Path

    def _file(self, relative: str) -> Path:
        path = self.root / relative
        if not path.exists():
            raise FileNotFoundError(
                f"reference file {path} not found; set SCE2G_DATA to the reference directory"
            )
        return path

    @property
    def genes(self) -> Path:
        """Gene bodies (abc-model's gene list)."""
        return _abc.load("hg38").genes

    @property
    def tss(self) -> Path:
        """TSS ± 250 bp regions (abc-model's)."""
        return _abc.load("hg38").tss

    @property
    def gene_classes(self) -> Path:
        """Gene classes (ubiquitously expressed genes, promoter classes)."""
        return self._file("gene_classes.tsv.gz")

    @property
    def gene_names(self) -> Path:
        """Gene names and Ensembl IDs of GENCODE v43."""
        return self._file("gene_names.gencode43.tsv.gz")

    @property
    def models(self) -> Path:
        """Directory of the scE2G models, one folder each."""
        return self._file("models")

    def gtf(self, cache: str | Path | None = None) -> Path:
        """GENCODE v43 GTF (gene names of RNA matrices), downloaded once."""
        import pooch

        path = cache or self.root / "downloads"
        return Path(pooch.retrieve(GTF_URL, known_hash=f"sha256:{GTF_SHA256}", path=path))


def load() -> Reference:
    """The reference files in :func:`data_dir`."""
    return Reference(data_dir())
