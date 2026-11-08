"""Reference files (gene annotation, chromosome sizes, exclusion list, models, ...) in a local directory.

The files are not part of the package. They are read from ``$SCE2G_DATA``, else from
``/scratch/$USER/reference/sce2g`` when it exists, else from ``$XDG_CACHE_HOME/sce2g``
(``~/.cache/sce2g``).
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

GENOMES = ("hg38",)
SCRATCH = Path("/scratch") / os.environ.get("USER", "") / "reference" / "sce2g"


def data_dir() -> Path:
    """Directory of the reference files."""
    if os.environ.get("SCE2G_DATA"):
        return Path(os.environ["SCE2G_DATA"])
    if SCRATCH.is_dir():
        return SCRATCH
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "sce2g"


@dataclass(frozen=True)
class Reference:
    """Reference files of one genome build; each path is checked when it is used."""

    genome: str
    root: Path

    def _file(self, relative: str) -> Path:
        path = self.root / relative
        if not path.exists():
            raise FileNotFoundError(
                f"reference file {path} not found; set SCE2G_DATA to the reference directory "
                "(see the installation docs)"
            )
        return path

    @property
    def chrom_sizes(self) -> Path:
        """Chromosome sizes."""
        return self._file(f"{self.genome}/chrom_sizes.tsv")

    @property
    def genes(self) -> Path:
        """Gene bodies (gene BED with Ensembl IDs)."""
        return self._file(f"{self.genome}/genes.bed.gz")

    @property
    def tss(self) -> Path:
        """TSS ± 250 bp regions."""
        return self._file(f"{self.genome}/tss500bp.bed.gz")

    @property
    def genome_fasta(self) -> Path:
        """Genome sequence (FASTA with its samtools faidx index)."""
        return self._file(f"{self.genome}/genome.fa")

    @property
    def exclusion_list(self) -> Path:
        """Regions excluded from candidate elements."""
        return self._file(f"{self.genome}/exclusion_list.bed.gz")

    @property
    def qnorm(self) -> Path:
        """Reference for quantile normalization of element signal (K562)."""
        return self._file("qnorm_K562.tsv")

    @property
    def ubiquitous_genes(self) -> Path:
        """Ubiquitously expressed genes."""
        return self._file("ubiquitous_genes.txt")

    @property
    def thresholds(self) -> Path:
        """Recommended ABC score thresholds."""
        return self._file("abc_thresholds.tsv")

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
        """Directory of the E2G models, one folder each."""
        return self._file("models")

    @property
    def examples(self) -> Path:
        """Directory of the example data."""
        return self._file("examples")


def load(genome: str = "hg38") -> Reference:
    """The reference files of ``genome`` in :func:`data_dir`."""
    if genome not in GENOMES:
        raise ValueError(f"unknown genome {genome!r}; available: {', '.join(GENOMES)}")
    return Reference(genome, data_dir())


GENE_TYPES = ("protein_coding", "lncRNA")
GENCODE = "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human"


def gencode_url(release: int | str, genome: str = "hg38") -> str:
    """URL of the GENCODE basic annotation GTF of ``release`` for ``genome``."""
    if genome != "hg38":
        raise ValueError(f"no GENCODE release for genome {genome!r}")
    return f"{GENCODE}/release_{release}/gencode.v{release}.basic.annotation.gtf.gz"


def fetch(url: str, cache: str | Path | None = None) -> Path:
    """Download ``url`` once into ``cache`` (default: ``downloads`` in :func:`data_dir`)."""
    import pooch

    path = cache or data_dir() / "downloads"
    return Path(pooch.retrieve(url, known_hash=None, path=path, progressbar=False))


def genes_from_gtf(path: str | Path, gene_types: Sequence[str] = GENE_TYPES) -> pd.DataFrame:
    """Genes of a GENCODE GTF in the gene BED format of :func:`sce2g.abc.io.read_genes`.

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
    if gtf.empty:
        raise ValueError(f"{path}: no gene of types {list(gene_types)}")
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
            "gene_name": unique["gene_name"],
            "score": 0,
            "strand": unique["strand"],
            "gene_id": unique["gene_id"].str.split(".").str[0],
            "gene_type": unique["gene_type"],
        }
    ).reset_index(drop=True)
    out.attrs["duplicates_dropped"] = len(genes) - len(unique)
    return out


def tss_regions(genes: pd.DataFrame, width: int = 500) -> pd.DataFrame:
    """``width`` bp around each gene's TSS (``start`` on +, ``end`` on -), as ``tss500bp.bed.gz``."""
    tss = genes["start"].where(genes["strand"] != "-", genes["end"])
    out = genes.copy()
    out["start"] = np.maximum(tss - width // 2, 0)
    out["end"] = tss + width // 2
    return out
