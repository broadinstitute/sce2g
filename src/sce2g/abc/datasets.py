"""Example data in the reference directory (``examples/`` in :func:`abcmodel.reference.data_dir`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from abcmodel import reference


@dataclass(frozen=True)
class K562Chr22:
    """K562 chr22 example: DNase-seq and H3K27ac BAMs and an ATAC-seq tagAlign."""

    dhs: Path
    h3k27ac: Path
    atac: Path


def k562_chr22() -> K562Chr22:
    """The chr22 example data of the legacy ABC repository, from ``examples/chr22``.

    Use it with the reference genes and promoters restricted to chr22, as in the tutorials.
    """
    root = reference.data_dir() / "examples" / "chr22"
    files = {
        "dhs": "ENCFF860XAE.chr22.sorted.se.bam",
        "h3k27ac": "ENCFF790GFL.chr22.sorted.se.bam",
        "atac": "chr22.sorted.tagAlign.gz",
    }
    paths = {key: root / name for key, name in files.items()}
    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(
                f"example file {path} not found; set ABCMODEL_DATA to the reference directory "
                "(see the installation docs)"
            )
    return K562Chr22(**paths)
