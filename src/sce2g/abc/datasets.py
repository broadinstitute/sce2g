"""Example data, downloaded on first use."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

_BASE = (
    "https://raw.githubusercontent.com/broadinstitute/ABC-Enhancer-Gene-Prediction/"
    "92ac503/example_chr/chr22/"
)
_FILES = {
    "ENCFF860XAE.chr22.sorted.se.bam": "15268b4fc6827144d5c66b475c0b8bbc96b78808f7e00695355880eff5a08615",
    "ENCFF860XAE.chr22.sorted.se.bam.bai": "d35511c412755b51719a9e9eda184997d2bb67fdaee639fe6424b548691bbca5",
    "ENCFF790GFL.chr22.sorted.se.bam": "80082af290c4f8ce5ba00a654e8a8c15fd92781243020cab4b95c611c70f9a6a",
    "ENCFF790GFL.chr22.sorted.se.bam.bai": "08aff3f6aeffeeb7c007d01da63a98e572deff25a7403fb87ef37a8be9383297",
    "chr22.sorted.tagAlign.gz": "8dc0c62697d43e92c8b53dcc65ea388f9553d4f47aad9909fa6d88bd9988c312",
    "chr22.sorted.tagAlign.gz.tbi": "308021e00d96a67755170afb07a62e05b1aef44d5e7c7465bf3353d86e11072b",
    "RefSeqCurated.170308.bed.CollapsedGeneBounds.chr22.hg38.bed": "f54f11fc31b9f84ae054755a683cbc02f4fb7fd499347c4f59a1c4572c703f34",
    "RefSeqCurated.170308.bed.CollapsedGeneBounds.chr22.hg38.TSS500bp.bed": "f5a28ad31c3972b453037d969b33066615ee157fe60f2e2e5abf6139e7bad9c4",
}


@dataclass(frozen=True)
class K562Chr22:
    """K562 chr22 example: DNase-seq and H3K27ac BAMs, ATAC-seq tagAlign, genes and promoters."""

    dhs: Path
    h3k27ac: Path
    atac: Path
    genes: Path
    tss: Path


def k562_chr22(cache: str | os.PathLike | None = None) -> K562Chr22:
    """Download (once) the chr22 example data of the ABC repository.

    Files are cached in ``cache``, ``$ABCMODEL_DATA`` or the user cache directory.
    """
    import pooch

    fetcher = pooch.create(
        path=cache or os.environ.get("ABCMODEL_DATA") or pooch.os_cache("abcmodel"),
        base_url=_BASE,
        registry={name: f"sha256:{digest}" for name, digest in _FILES.items()},
    )
    paths = {name: Path(fetcher.fetch(name)) for name in _FILES}
    return K562Chr22(
        dhs=paths["ENCFF860XAE.chr22.sorted.se.bam"],
        h3k27ac=paths["ENCFF790GFL.chr22.sorted.se.bam"],
        atac=paths["chr22.sorted.tagAlign.gz"],
        genes=paths["RefSeqCurated.170308.bed.CollapsedGeneBounds.chr22.hg38.bed"],
        tss=paths["RefSeqCurated.170308.bed.CollapsedGeneBounds.chr22.hg38.TSS500bp.bed"],
    )
