"""Output files shared by ``sce2g run`` and ``sce2g abc run``.

A results folder holds ``peaks.narrowPeak.gz``, ``elements.parquet``, ``genes.parquet``,
``pairs.parquet``, ``links/`` and ``qc.tsv.gz``, and the feature store files (see
:mod:`sce2g.store`). Text files are gzipped; Parquet tables keep full precision except the
model scores.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from sce2g import io
from sce2g.abc import io as abc_io

# columns of the pair table; with Hi-C also hic_contact and powerlaw_abc_score
PAIRS = [
    "chr", "start", "end", "element_id", "element_class", "element_activity", "gene_name",
    "gene_id", "gene_tss", "gene_expression", "gene_is_expressed", "promoter_activity_quantile",
    "distance", "is_self_promoter", "is_self_genic", "contact", "hic_contact", "abc_score",
    "powerlaw_abc_score",
]  # fmt: skip


def pairs(pred: pd.DataFrame) -> pd.DataFrame:
    """The columns of an ABC prediction table that are written, in order.

    Normalized signal columns (``element_*_normalized``, ``promoter_*_rpkm_quantile``) are kept;
    ``abc_numerator`` is ``element_activity * contact``.
    """
    signal = [c for c in pred if c.endswith("_normalized") or c.endswith("_rpkm_quantile")]
    order = [c for c in PAIRS if c in pred]
    return pred[order[:6] + signal + order[6:]]


def write_peaks(peaks: pd.DataFrame, root: Path) -> None:
    """``peaks.narrowPeak.gz``; peaks given as BED get the narrowPeak placeholders (``.``, -1)."""
    missing = {"name": ".", "score": 0, "strand": ".", "signal": -1, "pvalue": -1, "qvalue": -1}
    peaks = peaks.assign(**{k: v for k, v in missing.items() if k not in peaks})
    abc_io.write_bed(peaks[abc_io.NARROWPEAK], root / "peaks.narrowPeak.gz")


def write_links(links: pd.DataFrame, bedpe: pd.DataFrame, path: Path, threads=None) -> None:
    """Thresholded pairs as ``<path>.tsv.gz`` and ``<path>.bedpe.gz`` (for genome browsers)."""
    io.write_table(links, path.with_name(f"{path.name}.tsv.gz"), threads=threads)
    abc_io.write_bed(bedpe, path.with_name(f"{path.name}.bedpe.gz"))
