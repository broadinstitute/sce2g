"""Output files shared by ``sce2g run`` and ``sce2g abc run``.

A results folder is a feature store (:mod:`sce2g.store`: ``pairs.parquet``, ``elements.parquet``,
``genes.parquet``, ``tss.parquet``, ``kendall.parquet`` with RNA, ``features/`` and
``provenance.json``) with also ``peaks.narrowPeak.gz``, ``scores/<model>.parquet`` (E2G models),
``links/<model>.tsv.gz`` and ``.bedpe.gz`` (``links/abc.*`` for ABC), ``qc.tsv.gz`` and, with the
specificity report, ``specificity/distance.tsv.gz`` and ``specificity/peaks.parquet``. Text files
are gzipped; Parquet tables keep full precision except the model scores.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from sce2g import io
from sce2g.abc import io as abc_io

# tables of the Kendall specificity report (sce2g.background.report)
SPECIFICITY = {"distance": "specificity/distance.tsv.gz", "peaks": "specificity/peaks.parquet"}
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


def bedpe(links: pd.DataFrame, score_column: str) -> pd.DataFrame:
    """Element-gene links as bedpe rows named ``<gene_name>|<element_id>``."""
    links = links.drop_duplicates()
    return pd.DataFrame(
        {
            "chr1": links["chr"],
            "x1": links["start"],
            "x2": links["end"],
            "chr2": links["chr"],
            "y1": links["gene_tss"],
            "y2": links["gene_tss"],
            "name": links["gene_name"] + "|" + links["element_id"],
            "score": links[score_column],
            "strand1": ".",
            "strand2": ".",
        }
    )


def write_links(links: pd.DataFrame, score_column: str, path: Path, threads=None) -> None:
    """Thresholded pairs as ``<path>.tsv.gz`` and ``<path>.bedpe.gz`` (for genome browsers)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    io.write_table(links, path.with_name(f"{path.name}.tsv.gz"), threads=threads)
    abc_io.write_bed(bedpe(links, score_column), path.with_name(f"{path.name}.bedpe.gz"))


def write_specificity(tables: Mapping[str, pd.DataFrame] | None, root: Path) -> None:
    """The tables of the specificity report; without them, removes those of an earlier run."""
    for name, path in SPECIFICITY.items():
        if tables is None:
            (root / path).unlink(missing_ok=True)
        else:
            io.write_table(tables[name], root / path)
