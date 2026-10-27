"""Tables derived from a results folder, on demand (``sce2g export``).

These replace the legacy files that repeated the pairs: the feature table and predictions of a
model, the gene statistics, the variant-overlap table and BED files of elements and genes.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from sce2g import model as _model
from sce2g.abc import io, score
from sce2g.store import Store

TABLES = ("predictions", "features", "gene-stats", "variant-overlap", "elements-bed", "genes-bed")


def predictions(root, model: str | _model.Model) -> pd.DataFrame:
    """All pairs with the features and scores of ``model``, as in ``scores/`` and ``links/``."""
    model = model if isinstance(model, _model.Model) else _model.Model.load(model)
    return _model.predict(Store(root).table(model.scoring_table, model.params), model)


def features(root, model: str | _model.Model) -> pd.DataFrame:
    """All pairs with the features of ``model``."""
    model = model if isinstance(model, _model.Model) else _model.Model.load(model)
    return Store(root).table(model.feature_table, model.params)


def gene_stats(root, threshold: float, score_column: str = "abc_score") -> pd.DataFrame:
    """Per gene: expression flag, missing scores, elements and distal links (legacy ABC)."""
    return score.gene_stats(_pairs(root), threshold, score_column)


def variant_overlap(root, chrom_sizes, score_column: str = "abc_score") -> pd.DataFrame:
    """Lenient ABC predictions with elements shrunk by 150 bp (legacy ABC)."""
    return score.variant_overlap(_pairs(root), chrom_sizes, score_column=score_column)


def elements_bed(root) -> pd.DataFrame:
    """Elements as BED (``chr``, ``start``, ``end``, ``element_id``)."""
    return pd.read_parquet(Path(root) / "elements.parquet")[["chr", "start", "end", "element_id"]]


def genes_bed(root) -> pd.DataFrame:
    """Gene bodies as BED6."""
    genes = pd.read_parquet(Path(root) / "genes.parquet")
    return genes.assign(score=0)[["chr", "start", "end", "gene_name", "score", "strand"]]


def table(root, name: str, *, model=None, threshold=None, score_column=None) -> pd.DataFrame:
    """Table ``name`` (one of :data:`TABLES`) of a results folder."""
    if name in ("predictions", "features"):
        if model is None:
            raise ValueError(f"{name} needs a model")
        return (predictions if name == "predictions" else features)(root, model)
    if name == "gene-stats":
        if threshold is None:
            raise ValueError("gene-stats needs a threshold")
        return gene_stats(root, threshold, score_column or "abc_score")
    if name == "variant-overlap":
        sizes = Store(root).provenance.get("chrom_sizes") or _chrom_sizes()
        return variant_overlap(root, sizes, score_column or "abc_score")
    if name == "elements-bed":
        return elements_bed(root)
    if name == "genes-bed":
        return genes_bed(root)
    raise ValueError(f"unknown table {name!r}; one of {', '.join(TABLES)}")


def _pairs(root) -> pd.DataFrame:
    return pd.read_parquet(Path(root) / "pairs.parquet")


def _chrom_sizes():
    from sce2g import reference

    return io.read_chrom_sizes(reference.load().chrom_sizes)
