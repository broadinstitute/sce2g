"""Per-cluster prediction statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sce2g.features import GENE


def stats(
    pred: pd.DataFrame,
    thresholded: pd.DataFrame,
    *,
    score_column: str = "e2g_score_qnorm",
    cluster: str = "",
    model_name: str = "",
    fragment_count: int = 0,
    cell_count: int = 0,
    umi_count: int = 0,
) -> pd.DataFrame:
    """One row of prediction statistics; ``distal`` statistics leave out promoter links."""
    links = thresholded[thresholded["element_class"] != "promoter"]
    elements = links[["chr", "start", "end"]].drop_duplicates()
    per_element = links.groupby(["chr", "start", "end"]).size()
    per_gene = links.groupby(GENE).size()
    distance = links["distance"]
    row = {
        "sample": cluster,
        "model": model_name,
        "n_fragments": fragment_count,
        "n_cells": cell_count,
        "n_umis": umi_count,
        "n_distal_links": len(links),
        "n_distal_elements": len(elements),
        "n_distal_genes": links[GENE].nunique(),
        "mean_genes_per_distal_element": per_element.mean() if len(per_element) else np.nan,
        "mean_distal_elements_per_gene": per_gene.mean() if len(per_gene) else np.nan,
        "mean_distal_distance": distance.mean() if len(links) else np.nan,
        "mean_distal_element_width": (
            (elements["end"] - elements["start"]).mean() if len(links) else np.nan
        ),
        "n_genes_active_promoter": pred[GENE].nunique(),
        "n_genes_not_expressed": pred.loc[pred[score_column] == 0, GENE].nunique(),
    }
    return pd.DataFrame([row])
