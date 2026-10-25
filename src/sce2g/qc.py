"""Per-cluster summaries: gene and element lists and prediction statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sce2g.features import GENE

RNA_METRICS = ["rna_mean_log_norm", "rna_tpm", "rna_pct_cells"]


def expression_metrics(gene_expression: pd.DataFrame) -> pd.DataFrame:
    """Per-gene RNA metrics, keyed by ``gene_id``."""
    return gene_expression.rename_axis(GENE).reset_index()[[GENE, *RNA_METRICS]]


def gene_list(
    genes: pd.DataFrame, pred: pd.DataFrame, *, expression: pd.DataFrame | None = None
) -> pd.DataFrame:
    """ABC genes with their gene features and, with RNA, their RNA metrics.

    ``expression`` is :func:`expression_metrics` of the cluster.
    """
    cols = [c for c in ("gene_is_ubiquitous_uniform", "promoter_is_p2") if c in pred]
    out = genes.merge(pred[[GENE, *cols]].drop_duplicates(GENE), on=GENE, how="left")
    if expression is not None:
        out = out.merge(expression, on=GENE, how="left")
        out["gene_is_in_rna"] = out["rna_tpm"].notna()
    return out


def element_list(elements: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """ABC elements with their prediction features."""
    cols = [
        c for c in ("n_nearby_elements", "nearby_activity", "element_atac_normalized") if c in pred
    ]
    found = pred[["chr", "start", "end", *cols]].drop_duplicates()
    return elements.merge(found, on=["chr", "start", "end"], how="left")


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
    """One row of prediction statistics; promoters are left out of the thresholded links."""
    links = thresholded[thresholded["element_class"] != "promoter"]
    elements = links[["chr", "start", "end"]].drop_duplicates()
    per_element = links.groupby(["chr", "start", "end"]).size()
    per_gene = links.groupby(GENE).size()
    distance = links["distance"]
    row = {
        "n_enh_elements": len(elements),
        "n_genes_with_enh": links[GENE].nunique(),
        "n_enh_gene_links": len(links),
        "mean_genes_per_enh": per_element.mean() if len(per_element) else np.nan,
        "mean_enh_per_gene": per_gene.mean() if len(per_gene) else np.nan,
        "mean_dist_to_tss": distance.mean() if len(links) else np.nan,
        "mean_enh_width": (elements["end"] - elements["start"]).mean() if len(links) else np.nan,
        "n_genes_active_promoter": pred[GENE].nunique(),
        "n_genes_not_expressed": pred.loc[pred[score_column] == 0, GENE].nunique(),
        "cluster": cluster,
        "model_name": model_name,
        "fragments_total": fragment_count,
        "cell_count": cell_count,
        "umi_count": umi_count,
    }
    return pd.DataFrame([row])
