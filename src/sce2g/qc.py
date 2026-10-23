"""Per-cluster summaries: gene and element lists and prediction statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd

RNA_METRICS = {
    "mean_log_normalized_rna": "RNA_meanLogNorm",
    "RnaPseudobulkTPM": "RNA_pseudobulkTPM",
    "RnaDetectedPercent": "RNA_percentCellsDetected",
}


def expression_metrics(gene_expression: pd.DataFrame) -> pd.DataFrame:
    """Per-gene RNA metrics with the column names of the feature table."""
    out = gene_expression.rename(columns=RNA_METRICS).rename_axis("TargetGene").reset_index()
    return out[["TargetGene", *RNA_METRICS.values()]]


def gene_list(
    genes: pd.DataFrame,
    pred: pd.DataFrame,
    cluster: str,
    *,
    expression: pd.DataFrame | None = None,
    tpm_threshold: float = 0,
) -> pd.DataFrame:
    """ABC genes with their prediction features and whether they were considered.

    ``expression`` is :func:`expression_metrics` of the cluster, when it has RNA.
    """
    drop = [c for c in genes.columns if c in ("is_ue", "Expression", "cellType") or "RPKM" in c]
    cols = [c for c in ("normalizedATAC_prom", "ubiqExpressed") if c in pred]
    found = (
        pred[["TargetGene", "TargetGeneEnsembl_ID", *cols]]
        .drop_duplicates()
        .rename(columns={"TargetGene": "name", "TargetGeneEnsembl_ID": "Ensembl_ID"})
    )
    out = genes.drop(columns=drop)
    out["removed_by_promoter_activity"] = ~out["name"].isin(found["name"])
    out = out.merge(found, on=["name", "Ensembl_ID"], how="left")
    out["CellType"] = cluster
    if expression is None:
        out["considered_for_predictions"] = ~out["removed_by_promoter_activity"]
        return out
    out = out.merge(expression.rename(columns={"TargetGene": "name"}), on="name", how="left")
    tpm = out["RNA_pseudobulkTPM"]
    out["removed_by_TPM"] = tpm.notna() & (tpm < tpm_threshold)
    out["in_RNA_matrix"] = tpm.notna()
    out["considered_for_predictions"] = (
        ~out["removed_by_promoter_activity"] & ~out["removed_by_TPM"] & out["in_RNA_matrix"]
    )
    return out


def element_list(elements: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """ABC elements with their prediction features."""
    cols = [
        c for c in ("numNearbyEnhancers", "sumNearbyEnhancers", "normalizedATAC_enh") if c in pred
    ]
    found = pred[["chr", "start", "end", *cols]].drop_duplicates()
    return elements.merge(found, on=["chr", "start", "end"], how="left")


def stats(
    pred: pd.DataFrame,
    thresholded: pd.DataFrame,
    *,
    score_column: str = "E2G.Score.qnorm",
    cluster: str = "",
    model_name: str = "",
    fragment_count: int = 0,
    cell_count: int = 0,
    umi_count: int = 0,
) -> pd.DataFrame:
    """One row of prediction statistics; promoters are left out of the thresholded links."""
    links = thresholded[thresholded["class"] != "promoter"]
    elements = links[["chr", "start", "end"]].drop_duplicates()
    per_element = links.groupby(["chr", "start", "end"]).size()
    per_gene = links.groupby("TargetGene").size()
    distance = links["distanceToTSS"] if "distanceToTSS" in links else links["distance"]
    row = {
        "n_enh_elements": len(elements),
        "n_genes_with_enh": links["TargetGene"].nunique(),
        "n_enh_gene_links": len(links),
        "mean_genes_per_enh": per_element.mean() if len(per_element) else np.nan,
        "mean_enh_per_gene": per_gene.mean() if len(per_gene) else np.nan,
        "mean_dist_to_tss": distance.mean() if len(links) else np.nan,
        "mean_enh_width": (elements["end"] - elements["start"]).mean() if len(links) else np.nan,
        "n_genes_active_promoter": pred["TargetGene"].nunique(),
        "n_genes_not_expressed": pred.loc[pred[score_column] == 0, "TargetGene"].nunique(),
        "cluster": cluster,
        "model_name": model_name,
        "fragments_total": fragment_count,
        "cell_count": cell_count,
        "umi_count": umi_count,
    }
    return pd.DataFrame([row])
