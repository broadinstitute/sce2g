"""Quality-control metrics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def link_metrics(links: pd.DataFrame, chrom_order: Sequence[str]) -> dict[str, float]:
    """Summary statistics of thresholded pairs."""
    per_gene = links.groupby("gene_id").size()
    per_element = links.groupby(["chr", "start", "end"]).size()
    per_chrom = links.groupby("chr").size()
    per_chrom = per_chrom.reindex([c for c in chrom_order if c in per_chrom.index])
    distance = links["distance"][links["distance"] > 0].to_numpy()
    if not len(distance):
        distance = np.array([np.nan])
    return {
        "n_links": len(links),
        "n_linked_elements": len(per_element),
        "n_linked_genes": len(per_gene),
        "mean_elements_per_gene": per_gene.mean(),
        "median_elements_per_gene": per_gene.median(),
        "sd_elements_per_gene": per_gene.std(),
        "mean_genes_per_element": per_element.mean(),
        "median_genes_per_element": per_element.median(),
        "sd_genes_per_element": per_element.std(),
        "mean_links_per_chrom": per_chrom.mean(),
        "median_links_per_chrom": per_chrom.median(),
        "mean_distance": np.mean(distance),
        "median_distance": np.median(distance),
        "sd_distance": np.std(distance),
        "distance_10th_percentile": np.percentile(distance, 10),
        "distance_90th_percentile": np.percentile(distance, 90),
    }


def region_metrics(peaks: pd.DataFrame, elements: pd.DataFrame) -> dict[str, float]:
    """Number and width statistics of peaks and candidate elements."""
    peak_width = peaks["end"] - peaks["start"]
    width = elements["end"] - elements["start"]
    return {
        "n_peaks": len(peak_width),
        "mean_peak_width": peak_width.mean(),
        "median_peak_width": peak_width.median(),
        "sd_peak_width": peak_width.std(),
        "n_elements": len(width),
        "mean_element_width": width.mean(),
        "median_element_width": width.median(),
        "sd_element_width": width.std(),
    }


def count_metrics(
    elements: pd.DataFrame, genes: pd.DataFrame, assays: Sequence[str]
) -> dict[str, float]:
    """Total reads of each assay over elements, promoters and gene bodies."""
    out = {}
    for assay in (a.lower() for a in assays):
        if f"element_{assay}_reads" not in elements:
            continue
        out[f"element_{assay}_reads"] = elements[f"element_{assay}_reads"].sum()
        out[f"promoter_{assay}_reads"] = genes[f"promoter_{assay}_reads"].sum()
        out[f"gene_{assay}_reads"] = genes[f"gene_{assay}_reads"].sum()
    return out
