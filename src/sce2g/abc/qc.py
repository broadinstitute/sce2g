"""Quality-control metrics."""

from __future__ import annotations

import csv
from collections.abc import Sequence

import numpy as np
import pandas as pd


def prediction_metrics(
    pred: pd.DataFrame, chrom_order: Sequence[str]
) -> tuple[dict[str, float], dict[str, pd.Series]]:
    """Summary statistics of thresholded predictions, and the per-gene/element/chromosome counts."""
    per_gene = pred.groupby("TargetGeneEnsembl_ID").size()
    per_element = pred.groupby(["chr", "start", "end"]).size()
    per_chrom = pred.groupby("chr").size()
    per_chrom = per_chrom.reindex([c for c in chrom_order if c in per_chrom.index])
    distance = pred["distance"][pred["distance"] > 0].to_numpy()
    if not len(distance):
        distance = np.array([np.nan])
    metrics = {
        "MedianEnhPerGene": per_gene.median(),
        "StdEnhPerGene": per_gene.std(),
        "MedianGenePerEnh": per_element.median(),
        "StdGenePerEnh": per_element.std(),
        "MeanEnhPerGene": per_gene.mean(),
        "MeanGenePerEnh": per_element.mean(),
        "MedianEGDist": np.median(distance),
        "MeanEGDist": np.mean(distance),
        "StdEGDist": np.std(distance),
        "NumEnhancersPerChrom": per_chrom.median(),
        "MeanEnhancersPerChrom": per_chrom.mean(),
        "NumEnhancers": len(pred[["chr", "start", "end"]].drop_duplicates()),
        "EG10th": np.percentile(distance, 10),
        "EG90th": np.percentile(distance, 90),
    }
    tables = {
        "EnhancerPerGene": per_gene,
        "GenesPerEnhancer": per_element,
        "EnhancerGenePairsPerChrom": per_chrom,
    }
    return metrics, tables


def region_metrics(peaks: pd.DataFrame, candidates: pd.DataFrame) -> dict[str, float]:
    """Number and width statistics of peaks and candidate regions."""
    peak_width = peaks["end"] - peaks["start"]
    cand_width = candidates["end"] - candidates["start"]
    return {
        "NumPeaks": len(peak_width),
        "MedWidth": peak_width.median(),
        "MeanWidth": peak_width.mean(),
        "StdWidth": peak_width.std(),
        "NumCandidate": len(cand_width),
        "MedWidthCandidate": cand_width.median(),
        "MeanWidthCandidate": cand_width.mean(),
        "StdWidthCandidate": cand_width.std(),
    }


def count_metrics(
    enhancers: pd.DataFrame, genes: pd.DataFrame, assays: Sequence[str]
) -> dict[str, float]:
    """Total reads of the first file of each assay over elements, promoters and gene bodies."""
    out = {}
    for assay in assays:
        cols = [
            c for c in enhancers.columns if c.startswith(f"{assay}.") and c.endswith(".readCount")
        ]
        if not cols:
            continue
        col = cols[0]
        out[f"countsEnhancers_{assay}"] = enhancers[col].sum()
        out[f"countsGeneTSS_{assay}"] = genes[f"{col}.TSS1Kb"].sum()
        out[f"countsGenes_{assay}"] = genes[col].sum()
    return out


def write_summary(metrics: dict[str, float], path) -> None:
    """Write metrics as a two-column table without header."""
    with open(path, "w", newline="") as f:
        csv.writer(f, delimiter="\t").writerows(metrics.items())
