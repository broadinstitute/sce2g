"""Plots."""

from __future__ import annotations

import numpy as np
import pandas as pd


def distribution(values: pd.Series, title: str, xlabel: str, *, ax=None, bins: int = 50):
    """Histogram with mean and median lines."""
    import matplotlib.pyplot as plt

    ax = ax or plt.figure().gca()
    ax.hist(values, bins=bins, color="#4C72B0")
    mean, median = values.mean(), values.median()
    ax.axvline(mean, color="red", label=f"Mean={mean:.3f}")
    ax.axvline(median, color="green", label=f"Median={median:.3f}")
    ax.set(title=title, xlabel=xlabel, ylabel="Count")
    ax.legend()
    return ax


def per_chromosome(counts: pd.Series, title: str, *, ax=None):
    """Horizontal bar chart of counts per chromosome."""
    import matplotlib.pyplot as plt

    ax = ax or plt.figure().gca()
    ax.barh(counts.index.astype(str), counts.to_numpy(), color="#4C72B0")
    ax.invert_yaxis()
    ax.set(title=title, xlabel="Number of E-G pairs", ylabel="Chromosome")
    return ax


def contact_vs_distance(
    pred: pd.DataFrame,
    gamma: float,
    scale: float,
    *,
    ax=None,
    max_points: int = 10_000,
    seed: int = 0,
):
    """Hi-C contact against distance (log-log) with the powerlaw fit, for 10 kb to 1 Mb pairs."""
    import matplotlib.pyplot as plt

    ax = ax or plt.figure().gca()
    df = pred[
        (pred["distance"] > 10_000) & (pred["distance"] < 1_000_000) & (pred["hic_contact"] > 0)
    ]
    df = df.sample(min(max_points, len(df)), random_state=seed)
    x, y = np.log(df["distance"]), np.log(df["hic_contact"])
    ax.scatter(x, y, s=2, alpha=0.3)
    grid = np.linspace(x.min(), x.max(), 100) if len(x) else np.array([])
    ax.plot(grid, scale - gamma * grid, color="red", label="Powerlaw")
    ax.set(title="E-G pair Hi-C powerlaw fit", xlabel="ln(distance)", ylabel="ln(hic_contact)")
    ax.legend()
    return ax


def qc_report(pred, regions_table, chrom_order, path, *, gamma=None, scale=None) -> None:
    """Write the QC plots of a run to a PDF."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(path) as pdf:
        per_gene = pred.groupby("TargetGeneEnsembl_ID").size()
        per_element = pred.groupby(["chr", "start", "end"]).size()
        per_chrom = pred.groupby("chr").size()
        per_chrom = per_chrom.reindex([c for c in chrom_order if c in per_chrom.index])
        width = regions_table["end"] - regions_table["start"]
        distance = pred["distance"][pred["distance"] > 0]
        for draw in (
            lambda ax: distribution(
                per_gene, "Number of enhancers per gene", "Enhancers per gene", ax=ax
            ),
            lambda ax: distribution(
                per_element, "Number of genes per enhancer", "Genes per enhancer", ax=ax
            ),
            lambda ax: per_chromosome(per_chrom, "Enhancer-gene pairs per chromosome", ax=ax),
            lambda ax: distribution(
                np.log10(distance), "Enhancer-gene distance", "log10 distance", ax=ax
            ),
            lambda ax: distribution(width, "Width of candidate regions", "Width", ax=ax),
        ):
            fig, ax = plt.subplots()
            draw(ax)
            pdf.savefig(fig)
            plt.close(fig)
        if "hic_contact" in pred and gamma is not None:
            fig, ax = plt.subplots()
            contact_vs_distance(pred, gamma, scale, ax=ax)
            pdf.savefig(fig)
            plt.close(fig)
