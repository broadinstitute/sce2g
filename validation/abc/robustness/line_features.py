"""Each feature alone on each line's CRISPR pairs: AUROC overall and at 10-50 kb, and its median log.

python line_features.py ROOT OUT_TSV

K562_Xu is scored on the training CRISPR pairs (what the models learn from), the lines on their
validation CRISPR pairs (as celltypes.py). A CRISPR pair takes the max over overlapping pairs of
the same gene, 0 without one. "log" is the model's transform, log(|x| + 0.01), median over the
CRISPR pairs with an element, so the K562 and line columns show shifts in scale.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from common import CRISPR, ROOT
from scipy.stats import mannwhitneyu
from validation import VALIDATION

from sce2g import evaluate, reference, train
from sce2g.abc import io
from sce2g.store import Store

COLS = [
    "abc_score",
    "arc_e2g_score",
    "kendall",
    "contact",
    "abc_h3k27ac",
    "arc_h3k27ac",
    "h3k27ac",
    "h3k4me1",
    "h3k4me3",
    "h3k27me3",
    "ctcf_signal",
    "ctcf_peak",
    "element_ctcf_motif_odds",
    "access_dispersion",
    "n_tss_between",
    "promoter_atac_rpkm_quantile",
    "n_nearby_elements",
    "gene_is_ubiquitous_uniform",
]
KEYS = ["chr", "start", "end", "gene_id"]


def auroc(y, s):
    return mannwhitneyu(s[y], s[~y]).statistic / (y.sum() * (~y).sum())


def main(root, out):
    genes = io.read_genes(reference.load().tss)
    screens = train.read_crispr(ROOT / VALIDATION).rename(columns={"Dataset": "dataset"})
    truths = {"K562_Xu": train.read_crispr(ROOT / CRISPR)}
    for line in ("GM12878", "HCT116", "WTC11_c5", "WTC11_d0"):
        truths[line] = screens[screens["CellType"] == line.split("_")[0]]
    rows = []
    for line, truth in truths.items():
        store = Store(Path(root) / line / "store")
        keys = pd.read_parquet(store.root / "pairs.parquet", columns=KEYS)
        hits = evaluate.crispr_scores(
            pd.concat([keys, store.features(COLS)], axis=1), truth, genes, COLS
        )
        y = hits["Regulated"].astype(bool).to_numpy()
        dist = (
            ((hits["chromStart"] + hits["chromEnd"]) / 2 - (hits["startTSS"] + hits["endTSS"]) / 2)
            .abs()
            .to_numpy()
        )
        band = (dist >= 1e4) & (dist < 5e4)
        found = hits["abc_score"].notna().to_numpy()
        print(
            f"{line}: {len(y)} pairs, {y.sum()} positive; positives <10k {np.mean(dist[y] < 1e4):.2f},"
            f" 10-50k {np.mean(band[y]):.2f}, >=50k {np.mean(dist[y] >= 5e4):.2f};"
            f" with an element: positives {found[y].mean():.2f}, negatives {found[~y].mean():.2f}"
        )
        for c in COLS:
            s = hits[c].fillna(0).to_numpy(float)
            rows.append(
                {
                    "line": line,
                    "feature": c,
                    "auroc": auroc(y, s),
                    "auroc_10_50k": auroc(y[band], s[band])
                    if 0 < y[band].sum() < band.sum()
                    else np.nan,
                    "log_median": np.median(np.log(np.abs(s[found]) + 0.01)),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(out, sep="\t", index=False)
    pd.set_option("display.width", 250)
    for value in ("auroc", "auroc_10_50k", "log_median"):
        print(f"== {value}")
        print(
            table.pivot(index="feature", columns="line", values=value)
            .loc[COLS]
            .round(3)
            .to_string()
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
