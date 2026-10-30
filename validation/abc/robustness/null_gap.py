"""How far the far-cis Kendall null sits above the trans null, per dataset (trans or far-cis?).

python null_gap.py ROOT DATASET [DATASET ...]

From the per-gene null statistics of ROOT/DATASET/store/genes.parquet (predict.cluster with
kendall_null="both"): the paired gap of each gene's null mean, far-cis minus trans, overall (mean,
95% interval, mean gap in units of the trans null sd) and per chromosome (share of chromosomes with
a positive gap, the largest gap); the call cutoff of each null; and, from the specificity report
(ROOT/DATASET/specificity/distance.tsv.gz), the share of links above background at 1-5 Mb under
each null. Writes ROOT/null_gap.tsv and ROOT/null_gap_chromosomes.tsv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

LONG = "1M-5M"


def main(root, *datasets):
    root = Path(root)
    rows, chroms = [], []
    for dataset in datasets:
        genes = pd.read_parquet(root / dataset / "store" / "genes.parquet")
        genes = genes.dropna(subset=["kendall_null_mean_trans", "kendall_null_mean_far_cis"])
        gap = genes["kendall_null_mean_far_cis"] - genes["kendall_null_mean_trans"]
        unit = gap / genes["kendall_null_sd_trans"]
        by_chrom = gap.groupby(genes["chr"]).mean()
        chroms.append(by_chrom.rename("gap").reset_index().assign(dataset=dataset))
        row = {
            "dataset": dataset, "genes": len(gap), "gap": gap.mean(),
            "gap_low": gap.mean() - 1.96 * gap.std() / np.sqrt(len(gap)),
            "gap_high": gap.mean() + 1.96 * gap.std() / np.sqrt(len(gap)),
            "gap_in_null_sd": unit.mean(), "chromosomes_positive": (by_chrom > 0).mean(),
            "largest_chromosome_gap": by_chrom.max(),
            "cutoff_trans": genes["kendall_null_cutoff_trans"].iloc[0],
            "cutoff_far_cis": genes["kendall_null_cutoff_far_cis"].iloc[0],
        }  # fmt: skip
        report = root / dataset / "specificity" / "distance.tsv.gz"
        if report.exists():
            table = pd.read_csv(report, sep="\t")
            table = table[(table["peaks"] == "all") & (table["bin"] == LONG)].set_index("null")
            for null in ("trans", "far_cis"):
                row[f"above_1M_5M_{null}"] = table.loc[null, "above_background"]
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(root / "null_gap.tsv", sep="\t", index=False)
    pd.concat(chroms).to_csv(root / "null_gap_chromosomes.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(out.round(5).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
