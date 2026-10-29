"""One table of the metrics summaries of every screened variant of a dataset.

python collect.py OUT DATASET

Reads OUT/DATASET/metrics/abc+VARIANT.summary.tsv (metrics.py run with the baseline first) and
prints, per variant and aggregation, the AUPRC on the paper's peaks and its paired difference from
the baseline, the AUPRC range over the other element sets, and the agreement with the paper peaks'
scores (Spearman, median |log2 ratio|, top links), next to the baseline's own values.
"""

import sys
from pathlib import Path

import pandas as pd


def main(out, dataset):
    folder = Path(out) / dataset / "metrics"
    tables = [pd.read_csv(p, sep="\t") for p in sorted(folder.glob("abc+*.summary.tsv"))]
    if not tables:
        raise SystemExit(f"no summaries in {folder}")
    table = pd.concat(tables).drop_duplicates(["variant", "aggregate"])
    table = table.sort_values(["aggregate", "variant"])
    columns = ["aggregate", "variant", "auprc_paper_peaks", "delta_paper_peaks", "auprc_min",
               "auprc_max", "auprc_range", "spearman", "median_abs_log2", "links_agree"]  # fmt: skip
    pd.set_option("display.width", 250)
    print(table[[c for c in columns if c in table]].round(4).to_string(index=False))
    table.to_csv(folder / "collected.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
