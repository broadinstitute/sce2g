"""Agreement between the two barcode halves, for single calls and consensus elements.

python halves.py OUT DATASET

Each method gives one ABC per barcode half: `single` (the half's own MACS3 call, abc_pairs.py)
and `consensus` (consensus.py). For each method: AUPRC of each half on the CRISPR pairs (max over
the overlapping elements), and half against half: Spearman correlation and median |log2 ratio| of
the CRISPR pair scores, and agreement of the top links (as many as the paper's peaks give above
0.013). Writes OUT/DATASET/metrics/halves.tsv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from common import CRISPR, REFERENCE, ROOT
from metrics import EPSILON, THRESHOLD, agreement, links, site_scores
from scipy.stats import spearmanr

from sce2g import evaluate, reference, train
from sce2g.abc import io

METHODS = {"single": "abc/abc/{half}", "consensus": "abc/consensus/{half}"}


def expressed(path: Path) -> pd.DataFrame:
    pairs = pd.read_parquet(path)
    return pairs[pairs["gene_is_expressed"].astype(bool)]


def main(out, dataset):
    out = Path(out)
    crispr = train.read_crispr(ROOT / CRISPR)
    genes = io.read_genes(reference.load().tss)
    paper = expressed(out / dataset / "abc/abc" / f"{REFERENCE}.pairs.parquet")
    above = paper[paper["abc_score"] > THRESHOLD]
    n_links = len(links(above, len(above)))
    frame = pd.DataFrame({"Regulated": site_scores(paper, crispr, genes, "max")["Regulated"]})
    tops = {}
    for method, pattern in METHODS.items():
        for half in ("half_a", "half_b"):
            pairs = expressed(out / dataset / f"{pattern.format(half=half)}.pairs.parquet")
            frame[f"{method}|{half}"] = site_scores(pairs, crispr, genes, "max")["abc_score"]
            tops[method, half] = links(pairs, n_links)
    frame = frame.fillna(0)
    bench = evaluate.benchmark(frame.reset_index(), [c for c in frame if c != "Regulated"])
    bench = bench.set_index("score")
    rows = []
    for method in METHODS:
        a, b = frame[f"{method}|half_a"], frame[f"{method}|half_b"]
        rows.append({
            "method": method,
            "auprc_a": bench.loc[f"{method}|half_a", "AUPRC"],
            "auprc_b": bench.loc[f"{method}|half_b", "AUPRC"],
            "spearman": spearmanr(a, b).statistic,
            "median_abs_log2": float(np.median(np.abs(np.log2((a + EPSILON) / (b + EPSILON))))),
            "links_agree": agreement(tops[method, "half_a"], tops[method, "half_b"]),
        })  # fmt: skip
    table = pd.DataFrame(rows)
    folder = out / dataset / "metrics"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "halves.tsv", sep="\t", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
