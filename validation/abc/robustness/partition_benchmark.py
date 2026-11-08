"""Bounds on what sharing an element's effect among its genes can add (partition_plan.md, step 0).

python partition_benchmark.py PAIRS_PARQUET [SCORE ...]

PAIRS_PARQUET holds the CRISPR pairs with held-out scores written by accuracy.py; SCORE are its
score columns (default: every feature set, without and with the gate). Elements are the CRISPR
elements (chrom, chromStart, chromEnd). Per scored dataset (`store`), distance band (accuracy.BANDS)
and score, the AUPRC of:
- `full`: all pairs;
- `gene_oracle`: the negatives of elements with a positive set to 0;
- `choice_oracle`: also the positives of those elements given their element's best score (the
  ceiling of choosing the right genes of the functional elements);
- `element_oracle`: the pairs of elements without a positive set to 0 (the ceiling of knowing which
  elements are functional);
- `conditioned` and `reconditioned`: the pairs of elements with a positive and at least two tested
  genes, as Valgardson et al. 2026, with the scores and with p_i / (1 - prod_j (1 - p_j)) over the
  element's pairs.
Elements are conditioned and reconditioned over all their pairs, before the bands. Deltas are from
`full` or `conditioned`, with paired bootstrap intervals (evaluate.benchmark). Writes the table next
to PAIRS_PARQUET as .partition.tsv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from accuracy import BANDS

from sce2g import evaluate

ELEMENT = ["chrom", "chromStart", "chromEnd"]


def recondition(scores: pd.Series, element: pd.Series) -> np.ndarray:
    """p_i / (1 - prod_j (1 - p_j)) over the pairs j of each element; 0 where all its p are 0."""
    some = 1 - (1 - scores).groupby(element).transform("prod")
    return np.where(some > 0, scores / some.where(some > 0, 1), 0.0)


def variants(pairs: pd.DataFrame, score: str) -> pd.DataFrame:
    """The pairs with the six scores of the module docstring, and `is_conditioned`."""
    element = pairs.groupby(ELEMENT).ngroup()
    y = pairs["Regulated"].astype(bool)
    has_positive = y.groupby(element).transform("any")
    n_genes = element.map(element.value_counts())
    s = pairs[score].fillna(0)
    best = s.groupby(element).transform("max")
    out = pairs[["Regulated", "distance"]].copy()
    out["is_conditioned"] = has_positive & (n_genes >= 2)
    out["full"] = s
    out["gene_oracle"] = s.where(~has_positive | y, 0.0)
    out["choice_oracle"] = out["gene_oracle"].where(~(has_positive & y), best)
    out["element_oracle"] = s.where(has_positive, 0.0)
    out["conditioned"] = s
    out["reconditioned"] = recondition(s, element)
    return out


def main(path, *scores):
    path = Path(path)
    pairs = pd.read_parquet(path)
    known = {"store", "dataset", "name", *ELEMENT, "gene_id", "Regulated", "distance"}
    scores = scores or [c for c in pairs if c not in known]
    rows = []
    for store, part in pairs.groupby("store", sort=False):
        for score in scores:
            frame = variants(part.reset_index(drop=True), score)
            bands = [("all", frame)] + [
                (band, frame[(frame["distance"] >= lo) & (frame["distance"] < hi)])
                for band, (lo, hi) in BANDS.items()
            ]
            for band, sub in bands:
                parts = [
                    evaluate.benchmark(
                        sub, ["full", "gene_oracle", "choice_oracle", "element_oracle"]
                    )
                ]
                cond = sub[sub["is_conditioned"]]
                if cond["Regulated"].nunique() == 2:  # both outcomes
                    parts.append(evaluate.benchmark(cond, ["conditioned", "reconditioned"]))
                bench = pd.concat(parts, ignore_index=True).rename(columns={"score": "variant"})
                rows.append(bench.assign(store=store, score=score, band=band))
    table = pd.concat(rows, ignore_index=True)
    name = path.name.replace(".pairs.parquet", ".partition.tsv")
    table.to_csv(path.with_name(name), sep="\t", index=False)
    wide = table.pivot_table(
        index=["store", "score", "band"], columns="variant", values="AUPRC", sort=False
    )
    wide["choice_gain"] = wide["choice_oracle"] - wide["full"]
    pd.set_option("display.width", 250)
    print(wide.round(4).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
