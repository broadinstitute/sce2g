"""False positives at the 70 % recall cutoff: inactive elements or wrong genes.

python error_split.py PAIRS_PARQUET [SCORE ...]

PAIRS_PARQUET holds the CRISPR pairs with held-out scores written by accuracy.py; SCORE are its
score columns (default: every feature set, without the gate). Per scored dataset (`store`) and
score, at the cutoff of evaluate.benchmark_cutoff (recall 0.7): the true positives called, the
false positives in CRISPR elements without a positive (`fp_inactive`) and those of elements with
one (`fp_wrong_gene`). Elements are the CRISPR elements (chrom, chromStart, chromEnd).
"""

import sys

import pandas as pd

from sce2g import evaluate

ELEMENT = ["chrom", "chromStart", "chromEnd"]


def split(pairs: pd.DataFrame, score: str, recall: float = 0.7) -> dict:
    """True positives called and the two kinds of false positives at the cutoff of ``recall``."""
    y = pairs["Regulated"].astype(bool).to_numpy()
    functional = (
        pairs["Regulated"].astype(bool).groupby(pairs.groupby(ELEMENT).ngroup()).transform("any")
    )
    s = pairs[score].fillna(0).to_numpy()
    called = s >= evaluate.benchmark_cutoff(y, s, recall)
    functional = functional.to_numpy()
    return {
        "tp": int((called & y).sum()),
        "fp_inactive": int((called & ~y & ~functional).sum()),
        "fp_wrong_gene": int((called & ~y & functional).sum()),
    }


def main(path, *scores):
    pairs = pd.read_parquet(path)
    known = {"store", "dataset", "name", *ELEMENT, "gene_id", "Regulated", "distance"}
    scores = scores or [c for c in pairs if c not in known and not c.endswith(" gated")]
    rows = [
        {"store": store, "score": score, **split(part.reset_index(drop=True), score)}
        for store, part in pairs.groupby("store", sort=False)
        for score in scores
    ]
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
