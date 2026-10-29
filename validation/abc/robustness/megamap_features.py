"""Megamap contact features (E18) added to the accuracy stores.

python megamap_features.py OUT_ACCURACY

The scE2G paper's megamap run of K562 Xu (2025_0411_K562_megamap) has a Hi-C megamap contact
(`contactFrequency`) for each element-gene pair. Each pair of each store takes the mean contact of
the paper's pairs of the same gene whose elements overlap its element (megamap contact depends
only on positions), or its own power-law contact without a match (`megamap_contact`). With it:
`abc_megamap` (activity x megamap contact over the gene's sum; self-promoters 1 when active) and
`arc_megamap` (arc.integrate of it with the pair's Kendall). Added to each store as table
`megamap`, as the paper's megamap models use them (contact and ABC or ARC-E2G).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from common import DATASETS, ROOT

from sce2g import _intervals, arc
from sce2g.abc import score
from sce2g.store import Store

MEGAMAP = (
    "Users/sheth/scE2G_temp/scE2G/results/2025_0411_K562_megamap/K562_Xu_megamap/"
    "multiome_megamap_v3/encode_e2g_predictions.tsv.gz"
)
KEYS = ["chr", "start", "end", "gene_id"]


def main(accuracy):
    paper = pd.read_csv(
        ROOT / MEGAMAP, sep="\t", engine="pyarrow",
        usecols=["chr", "start", "end", "TargetGeneEnsembl_ID", "contactFrequency"],
    )  # fmt: skip
    paper = paper.rename(columns={"TargetGeneEnsembl_ID": "gene_id", "contactFrequency": "megamap"})
    paper["gene_id"] = paper["gene_id"].str.replace(r"\..*", "", regex=True)
    for dataset in DATASETS:
        store = Store(Path(accuracy) / dataset / "store")
        pairs = pd.read_parquet(store.root / "pairs.parquet")
        kendall = store.features(["kendall"])["kendall"].to_numpy()
        ia, ib = _intervals.overlap_by_gene(pairs[KEYS], paper[[*KEYS, "megamap"]])
        sums = np.bincount(ia, paper["megamap"].to_numpy()[ib], len(pairs))
        counts = np.bincount(ia, minlength=len(pairs))
        contact = pairs["contact"].to_numpy(float)
        megamap = np.where(counts > 0, sums / np.maximum(counts, 1), contact)
        numerator = pairs["element_activity"].to_numpy(float) * megamap
        abc = score.scores(
            numerator, score.gene_groups(pairs), pairs["is_self_promoter"].to_numpy(bool)
        )
        table = pairs[KEYS].assign(
            megamap_contact=megamap, abc_megamap=abc, arc_megamap=arc.integrate(abc, kendall)
        )
        added = store.add_features(
            table, "megamap",
            aggregate={"megamap_contact": "mean", "abc_megamap": "sum", "arc_megamap": "mean"},
        )  # fmt: skip
        print(f"{dataset}: added {added}; pairs matched to the paper {np.mean(counts > 0):.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
