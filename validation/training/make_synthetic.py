"""Synthetic training table: CRISPR pairs with features of random predicted pairs, shifted by label.

python make_synthetic.py <genomewide_features.tsv.gz> <crispr.tsv.gz> <feature_table.tsv> <out.tsv>
"""

import sys

import numpy as np
import pandas as pd

features_path, crispr_path, table_path, out = sys.argv[1:]
rng = np.random.default_rng(0)
crispr = pd.read_csv(crispr_path, sep="\t")
crispr = crispr[crispr["Regulated"].notna()].reset_index(drop=True)
names = pd.read_csv(table_path, sep="\t")["feature"].tolist()
feats = pd.read_csv(features_path, sep="\t", usecols=names, float_precision="round_trip")
rows = feats.sample(len(crispr), random_state=0).reset_index(drop=True).astype(np.float64)
regulated = crispr["Regulated"].astype(bool).to_numpy()
for col in names:
    scale = rows[col].std() or 1.0
    rows.loc[regulated, col] = (
        rows.loc[regulated, col] + rng.normal(0.5, 0.5, regulated.sum()) * scale
    )
out_table = pd.concat(
    [
        crispr.rename(
            columns={
                "chrom": "chr",
                "chromStart": "start",
                "chromEnd": "end",
                "measuredGeneSymbol": "TargetGene",
            }
        ),
        rows,
    ],
    axis=1,
)
out_table.to_csv(out, sep="\t", index=False)
