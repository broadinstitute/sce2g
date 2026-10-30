"""Add the step 5 feature tables (written by the feature scripts) to a pipeline output.

python add_step5.py ROOT DATASET FEATURES

FEATURES/<group>/DATASET.parquet tables, keyed by element (chr, start, end) or by pair (with
gene_id), are added to ROOT/DATASET/store under their group names, each column aggregated over the
overlapping elements as AGGREGATE says, missing values 0 (ranks are reciprocal, so 0 is the worst).
Groups without a column in AGGREGATE are skipped.
"""

import sys
from pathlib import Path

import pandas as pd

from sce2g.store import Store

AGGREGATE = {
    "z_best_any": "max", "access_dispersion": "mean", "access_dispersion_saturating": "mean",
    "short_fragment_share": "mean", "element_ctcf_motif_odds": "max", "is_other_promoter": "max",
    "z_gene_reciprocal_rank": "max", "exp_z_gap": "max", "abc_reciprocal_rank_in_gene": "max",
    "z_reciprocal_rank_in_gene": "max", "n_expressed_tss_between": "mean",
    "gene_nearest_tss_distance": "mean", "gene_nearest_expressed_tss_distance": "mean",
    "kendall_zf_trans": "max", "kendall_zf_far_cis": "max", "arc_zf_trans": "mean",
    "arc_zf_far_cis": "mean",
}  # fmt: skip


def main(root, dataset, features):
    store = Store(Path(root) / dataset / "store")
    for path in sorted(Path(features).glob(f"*/{dataset}.parquet")):
        table = pd.read_parquet(path)
        columns = [c for c in table.columns if c in AGGREGATE]
        if not columns:
            print(f"{dataset} {path.parent.name}: skipped, no column in AGGREGATE")
            continue
        added = store.add_features(
            table[[c for c in ("chr", "start", "end", "gene_id") if c in table] + columns],
            path.parent.name, aggregate={c: AGGREGATE[c] for c in columns},
            fill=dict.fromkeys(columns, 0.0),
        )  # fmt: skip
        print(f"{dataset} {path.parent.name}: added {added}")


if __name__ == "__main__":
    main(*sys.argv[1:])
