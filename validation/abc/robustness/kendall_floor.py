"""Calibrated Kendall z with the null sd floored at its median over genes, as feature tables.

python kendall_floor.py ROOT OUT DATASET

Computes the kendall_z and arc_z predictors (sd_floor="median") for the pairs of
ROOT/DATASET/store from its saved inputs, without writing to the store, and writes
OUT/DATASET.parquet keyed by chr, start, end, gene_id:
- kendall_zf_trans: (Kendall - the gene's trans null mean) / max(its trans null sd, the median
  over genes); NaN without a Kendall correlation or a background (aggregate max, fill 0);
- kendall_zf_far_cis: the same with the far-cis null;
- arc_zf_trans: ARC-E2G of abc_score and kendall_zf_trans (arc.integrate; aggregate mean);
- arc_zf_far_cis: ARC-E2G of abc_score and kendall_zf_far_cis.
"""

import sys
from pathlib import Path

from sce2g import predictors
from sce2g.store import Store

KEYS = ["chr", "start", "end", "gene_id"]
COLUMNS = ["kendall_z_trans", "kendall_z_far_cis", "arc_z_trans", "arc_z_far_cis"]


def main(root, out, dataset):
    inputs = Store(Path(root) / dataset / "store").inputs()
    values = predictors.compute(inputs, COLUMNS, {"sd_floor": "median"})
    table = inputs.pairs[KEYS].reset_index(drop=True)
    table = table.assign(**{c.replace("_z_", "_zf_"): values[c].to_numpy() for c in COLUMNS})
    path = Path(out) / f"{dataset}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, compression="zstd")
    print(f"{dataset}: {len(table)} pairs, {path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
