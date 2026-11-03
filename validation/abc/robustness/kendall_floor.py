"""Calibrated Kendall z with or without the floor on the null sd, as feature tables.

python kendall_floor.py ROOT OUT DATASET [SD_FLOOR]

Computes the kendall_z and arc_z predictors with sd_floor=SD_FLOOR ("median", the default, or
"none") for the pairs of ROOT/DATASET/store from its saved inputs, without writing to the store,
and writes OUT/DATASET.parquet keyed by chr, start, end, gene_id. With "median":
- kendall_zf_trans: (Kendall - the gene's trans null mean) / max(its trans null sd, the median
  over genes); NaN without a Kendall correlation or a background (aggregate max, fill 0);
- kendall_zf_far_cis: the same with the far-cis null;
- arc_zf_trans: ARC-E2G of abc_score and kendall_zf_trans (arc.integrate; aggregate mean);
- arc_zf_far_cis: ARC-E2G of abc_score and kendall_zf_far_cis.
With "none", the kendall_z version 1 values that stores cached before the floor:
- kendall_z1_trans: (Kendall - the gene's trans null mean) / its trans null sd; NaN without a
  Kendall correlation, a background or a spread (aggregate max, fill 0);
- kendall_z1_far_cis: the same with the far-cis null;
- arc_z1_trans: ARC-E2G of abc_score and kendall_z1_trans (aggregate mean);
- arc_z1_far_cis: ARC-E2G of abc_score and kendall_z1_far_cis.
"""

import sys
from pathlib import Path

from sce2g import predictors
from sce2g.store import Store

KEYS = ["chr", "start", "end", "gene_id"]
COLUMNS = ["kendall_z_trans", "kendall_z_far_cis", "arc_z_trans", "arc_z_far_cis"]
INFIX = {"median": "_zf_", "none": "_z1_"}  # column infix of each sd_floor


def main(root, out, dataset, sd_floor="median"):
    if sd_floor not in INFIX:
        raise SystemExit(f"{sd_floor}: not one of {', '.join(INFIX)}")
    inputs = Store(Path(root) / dataset / "store").inputs()
    values = predictors.compute(inputs, COLUMNS, {"sd_floor": sd_floor})
    table = inputs.pairs[KEYS].reset_index(drop=True)
    infix = INFIX[sd_floor]
    table = table.assign(**{c.replace("_z_", infix): values[c].to_numpy() for c in COLUMNS})
    path = Path(out) / f"{dataset}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, compression="zstd")
    print(f"{dataset}: {len(table)} pairs, {path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
