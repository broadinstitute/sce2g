"""Port check: sce2g's ABC options against the phase-1 prototypes on the same element sets.

python port_check.py OUT DATASET

For the paper's peaks and MACS3's, each prototype variant (OUT/DATASET/abc/<name>) is compared with
its port (<name>_sce2g): elements identical, elements of the port, largest activity difference on
the shared elements, and the AUPRC (max over overlapping elements, expressed genes, as metrics.py)
of the baseline ABC, the prototype and the port, with paired differences from the baseline.
Writes OUT/DATASET/metrics/port_check.tsv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from common import CRISPR, ROOT
from metrics import site_scores

from sce2g import evaluate, reference, train
from sce2g.abc import io

PROTOTYPES = ("kernel_activity", "summit_split_no_qnorm", "summit_split_quantile")
SETS = ("paper_macs2", "macs3")
LOC = ["chr", "start", "end"]


def scores(folder, variant, element_set, crispr, genes):
    """ABC of each CRISPR pair: max over the variant's overlapping pairs of expressed genes."""
    pairs = pd.read_parquet(folder / variant / f"{element_set}.pairs.parquet")
    return site_scores(pairs[pairs["gene_is_expressed"].astype(bool)], crispr, genes, "max")


def main(out, dataset):
    out = Path(out)
    crispr = train.read_crispr(ROOT / CRISPR)
    genes = io.read_genes(reference.load().tss)
    folder = out / dataset / "abc"
    rows = []
    for element_set in SETS:
        base = scores(folder, "abc", element_set, crispr, genes)
        frame = base[["Regulated"]].assign(abc=base["abc_score"])
        for name in PROTOTYPES:
            proto = pd.read_parquet(folder / name / f"{element_set}.elements.parquet")
            port = pd.read_parquet(folder / f"{name}_sce2g" / f"{element_set}.elements.parquet")
            columns = [*LOC, "element_activity"]
            shared = proto[columns].merge(port[columns], on=LOC, suffixes=("_proto", "_port"))
            diff = (shared["element_activity_proto"] - shared["element_activity_port"]).abs()
            for variant in (name, f"{name}_sce2g"):
                frame[variant] = scores(folder, variant, element_set, crispr, genes)["abc_score"]
            rows.append({
                "set": element_set, "variant": name, "elements_proto": len(proto),
                "elements_port": len(port), "identical": len(shared) / len(proto),
                "activity_max_diff": diff.max(), "activity_diff_elements": int((diff > 1e-9).sum()),
            })  # fmt: skip
        bench = evaluate.benchmark(frame.fillna(0).reset_index(), list(frame.columns[1:]))
        for row in rows:
            if row["set"] == element_set:
                for kind in ("", "_sce2g"):
                    b = bench.set_index("score").loc[row["variant"] + kind]
                    row[f"auprc{kind or '_proto'}"] = b["AUPRC"]
                    row[f"delta{kind or '_proto'}"] = b["delta_AUPRC"]
    table = pd.DataFrame(rows)
    table.to_csv(out / dataset / "metrics" / "port_check.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(table.round(5).to_string(index=False))
    if not np.isfinite(table["activity_max_diff"]).all():
        print("warning: variants without shared elements")


if __name__ == "__main__":
    main(*sys.argv[1:])
