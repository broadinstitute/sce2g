"""Lineage motif clusters of each cell type, and their hits in a store's elements (chrombpnet_plan.md).

python lineage_motifs.py table OUT_TSV CELL=INSTANCES [CELL=INSTANCES ...]
python lineage_motifs.py add STORE INSTANCES LINEAGE_TSV CELL

`table`: for each cell type c (INSTANCES, its ChromBPNet motif instances bigBed) and positive
canonical cluster m (chrombpnet_features.positive_hits), the share s(c, m) of c's hits and the
enrichment r(c, m) = (s(c, m) + 1e-4) / (mean of s(c', m) over the other cell types + 1e-4).
Lineage clusters: r >= 3 and s >= 0.005, never a CTCF cluster. Writes OUT_TSV (cell_type, cluster, share,
enrichment, is_lineage) and prints each cell type's lineage clusters.

`add`: adds table `chrombpnet_lineage` to STORE, keyed by element: element_n_lineage_hits, the hits
of CELL's lineage clusters overlapping the element, and element_is_lineage (0 without).
"""

import sys

import numpy as np
import pandas as pd
from chrombpnet_features import ELEMENT, positive_hits, read_instances

from sce2g.abc import _intervals
from sce2g.store import Store

RATIO, MIN_SHARE, PSEUDOCOUNT = 3.0, 0.005, 1e-4
NEVER = "CTCF"  # no CTCF cluster is a lineage cluster


def lineage_table(hits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Share, enrichment and lineage call of every cluster in every cell type of ``hits``."""
    shares = pd.DataFrame({c: h["name"].value_counts(normalize=True) for c, h in hits.items()})
    shares = shares.fillna(0.0)
    rows = []
    for cell in shares:
        others = shares.drop(columns=cell).mean(axis=1)
        enrichment = (shares[cell] + PSEUDOCOUNT) / (others + PSEUDOCOUNT)
        lineage = (
            (enrichment >= RATIO)
            & (shares[cell] >= MIN_SHARE)
            & ~shares.index.str.startswith(NEVER)
        )
        rows.append(pd.DataFrame({
            "cell_type": cell, "cluster": shares.index, "share": shares[cell].to_numpy(),
            "enrichment": enrichment.to_numpy(), "is_lineage": lineage.to_numpy(),
        }))  # fmt: skip
    return pd.concat(rows, ignore_index=True)


def lineage_features(elements: pd.DataFrame, hits: pd.DataFrame, clusters) -> pd.DataFrame:
    """Hits of ``clusters`` overlapping each element, and whether there is one."""
    chosen = hits[hits["name"].isin(clusters)].reset_index(drop=True)
    ia, _ = _intervals.overlap_pairs(elements[ELEMENT].reset_index(drop=True), chosen)
    n = np.bincount(ia, minlength=len(elements))
    return pd.DataFrame(
        {"element_n_lineage_hits": n, "element_is_lineage": (n > 0).astype(np.int64)}
    )


def table(out, *cells):
    hits = {}
    for item in cells:
        cell, path = item.split("=", 1)
        hits[cell] = positive_hits(read_instances(path))
    result = lineage_table(hits)
    result.to_csv(out, sep="\t", index=False)
    pd.set_option("display.width", 200)
    for cell, part in result[result["is_lineage"]].groupby("cell_type", sort=False):
        part = part.sort_values("enrichment", ascending=False)
        listed = ", ".join(
            f"{c} ({s:.3f}, x{r:.1f})"
            for c, s, r in part[["cluster", "share", "enrichment"]].itertuples(index=False)
        )
        print(f"{cell}: {listed}")


def add(path, instances, lineage_tsv, cell):
    store = Store(path)
    elements = pd.read_parquet(store.root / "elements.parquet", columns=ELEMENT)
    lineage = pd.read_csv(lineage_tsv, sep="\t")
    clusters = lineage.loc[(lineage["cell_type"] == cell) & lineage["is_lineage"], "cluster"]
    features = lineage_features(elements, positive_hits(read_instances(instances)), clusters)
    result = pd.concat([elements, features], axis=1)
    added = store.add_features(result, "chrombpnet_lineage", aggregate="max", fill=0)
    print(f"{path} ({cell}: {', '.join(clusters)}): {features['element_is_lineage'].mean():.3f} "
          f"of elements with a lineage hit; added {added}")  # fmt: skip


if __name__ == "__main__":
    {"table": table, "add": add}[sys.argv[1]](*sys.argv[2:])
