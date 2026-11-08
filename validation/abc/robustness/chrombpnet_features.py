"""ChromBPNet sequence features of a store's elements (chrombpnet_plan.md, step 1).

python chrombpnet_features.py STORE CONTRIBUTIONS INSTANCES REGIONS [PAIRS_PARQUET]

CONTRIBUTIONS is the counts sequence contribution scores bigWig of the cell type's ChromBPNet
model, INSTANCES its motif instances bigBed (MotifCompendium annotations) and REGIONS the selected
regions they were computed on (bed.gz). Adds table `chrombpnet` to STORE, keyed by element, every
column 0 without a value:

- element_attr_pos_sum: the sum of the positive per-base contributions over the element;
- element_attr_max: the largest per-base contribution;
- element_n_motif_hits, element_n_motifs: hits of positive patterns (either head, without the
  non-canonical classes; a hit of both heads at the same position counts once) overlapping the
  element, and their distinct clusters;
- element_is_gata, element_is_ap1, element_is_ctcf, element_is_ets, element_is_klf_sp: 1 when a
  hit of the family (FAMILIES) overlaps the element;
- element_is_covered: 1 when the element overlaps a selected region (coverage, not a feature).

Prints the coverage of the store's elements and, with PAIRS_PARQUET (accuracy.py's CRISPR pairs),
of the CRISPR elements with and without a positive: the gate of step 0.
"""

import sys

import numpy as np
import pandas as pd
import pyBigWig

from sce2g.abc import _intervals
from sce2g.store import Store

ELEMENT = ["chr", "start", "end"]
NON_CANONICAL = ("unvalidated", "low-complexity", "tandem-repeats", "high-GC/AT")
FAMILIES = {
    "gata": ("GATA_pos_high",),
    "ap1": ("FOS-JUN_pos_high", "AP1_pos_low", "MAF-NFE_pos_high"),
    "ctcf": ("CTCF_pos_high",),
    "ets": ("ELF-GABP_pos_high", "ELF1::ELF1_pos_low", "GABP::ETV-ETS_pos_high",
            "ETV-ETS::AP1_pos_low"),
    "klf_sp": ("KLF-SP_pos_high", "KLF-SP_pos_low", "SP1_pos_high"),
}  # fmt: skip


def attributions(path, elements: pd.DataFrame) -> pd.DataFrame:
    """Sum of the positive and largest per-base contribution over each element (0 without one)."""
    pos_sum, top = np.zeros(len(elements)), np.zeros(len(elements))
    bw = pyBigWig.open(str(path))
    sizes = bw.chroms()
    for i, (chrom, start, end) in enumerate(elements[ELEMENT].itertuples(index=False)):
        if chrom not in sizes:
            continue
        values = bw.values(chrom, int(start), min(int(end), sizes[chrom]), numpy=True)
        if np.isfinite(values).any():
            pos_sum[i] = np.nansum(np.clip(values, 0, None))
            top[i] = np.nanmax(values)
    bw.close()
    return pd.DataFrame({"element_attr_pos_sum": pos_sum, "element_attr_max": top})


def read_instances(path) -> pd.DataFrame:
    """chr, start, end, cluster name and head of every hit of a motif instances bigBed."""
    rows = []
    bb = pyBigWig.open(str(path))
    for chrom, size in bb.chroms().items():
        for start, end, rest in bb.entries(chrom, 0, size) or []:
            fields = rest.split("\t")
            rows.append((chrom, start, end, fields[0], fields[8]))
    bb.close()
    return pd.DataFrame(rows, columns=[*ELEMENT, "name", "head"])


def positive_hits(instances: pd.DataFrame) -> pd.DataFrame:
    """Hits of positive patterns without the non-canonical classes, once per position and cluster."""
    keep = instances["name"].str.contains("_pos_") & ~instances["name"].isin(NON_CANONICAL)
    hits = instances.loc[keep, [*ELEMENT, "name"]].drop_duplicates()
    return hits.reset_index(drop=True)


def motif_features(elements: pd.DataFrame, hits: pd.DataFrame) -> pd.DataFrame:
    """Number of hits, distinct clusters and family indicators of each element."""
    ia, ib = _intervals.overlap_pairs(elements[ELEMENT].reset_index(drop=True), hits)
    found = pd.DataFrame({"element": ia, "name": hits["name"].to_numpy()[ib]})
    n = len(elements)
    out = pd.DataFrame(
        {
            "element_n_motif_hits": np.bincount(ia, minlength=n),
            "element_n_motifs": found.drop_duplicates()
            .groupby("element")
            .size()
            .reindex(range(n), fill_value=0)
            .to_numpy(),
        }
    )
    for family, names in FAMILIES.items():
        rows = found.loc[found["name"].isin(names), "element"].unique()
        out[f"element_is_{family}"] = np.isin(np.arange(n), rows).astype(np.int64)
    return out


def covered(elements: pd.DataFrame, regions: pd.DataFrame) -> np.ndarray:
    """1 where an element overlaps a region."""
    ia, _ = _intervals.overlap_pairs(elements[ELEMENT].reset_index(drop=True), regions)
    return np.isin(np.arange(len(elements)), ia).astype(np.int64)


def crispr_coverage(pairs_parquet, regions: pd.DataFrame) -> pd.DataFrame:
    """Share of the CRISPR elements overlapping a region, with and without a positive."""
    pairs = pd.read_parquet(pairs_parquet, columns=["chrom", "chromStart", "chromEnd", "Regulated"])
    elements = pairs.groupby(["chrom", "chromStart", "chromEnd"], as_index=False)["Regulated"].any()
    elements = elements.set_axis([*ELEMENT, "functional"], axis=1)
    elements["covered"] = covered(elements, regions)
    return elements.groupby("functional")["covered"].agg(["size", "mean"])


def main(path, contributions, instances, regions, pairs_parquet=None):
    store = Store(path)
    elements = pd.read_parquet(store.root / "elements.parquet", columns=ELEMENT)
    regions = pd.read_csv(regions, sep="\t", header=None, usecols=[0, 1, 2], names=ELEMENT)
    table = pd.concat(
        [
            elements,
            attributions(contributions, elements),
            motif_features(elements, positive_hits(read_instances(instances))),
        ],
        axis=1,
    )
    table["element_is_covered"] = covered(elements, regions)
    print(f"{path}: {len(elements)} elements, {table['element_is_covered'].mean():.3f} covered")
    print(table.drop(columns=ELEMENT).describe().T.round(3).to_string())
    if pairs_parquet is not None:
        print("CRISPR elements (functional: a positive):")
        print(crispr_coverage(pairs_parquet, regions).round(3).to_string())
    columns = [c for c in table.columns if c not in ELEMENT]
    added = store.add_features(table, "chrombpnet", aggregate="max", fill=dict.fromkeys(columns, 0))
    print(f"added {added}")


if __name__ == "__main__":
    main(*sys.argv[1:])
