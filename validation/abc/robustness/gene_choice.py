"""Which signal picks the right gene of a functional CRISPR element (partition_plan.md, decision).

python gene_choice.py PAIRS_PARQUET ROOT [DATASET]

PAIRS_PARQUET holds the CRISPR pairs with held-out scores written by accuracy.py (the rows of
store DATASET, default K562_Xu); ROOT holds the phase 2 stores ROOT/<setting>/DATASET/store of
SIGNALS. Each signal is read from its store as accuracy.py reads features (evaluate.feature_table
and crispr_data: the aggregate of the overlapping store pairs, the fill where there is none) and
joined to the CRISPR pairs; `distance` is the CRISPR element midpoint to the CRISPR TSS, and the
held-out scores (SCORES) come from PAIRS_PARQUET. Elements are the CRISPR elements (chrom,
chromStart, chromEnd); the conditioned ones have a positive and at least two tested pairs.

Per signal and subset, the within-element AUROC: over all (positive, negative) pairs of
different genes of the same element, the share where the positive has the better value (ties
1/2; LOWER signals are better when lower), pooled over elements, with a 95 % interval from 1000
bootstrap samples of the elements and the paired difference from `distance`; and top-1: per
element, the share of positives among the genes tied at the best value, averaged over elements.
Subsets: `conditioned`; `>=100k`, the conditioned elements with their positives at 100 kb or more
only (all negatives kept); `beaten`, the elements where a negative gene outscores a positive
under BEATEN_BY (held out). Writes the table next to PAIRS_PARQUET as .gene_choice.tsv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from accuracy import KEYS
from common import CRISPR, ROOT

from sce2g import evaluate, predictors, reference, train
from sce2g.abc import io
from sce2g.store import Store

ELEMENT = ["chrom", "chromStart", "chromEnd"]
# setting: {store column: signal name}
SIGNALS = {
    "powerlaw": {c: c for c in (
        "n_tss_between", "n_expressed_tss_between", "n_elements_between", "abc_score",
        "arc_e2g_score", "kendall", "kendall_z_trans", "kendall_z_far_cis", "kendall_zf_far_cis",
        "rna_tpm", "promoter_atac_rpkm_quantile", "gene_nearest_tss_distance",
    )},
    "megamap": {"contact": "megamap_contact", "abc_score": "megamap_abc"},
    "k562_hic": {"contact": "k562_hic_contact", "abc_score": "k562_hic_abc"},
}  # fmt: skip
SCORES = ("v3_multiome", "pl_all")
LOWER = {"distance", "n_tss_between", "n_expressed_tss_between", "n_elements_between"}
BEATEN_BY = "v3_multiome"
FAR = 1e5
N_BOOT = 1000


def store_signals(store: Store, columns: dict, pairs: pd.DataFrame, crispr, genes) -> pd.DataFrame:
    """The ``columns`` of ``store`` (renamed as ``columns`` says) for the CRISPR ``pairs``."""
    added = {c for entry in store.provenance.get("added", {}).values() for c in entry["columns"]}
    known = [c for c in columns if c in added or c in predictors.REGISTRY]
    values = store.features(known)
    found = [c for c in known if c in values]
    skipped = [c for c in columns if c not in found]
    if skipped:
        print(f"{store.root}: no {skipped}, skipped")
    table = evaluate.feature_table(found, store)
    keys = pd.read_parquet(store.root / "pairs.parquet", columns=KEYS)
    data = evaluate.crispr_data(pd.concat([keys, values[found]], axis=1), crispr, genes, table)
    data = data.set_index(["dataset", "name"])[found]
    fill = dict(zip(table["feature"], table["fill"], strict=True))
    out = data.reindex(pd.MultiIndex.from_frame(pairs[["dataset", "name"]])).fillna(fill)
    return out.set_axis(pairs.index).rename(columns=columns)


def comparisons(element, gene, y, value) -> tuple[np.ndarray, np.ndarray]:
    """Per element (0..max): the (positive, negative) pairs of different genes, and the positive's
    wins (better value 1, tie 1/2); ``value`` is higher-is-better, NaN the worst."""
    frame = pd.DataFrame({"element": element, "gene": gene, "value": value})
    frame["value"] = frame["value"].fillna(-np.inf)
    pos, neg = frame[np.asarray(y, bool)], frame[~np.asarray(y, bool)]
    both = pos.merge(neg, on="element", suffixes=("_pos", "_neg"))
    both = both[both["gene_pos"] != both["gene_neg"]]
    wins = (both["value_pos"] > both["value_neg"]) + 0.5 * (both["value_pos"] == both["value_neg"])
    size = int(np.max(element)) + 1 if len(element) else 0
    n = np.bincount(both["element"], minlength=size)
    w = np.bincount(both["element"], weights=wins.astype(float), minlength=size)
    return n, w


def top1(element, y, value) -> float:
    """Mean over elements with a positive of the share of positives among the best-valued genes."""
    frame = pd.DataFrame({"element": element, "y": np.asarray(y, float), "value": value})
    frame["value"] = frame["value"].fillna(-np.inf)
    best = frame.groupby("element")["value"].transform("max")
    tied = frame[frame["value"] == best].groupby("element")["y"].mean()
    has_positive = frame.groupby("element")["y"].max() > 0
    return float(tied[has_positive[has_positive].index].mean())


def subsets(pairs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The conditioned, >=100k and beaten pairs, with ``element`` numbered from 0."""
    element = pairs.groupby(ELEMENT).ngroup()
    y = pairs["Regulated"].astype(bool)
    has_positive = y.groupby(element).transform("any")
    conditioned = has_positive & (element.map(element.value_counts()) >= 2)
    far = conditioned & (~y | (pairs["distance"] >= FAR))
    far &= (y & far).groupby(element).transform("any")  # elements left with a far positive
    s = pairs[BEATEN_BY]
    best_negative = s.where(~y, -np.inf).groupby(element).transform("max")
    beaten = (y & (best_negative > s)).groupby(element).transform("any")
    out = {}
    for name, rows in (("conditioned", conditioned), (">=100k", far), ("beaten", beaten)):
        part = pairs[rows.to_numpy()].copy()
        part["element"] = part.groupby(ELEMENT).ngroup().to_numpy()
        out[name] = part
    return out


def table(part: pd.DataFrame, signals: list[str], seed: int = 0) -> pd.DataFrame:
    """Within-element AUROC with bootstrap intervals and top-1 of each signal on ``part``."""
    element, gene = part["element"].to_numpy(), part["gene_id"].to_numpy()
    y = part["Regulated"].astype(bool).to_numpy()
    rng = np.random.default_rng(seed)
    n_elements = int(element.max()) + 1
    samples = rng.integers(0, n_elements, (N_BOOT, n_elements))
    rows, base = [], None
    for signal in signals:
        value = part[signal].to_numpy(np.float64) * (-1 if signal in LOWER else 1)
        n, w = comparisons(element, gene, y, value)
        boot = w[samples].sum(axis=1) / n[samples].sum(axis=1)
        if base is None:
            base = boot
        auroc = w.sum() / n.sum()
        delta = boot - base
        rows.append({
            "signal": signal, "elements": n_elements, "positives": int(y.sum()),
            "comparisons": int(n.sum()), "auroc": auroc,
            "auroc_low": np.quantile(boot, 0.025), "auroc_high": np.quantile(boot, 0.975),
            "delta_distance": auroc - rows[0]["auroc"] if rows else 0.0,
            "delta_low": np.quantile(delta, 0.025), "delta_high": np.quantile(delta, 0.975),
            "top1": top1(element, y, value),
        })  # fmt: skip
    return pd.DataFrame(rows)


def main(path, root, dataset="K562_Xu"):
    path = Path(path)
    pairs = pd.read_parquet(path)
    pairs = pairs[pairs["store"] == dataset].reset_index(drop=True)
    crispr = train.read_crispr(ROOT / CRISPR)
    genes = io.read_genes(reference.load().tss)
    parts = [pairs]
    for setting, columns in SIGNALS.items():
        store = Store(Path(root) / setting / dataset / "store")
        parts.append(store_signals(store, columns, pairs, crispr, genes))
    pairs = pd.concat(parts, axis=1)
    signals = ["distance", *SCORES, *pairs.columns[len(parts[0].columns) :]]
    rows = [table(part, signals).assign(subset=name) for name, part in subsets(pairs).items()]
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(path.with_name(path.name.replace(".pairs.parquet", ".gene_choice.tsv")), sep="\t",
               index=False)  # fmt: skip
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
