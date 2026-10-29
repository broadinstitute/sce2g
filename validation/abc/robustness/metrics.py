"""Accuracy and robustness of ABC variants over the element sets of the panel.

python metrics.py OUT DATASET VARIANT [VARIANT ...]

Accuracy: the AUPRC of `abc_score` on the paper's CRISPR pairs, each CRISPR element scored by the
max or by the sum of the elements overlapping it, or by their sum weighted by the share of each
inside it (pairs of expressed genes, as the paper's predictions), with paired differences from the
first variant on the paper's peaks.

Robustness, of each element set against the paper's peaks within a variant:
- per CRISPR pair, the Spearman correlation and the median |log2 ratio| of the scores;
- the agreement of the top links: as many as the first variant has above 0.013 on the paper's
  peaks (scale free), matched by gene and overlapping element;
- elements identical to the paper peaks' elements, and the share of those overlapped.

Writes OUT/DATASET/metrics/<variants>.tsv (one row per variant, set and aggregation) and
<variants>.summary.tsv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from common import CRISPR, REFERENCE, ROOT, SETS
from scipy.stats import spearmanr

from sce2g import _intervals, evaluate, reference, train
from sce2g.abc import io

KEY = ["dataset", "name"]
LOC = ["chr", "start", "end"]
THRESHOLD = 0.013  # ATAC power-law ABC threshold (abc_thresholds.tsv)
EPSILON = 1e-3
AGGREGATES = ("max", "sum", "weighted")


def site_scores(pairs, crispr, genes, aggregate):
    """``abc_score`` of each CRISPR pair kept by the paper's benchmark (as evaluate.crispr_scores)."""
    if aggregate == "weighted":
        out = weighted(pairs, crispr, genes)
    else:
        table = pd.DataFrame(
            {"feature": ["abc_score"], "input": ["abc_score"], "aggregate": aggregate, "fill": 0}
        )
        merged, missing = train.crispr_overlap(pairs, crispr, table, genes)
        out = pd.concat([merged, missing.assign(abc_score=0.0)], ignore_index=True)
    tss = (out["startTSS"] + out["endTSS"]) / 2
    distance = ((out["chromStart"] + out["chromEnd"]) / 2 - tss).abs()
    out = out[out["Regulated"].notna() & tss.notna() & (distance < 1_000_000)]
    return out.set_index(KEY)[["Regulated", "abc_score"]]


def weighted(pairs, crispr, genes):
    """CRISPR pairs with the sum of the ``abc_score`` of the overlapping elements of their gene.

    Each element counts for the share of its bp inside the CRISPR element.
    """
    crispr = train.with_gene_ids(crispr, genes)
    start, end = crispr["chromStart"].to_numpy(), crispr["chromEnd"].to_numpy()
    sites = pd.DataFrame(
        {"chr": crispr["chrom"], "start": start, "end": end, "gene_id": crispr["gene_id"]}
    )
    ia, ib = _intervals.overlap_by_gene(sites, pairs)
    e_start, e_end = pairs["start"].to_numpy()[ib], pairs["end"].to_numpy()[ib]
    inside = np.minimum(end[ia], e_end) - np.maximum(start[ia], e_start)
    score = pairs["abc_score"].to_numpy()[ib] * (inside / (e_end - e_start))
    return crispr.assign(abc_score=np.bincount(ia, score, minlength=len(crispr)))


def links(pairs, n):
    """The ``n`` highest-scoring links: no promoter elements other than self-promoters."""
    ok = (pairs["element_class"] != "promoter") | pairs["is_self_promoter"]
    return pairs[ok].nlargest(n, "abc_score")[[*LOC, "gene_id"]].reset_index(drop=True)


def agreement(a, b):
    """Share of the links of ``a`` and ``b`` with a link of the same gene overlapping in the other."""
    ia, ib = _intervals.overlap_by_gene(a, b)
    return (len(np.unique(ia)) + len(np.unique(ib))) / (len(a) + len(b))


def identical(a, b):
    """Shares of the elements of ``b`` that ``a`` has identical, and that ``a`` overlaps."""
    same = len(a[LOC].merge(b[LOC], on=LOC))
    _, ib = _intervals.overlap_by_gene(a.assign(gene_id=""), b.assign(gene_id=""))
    return same / len(b), len(np.unique(ib)) / len(b)


def main(out, dataset, *variants):
    out = Path(out)
    crispr = train.read_crispr(ROOT / CRISPR)
    genes = io.read_genes(reference.load().tss)
    sites, elements, n_links = {}, {}, None
    rows = []
    for variant in variants:
        folder = out / dataset / "abc" / variant
        tops = {}
        for name in SETS:
            pairs = pd.read_parquet(folder / f"{name}.pairs.parquet")
            pairs = pairs[pairs["gene_is_expressed"].astype(bool)]
            elements[variant, name] = pd.read_parquet(
                folder / f"{name}.elements.parquet", columns=LOC
            )
            for aggregate in AGGREGATES:
                sites[variant, name, aggregate] = site_scores(pairs, crispr, genes, aggregate)
            if n_links is None:  # the first variant's paper-peak links fix the number
                above = pairs[pairs["abc_score"] > THRESHOLD]
                n_links = len(links(above, len(above)))
            tops[name] = links(pairs, n_links)
        for name in SETS:
            same, overlapped = identical(elements[variant, name], elements[variant, REFERENCE])
            rows.append({"variant": variant, "set": name, "elements": len(elements[variant, name]),
                         "identical": same, "overlapped": overlapped,
                         "links_agree": agreement(tops[name], tops[REFERENCE])})  # fmt: skip
    table = pd.DataFrame(rows)

    records = []
    for aggregate in AGGREGATES:
        frame = pd.DataFrame({"Regulated": sites[variants[0], REFERENCE, aggregate]["Regulated"]})
        for variant in variants:
            for name in SETS:
                scores = sites[variant, name, aggregate]["abc_score"]
                frame[f"{variant}|{name}"] = scores.reindex(frame.index)
        frame = frame.fillna(0)
        columns = [c for c in frame if c != "Regulated"]
        bench = evaluate.benchmark(frame.reset_index(), columns).set_index("score")
        for variant in variants:
            ref = frame[f"{variant}|{REFERENCE}"]
            for name in SETS:
                x = frame[f"{variant}|{name}"]
                ratio = np.abs(np.log2((x + EPSILON) / (ref + EPSILON)))
                records.append({"variant": variant, "set": name, "aggregate": aggregate,
                                **bench.loc[f"{variant}|{name}"].to_dict(),
                                "spearman": spearmanr(x, ref).statistic,
                                "median_abs_log2": float(np.median(ratio))})  # fmt: skip
    result = pd.DataFrame(records).merge(table, on=["variant", "set"])
    folder = out / dataset / "metrics"
    folder.mkdir(parents=True, exist_ok=True)
    stem = "+".join(variants)
    result.to_csv(folder / f"{stem}.tsv", sep="\t", index=False)

    others = result[result["set"] != REFERENCE]
    summary = others.groupby(["variant", "aggregate"]).agg(
        auprc_min=("AUPRC", "min"), auprc_max=("AUPRC", "max"), spearman=("spearman", "mean"),
        median_abs_log2=("median_abs_log2", "mean"), links_agree=("links_agree", "mean"),
        identical=("identical", "mean"),
    )  # fmt: skip
    on_ref = result[result["set"] == REFERENCE].set_index(["variant", "aggregate"])
    summary.insert(0, "auprc_paper_peaks", on_ref["AUPRC"])
    summary.insert(1, "delta_paper_peaks", on_ref["delta_AUPRC"])
    summary["auprc_range"] = summary["auprc_max"] - summary["auprc_min"]
    summary.reset_index().to_csv(folder / f"{stem}.summary.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(result[["variant", "set", "aggregate", "AUPRC", "delta_AUPRC", "delta_AUPRC_low",
                  "delta_AUPRC_high", "spearman", "median_abs_log2", "links_agree", "identical",
                  "elements"]].round(4).to_string(index=False))  # fmt: skip
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
