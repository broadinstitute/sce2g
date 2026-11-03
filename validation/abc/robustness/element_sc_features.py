"""Single-cell features of elements and pairs for the error anatomy, from one dataset's store.

python element_sc_features.py STORE_ROOT DATASET OUT_DIR

Reads STORE_ROOT/DATASET/store (not changed), the dataset's fragments and the cells of its RNA
matrix (common.py). z is the calibrated Kendall z of a peak-gene pair against the gene's far-cis
null, (kendall - kendall_null_mean_far_cis) / max(kendall_null_sd_far_cis, its median over genes);
an element's z for a gene is the largest of the peaks overlapping the element (arc.max_kendall).
The cells are those of predict.cluster: matrix.select_cells(RNA cells, 20000).

OUT_DIR/element_sc/DATASET.parquet, one row per element of the store (chr, start, end):
- z_best_any: largest z of the element over all genes of the peaks overlapping it.
- access_dispersion: mean over cells of (x - mu)^2 / (mu (1 - mu)), with x the element's binary
  accessibility in the cell, mu = p * depth / mean depth clipped to [1e-6, 1 - 1e-6], p the share
  of cells where the element is accessible and depth the cell's number of accessible elements.
- access_dispersion_saturating: the same with mu = 1 - (1 - p)^(depth / mean depth), below 1 (the
  linear mu passes 1 in deep cells for p above about 0.2, and these cells dominate its tail).
- short_fragment_share: share of the fragments overlapping the element (all fragments of the
  dataset) shorter than 147 bp, the nucleosome-free ones.

OUT_DIR/pair_sc/DATASET.parquet, one row per pair of the store (chr, start, end, gene_id):
- z_gene_reciprocal_rank: 1 / rank of the pair's gene among the genes of the element's
  z_best_any, by z (1 for the best gene).
- exp_z_gap: exp of the pair's z minus its element's z_best_any, which includes the pair's own
  gene (1 for the best gene, not its margin over the next one).
- is_other_promoter: 1 for a promoter element that is not the gene's own promoter, else 0.
- abc_reciprocal_rank_in_gene: 1 / rank of the pair among the gene's pairs by abc_score.
- z_reciprocal_rank_in_gene: 1 / rank of the pair among the gene's pairs with a z, by z.

Ranks give ties the best rank. Values are NaN without a z, an accessible cell or a fragment;
filled with 0, the reciprocal ranks and exp_z_gap are below all their values (the worst) and
z_best_any is at its null. Suggested Store.add_features aggregation: mean for the dispersions and
short_fragment_share, max otherwise.
Prints per feature the share missing and nonzero, quantiles and the AUROC on the paper's CRISPR
pairs with a value (evaluate.crispr_scores, max aggregation), overall and at 10-50 kb from the
TSS, with abc_score for reference.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from common import CRISPR, ROOT, fragments, rna
from sklearn.metrics import roc_auc_score

from sce2g import evaluate, matrix, reference, train
from sce2g.abc import _intervals, io
from sce2g.elements import read_fragments
from sce2g.rna import read_counts
from sce2g.store import Store

LOC = ["chr", "start", "end"]
KEYS = [*LOC, "gene_id"]
MAX_CELLS = 20_000  # predict.cluster's default
SHORT = 147  # fragments shorter than this are nucleosome-free
CLIP = 1e-6
BLOCK = 1 << 24  # matrix entries per block of the dispersion
BAND = (10_000, 50_000)
QUANTILES = (0.01, 0.1, 0.5, 0.9, 0.99)


def calibrated_z(kendall, genes):
    """z of each peak-gene pair against its gene's far-cis null, the sd floored at its median."""
    stats = genes.drop_duplicates("gene_id").set_index("gene_id")
    sd = stats["kendall_null_sd_far_cis"]
    sd = np.maximum(sd, sd.median())
    ids = kendall["gene_id"].to_numpy()
    mean = stats["kendall_null_mean_far_cis"].reindex(ids).to_numpy()
    return (kendall["kendall"].to_numpy() - mean) / sd.reindex(ids).to_numpy()


def element_gene_z(elements, kendall):
    """Largest z of the peaks overlapping each element, per gene: element (row), gene_id, z."""
    tested = kendall[np.isfinite(kendall["z"].to_numpy())]
    peaks = tested.drop_duplicates("peak_id").reset_index(drop=True)
    ie, ip = _intervals.overlap_pairs(elements[LOC], peaks[LOC])
    hits = pd.DataFrame({"element": ie, "peak_id": peaks["peak_id"].to_numpy()[ip]})
    hits = hits.merge(tested[["peak_id", "gene_id", "z"]], on="peak_id")
    return hits.groupby(["element", "gene_id"], as_index=False)["z"].max()


def z_features(elements, pairs, kendall, genes):
    """z_best_any of the elements, and the z and z_gene_rank of the pairs (``element`` rows)."""
    by_gene = element_gene_z(elements, kendall.assign(z=calibrated_z(kendall, genes)))
    by_gene["rank"] = by_gene.groupby("element")["z"].rank(ascending=False, method="min")
    best = by_gene.groupby("element")["z"].max().reindex(range(len(elements))).to_numpy()
    hit = pairs[["element", "gene_id"]].merge(by_gene, on=["element", "gene_id"], how="left")
    return best, hit["z"].to_numpy(), hit["rank"].to_numpy()


def rank_in(values, groups):
    """Rank of each value within its group, largest first (1 = top); NaN stays NaN."""
    return pd.Series(values).groupby(np.asarray(groups)).rank(ascending=False, method="min")


def pair_features(pairs, best, z, z_rank):
    """The pair table from the elements' z_best_any and the pairs' z and z rank (z_features)."""
    other_promoter = (pairs["element_class"] == "promoter") & ~pairs["is_self_promoter"]
    return pairs[KEYS].assign(
        z_gene_reciprocal_rank=1 / z_rank,
        exp_z_gap=np.exp(z - best[pairs["element"].to_numpy()]),
        is_other_promoter=other_promoter.astype(float),
        abc_reciprocal_rank_in_gene=1 / rank_in(pairs["abc_score"], pairs["gene_id"]).to_numpy(),
        z_reciprocal_rank_in_gene=1 / rank_in(z, pairs["gene_id"]).to_numpy(),
    )


def dispersion(x, saturating=False):
    """Depth-corrected dispersion of each row of a binary elements by cells matrix; NaN if empty.

    The expected probability is p * relative depth, or 1 - (1 - p) ** relative depth with
    ``saturating``.
    """
    x = sp.csr_matrix(x)
    p = np.asarray(x.mean(axis=1)).ravel()
    depth = np.asarray(x.sum(axis=0)).ravel()
    relative = depth / depth.mean()
    out = np.full(x.shape[0], np.nan)
    step = max(1, BLOCK // x.shape[1])
    for lo in range(0, x.shape[0], step):
        q = p[lo : lo + step, None]
        mu = np.clip(1 - (1 - q) ** relative if saturating else q * relative, CLIP, 1 - CLIP)
        dense = x[lo : lo + step].toarray()
        out[lo : lo + step] = ((dense - mu) ** 2 / (mu * (1 - mu))).mean(axis=1)
    out[p == 0] = np.nan
    return out


def short_share(frags, elements):
    """Share of the fragments overlapping each element shorter than SHORT bp; NaN without any."""
    short = (frags.ends - frags.starts) < SHORT
    codes = pd.Index(frags.chroms).get_indexer(elements["chr"])
    out = np.full(len(elements), np.nan)
    for code in np.unique(codes[codes >= 0]):
        rows = np.flatnonzero(codes == code)
        starts, ends = elements["start"].to_numpy()[rows], elements["end"].to_numpy()[rows]
        on = frags.chrom_codes == code
        n_all, n_short = (
            _intervals.count_overlaps(
                np.sort(frags.starts[m]), np.sort(frags.ends[m]), starts, ends
            )
            for m in (on, on & short)
        )
        out[rows] = np.where(n_all > 0, n_short / np.maximum(n_all, 1), np.nan)
    return out


def summary(values):
    """Shares of missing and nonzero values, and quantiles of the finite ones."""
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    q = np.quantile(finite, QUANTILES) if finite.size else np.full(len(QUANTILES), np.nan)
    return {
        "missing": 1 - finite.size / values.size,
        "nonzero": np.count_nonzero(finite) / values.size,
        **{f"q{round(p * 100):02d}": v for p, v in zip(QUANTILES, q, strict=True)},
    }


def auroc(y, scores):
    """AUROC, NaN with one class only."""
    return roc_auc_score(y, scores) if 0 < y.sum() < len(y) else np.nan


def aurocs(pairs, columns, crispr, genes):
    """AUROC of each column on the CRISPR pairs with a value, overall and in BAND."""
    flags = {f"has_{c}": pairs[c].notna().astype(float) for c in columns}
    scored = evaluate.crispr_scores(pairs.assign(**flags), crispr, genes, [*columns, *flags])
    tss = (scored["startTSS"] + scored["endTSS"]) / 2
    distance = ((scored["chromStart"] + scored["chromEnd"]) / 2 - tss).abs().to_numpy()
    band = (distance >= BAND[0]) & (distance < BAND[1])
    y = scored["Regulated"].astype(bool).to_numpy()
    rows = []
    for c in columns:
        has = scored[f"has_{c}"].to_numpy() > 0
        s = scored[c].to_numpy(np.float64)
        rows.append({"feature": c, "pairs": int(has.sum()), "positives": int(y[has].sum()),
                     "coverage": has.mean(), "auroc": auroc(y[has], s[has]),
                     "band_pairs": int((has & band).sum()),
                     "auroc_10k_50k": auroc(y[has & band], s[has & band])})  # fmt: skip
    return pd.DataFrame(rows)


def main(store_root, dataset, out_dir):
    store = Store(Path(store_root) / dataset / "store")
    elements = pd.read_parquet(store.root / "elements.parquet", columns=[*LOC, "element_id"])
    if not elements["element_id"].is_unique:
        raise ValueError(f"{store.root}: duplicate element_id")
    pairs = pd.read_parquet(
        store.root / "pairs.parquet",
        columns=[*KEYS, "element_id", "element_class", "is_self_promoter", "abc_score"],
    )
    pairs["element"] = pd.Index(elements["element_id"]).get_indexer(pairs["element_id"])
    if (pairs["element"] < 0).any():
        raise ValueError(f"{store.root}: pairs of elements missing from elements.parquet")
    kendall = pd.read_parquet(
        store.root / "kendall.parquet", columns=[*LOC, "peak_id", "gene_id", "kendall"]
    )
    genes = pd.read_parquet(
        store.root / "genes.parquet",
        columns=["gene_id", "kendall_null_mean_far_cis", "kendall_null_sd_far_cis"],
    )
    best, z, z_rank = z_features(elements, pairs, kendall, genes)
    del kendall

    cells = matrix.select_cells(list(read_counts(rna(dataset)).cells), MAX_CELLS)
    frags = read_fragments(fragments(dataset), store.provenance["chrom_sizes"])
    x = sp.csr_matrix(matrix.accessibility(frags, elements, cells))
    depth = np.asarray(x.sum(axis=0)).ravel()
    print(f"{dataset}: {len(frags)} fragments, {len(cells)} cells ({(depth == 0).sum()} without "
          f"accessible elements), {x.nnz} accessible element-cells")  # fmt: skip
    element_table = elements[LOC].assign(
        z_best_any=best,
        access_dispersion=dispersion(x),
        access_dispersion_saturating=dispersion(x, saturating=True),
    )
    del x
    element_table["short_fragment_share"] = short_share(frags, elements)
    del frags

    pair_table = pair_features(pairs, best, z, z_rank)
    out = Path(out_dir)
    for group, table in (("element_sc", element_table), ("pair_sc", pair_table)):
        (out / group).mkdir(parents=True, exist_ok=True)
        table.to_parquet(out / group / f"{dataset}.parquet", compression="zstd", index=False)
        print(f"{out / group / dataset}.parquet: {len(table)} rows")

    pd.set_option("display.width", 250)
    columns = [c for t in (element_table, pair_table) for c in t if c not in KEYS]
    stats = pd.DataFrame(
        {c: summary(t[c]) for t in (element_table, pair_table) for c in t if c not in KEYS}
    ).T
    print(stats.round(4).to_string())
    element = pairs["element"].to_numpy()
    evaluated = pair_table.assign(
        **{c: element_table[c].to_numpy()[element] for c in element_table if c not in KEYS},
        abc_score=pairs["abc_score"].to_numpy(),
    )
    crispr = train.read_crispr(ROOT / CRISPR)
    tss = io.read_genes(reference.load().tss)
    table = aurocs(evaluated, ["abc_score", *columns], crispr, tss)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
