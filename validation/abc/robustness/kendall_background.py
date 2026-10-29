"""Kendall trans background of one element set: pysceptre's specificity check, with Kendall.

python kendall_background.py OUT DATASET ELEMENT_SET [THREADS] [NULL]

Cis tests are the peak-gene pairs of the baseline ABC's expressed genes, with Kendall as
`predict.cluster` computes it. Background tests, on other chromosomes (seed 0): each gene with
100 cis peaks, each peak with 50 cis genes. A test is called when its Kendall reaches the 99th
percentile of the background. Per distance bin, links above background = (cis rate - background)
/ cis rate, the background being the mean of each gene's background rate over the bin's cis
tests, with 95% intervals from a bootstrap over peaks. Broad peaks (one-sided binomial test of
their background calls against the pooled rate, p < 1e-3) are then removed from both sides, with
the cutoff and the flags fixed. With NULL far_cis, background tests are on the same
chromosome, at least 10 Mb away (drawn with replacement), so that confounders acting along a
chromosome, such as copy number, are in the background too. Writes
OUT/DATASET/specificity/kendall[_far_cis]/ELEMENT_SET.{pairs,genes,peaks}.parquet and .distance.tsv.
"""

import sys
from pathlib import Path

import abc_pairs
import numpy as np
import pandas as pd
import scipy.sparse as sp
from common import chrom_sizes, fragments, peak_file, peaks_of
from common import rna as rna_path
from scipy.stats import binom

from sce2g import elements, kendall, matrix, reference, rna
from sce2g.abc import io
from sce2g.features import GENE

MAX_CELLS = 20_000  # predict.cluster's default
GENE_TESTS = 100  # background peaks per gene
PEAK_TESTS = 50  # background genes per peak
QUANTILE = 0.99
BROAD_P = 1e-3
DRAWS = 1000
# bins are closed on the left; the last is open, as peak midpoints can lie just past 5 Mb
EDGES = (10_000, 50_000, 100_000, 250_000, 1_000_000)
BINS = ("0-10k", "10k-50k", "50k-100k", "100k-250k", "250k-1M", "1M-5M")
BLOCK = 2**24  # numbers held per block of bootstrap draws
FAR = 10_000_000  # least distance of far-cis background tests


def cis_tests(abc, frags, counts, genes, threads):
    """Pairs of the expressed genes with RNA and their Kendall, as predict.cluster computes them.

    Also returns the expression and accessibility matrices with the names of their rows.
    """
    pred = abc.pred[abc.pred["gene_is_expressed"].astype(bool)]
    cells = matrix.select_cells(list(counts.cells), MAX_CELLS)
    pairs = kendall.pairs(abc.peaks, pred)
    unique = pairs.drop_duplicates("peak_id")
    access = matrix.accessibility(frags, unique[["chr", "start", "end"]], cells)
    peak_ids = unique["peak_id"].to_numpy()
    ids = pd.Series(rna.gene_ids(counts, genes), dtype=object)
    rows = np.flatnonzero(ids.notna().to_numpy() & ~ids.duplicated().to_numpy())
    ids = ids.to_numpy(object)[rows]
    expression = rna.log_normalize(counts.cells_subset(cells).matrix)[rows]
    cis = pairs[pairs[GENE].isin(ids)].reset_index(drop=True)
    cis["kendall"] = kendall.correlations(cis, expression, ids, access, peak_ids, threads=threads)
    tss = pred.drop_duplicates(GENE).set_index(GENE)["gene_tss"]
    cis["distance"] = np.abs((cis["start"] + cis["end"]) / 2 - tss.reindex(cis[GENE]).to_numpy())
    return cis, expression, ids, access, peak_ids


def draw(rng, chrom, pool_chrom, n):
    """``n`` distinct pool items for each row, on chromosomes other than the row's ``chrom``."""
    size = np.bincount(pool_chrom, minlength=chrom.max() + 1)
    order = np.argsort(pool_chrom, kind="stable")
    first = (np.cumsum(size) - size)[chrom][:, None]
    own = size[chrom][:, None]
    other = len(pool_chrom) - own
    if (other < n).any():
        raise ValueError(f"fewer than {n} items on other chromosomes")
    picks = rng.integers(0, other, (len(chrom), n))
    while True:  # redraw repeated items until each row's are distinct
        picks.sort(axis=1)
        repeated = np.zeros(picks.shape, bool)
        repeated[:, 1:] = picks[:, 1:] == picks[:, :-1]
        if not repeated.any():
            break
        picks[repeated] = rng.integers(0, np.broadcast_to(other, picks.shape)[repeated])
    return order[picks + (picks >= first) * own]


def draw_far(rng, chrom, pos, pool_chrom, pool_pos, n):
    """``n`` pool items for each row, with replacement, on its ``chrom`` at least FAR from ``pos``."""
    order = np.lexsort((pool_pos, pool_chrom))
    key = pool_chrom[order] * 1e10 + pool_pos[order]  # sorted by chromosome, then position
    first = np.searchsorted(key, chrom * 1e10, "left")
    last = np.searchsorted(key, (chrom + 1) * 1e10, "left")
    below = np.searchsorted(key, chrom * 1e10 + pos - FAR, "right") - first
    above = np.searchsorted(key, chrom * 1e10 + pos + FAR, "left")
    eligible = below + last - above
    if (eligible == 0).any():
        raise ValueError(f"rows without items at least {FAR} bp away on their chromosome")
    u = (rng.random((len(chrom), n)) * eligible[:, None]).astype(int)
    picks = np.where(u < below[:, None], first[:, None] + u, above[:, None] + u - below[:, None])
    return order[picks]


def correlations(gene_rows, peak_rows, expression, access, threads):
    """Kendall of tests given as rows of ``expression`` and ``access``."""
    tests = pd.DataFrame({GENE: gene_rows, "peak_id": peak_rows})
    return kendall.correlations(
        tests, expression, np.arange(expression.shape[0]), access, np.arange(access.shape[0]),
        threads=threads,
    )  # fmt: skip


def incidence(rows, peaks, n_rows, n_peaks):
    """Sparse ``n_rows`` x peaks matrix counting the tests at (row, peak)."""
    return sp.csr_matrix((np.ones(len(peaks)), (rows, peaks)), shape=(n_rows, n_peaks))


def estimate(w, tests, calls, bg_tests, bg_calls, gene_tests):
    """Cis rate, background and links above background per bin, per column of peak weights.

    Cis ``tests`` and ``calls`` are bins x peaks, the gene-side ``bg_tests`` and ``bg_calls``
    genes x peaks, and ``gene_tests`` the cis tests by bin and gene (bin * genes + gene) x peaks.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        n = tests @ w
        cis_rate = (calls @ w) / n
        rate = np.nan_to_num((bg_calls @ w) / (bg_tests @ w))
        by_gene = (gene_tests @ w).reshape(len(BINS), len(rate), -1)
        background = (by_gene * rate).sum(axis=1) / n
        return cis_rate, background, (cis_rate - background) / cis_rate


def bootstrap(rng, mats, keep, n_genes):
    """Links above background of each bootstrap draw of the kept peaks."""
    kept, n_peaks = np.flatnonzero(keep), len(keep)
    block = max(1, min(DRAWS, BLOCK // n_peaks, BLOCK // (len(BINS) * n_genes)))
    draws = []
    for start in range(0, DRAWS, block):
        k = min(block, DRAWS - start)
        picks = kept[rng.integers(0, len(kept), (len(kept), k))] * k + np.arange(k)
        w = np.bincount(picks.ravel(), minlength=n_peaks * k).reshape(n_peaks, k).astype(float)
        draws.append(estimate(w, *mats)[2])
    return np.hstack(draws)


def main(out, dataset, element_set, threads="4", null="trans"):
    out, threads = Path(out), int(threads)
    peak_set, n_strongest = peaks_of(element_set)
    sizes = chrom_sizes(dataset)
    frags = elements.read_fragments(fragments(dataset), sizes)
    peaks = io.read_narrowpeak(peak_file(out, dataset, peak_set))
    abc = abc_pairs.run(frags, peaks, n_strongest, name=dataset, chrom_sizes=sizes, threads=threads)
    counts = rna.read_counts(rna_path(dataset))
    genes = io.read_genes(reference.load().genes)
    cis, expression, ids, access, peak_ids = cis_tests(abc, frags, counts, genes, threads)

    # tested cis pairs: finite Kendall; their peaks and genes are the background pools
    k_cis = cis["kendall"].to_numpy()
    tested = np.isfinite(k_cis)
    pairs = cis[tested]
    peak_table, gene_table = pairs.drop_duplicates("peak_id"), pairs.drop_duplicates(GENE)
    peak_index, gene_index = pd.Index(peak_table["peak_id"]), pd.Index(gene_table[GENE])
    n_peaks, n_genes = len(peak_index), len(gene_index)
    chroms = pd.Index(pd.unique(pairs["chr"]))
    peak_chrom = chroms.get_indexer(peak_table["chr"])
    gene_chrom = chroms.get_indexer(gene_table["chr"])

    # gene side: each gene with GENE_TESTS peaks; element side: each peak with PEAK_TESTS genes
    rng = np.random.default_rng(0)
    g_side = np.repeat(np.arange(n_genes), GENE_TESTS)
    p_elem = np.repeat(np.arange(n_peaks), PEAK_TESTS)
    if null == "far_cis":
        tss = abc.pred.drop_duplicates(GENE).set_index(GENE)["gene_tss"]
        gene_pos = tss.reindex(gene_index).to_numpy(float)
        peak_pos = ((peak_table["start"] + peak_table["end"]) / 2).to_numpy(float)
        p_side = draw_far(rng, gene_chrom, gene_pos, peak_chrom, peak_pos, GENE_TESTS).ravel()
        g_elem = draw_far(rng, peak_chrom, peak_pos, gene_chrom, gene_pos, PEAK_TESTS).ravel()
    else:
        p_side = draw(rng, gene_chrom, peak_chrom, GENE_TESTS).ravel()
        g_elem = draw(rng, peak_chrom, gene_chrom, PEAK_TESTS).ravel()
    gene_rows = pd.Index(ids).get_indexer(gene_index)
    peak_rows = pd.Index(peak_ids).get_indexer(peak_index)
    k_bg = correlations(
        gene_rows[np.concatenate([g_side, g_elem])], peak_rows[np.concatenate([p_side, p_elem])],
        expression, access, threads,
    )  # fmt: skip
    assert np.isfinite(k_bg).all()
    cutoff = np.quantile(k_bg, QUANTILE)
    called_bg = k_bg >= cutoff
    pooled = called_bg.mean()
    k_side, called_side = k_bg[: len(g_side)], called_bg[: len(g_side)]
    called_elem = called_bg[len(g_side) :]

    n_g = np.bincount(g_side, minlength=n_genes)
    r_g = np.bincount(g_side, called_side, n_genes) / n_g
    mean_g = np.bincount(g_side, k_side, n_genes) / n_g
    sd_g = np.sqrt(np.bincount(g_side, (k_side - mean_g[g_side]) ** 2, n_genes) / (n_g - 1))
    n_p = np.bincount(p_elem, minlength=n_peaks)
    k_p = np.bincount(p_elem, called_elem, n_peaks).astype(int)
    p_value = binom.sf(k_p - 1, n_p, pooled)
    broad = p_value < BROAD_P

    p_cis = peak_index.get_indexer(pairs["peak_id"])
    g_cis = gene_index.get_indexer(pairs[GENE])
    b_cis = np.searchsorted(EDGES, pairs["distance"].to_numpy(), side="right")
    c_cis = k_cis[tested] >= cutoff
    mats = (
        incidence(b_cis, p_cis, len(BINS), n_peaks),
        incidence(b_cis[c_cis], p_cis[c_cis], len(BINS), n_peaks),
        incidence(g_side, p_side, n_genes, n_peaks),
        incidence(g_side[called_side], p_side[called_side], n_genes, n_peaks),
        incidence(b_cis * n_genes + g_cis, p_cis, len(BINS) * n_genes, n_peaks),
    )
    keeps = {"all": np.ones(n_peaks), "without_broad": (~broad).astype(float)}
    tables = []
    for name, keep in keeps.items():
        above = bootstrap(rng, mats, keep, n_genes)
        cis_rate, background, point = (x[:, 0] for x in estimate(keep[:, None], *mats))
        low, high = np.nanpercentile(above, [2.5, 97.5], axis=1)
        tables.append(pd.DataFrame({
            "peaks": name, "bin": BINS, "tests": (mats[0] @ keep).astype(int),
            "called": (mats[1] @ keep).astype(int), "cis_rate": cis_rate,
            "background": background, "above": point, "low": low, "high": high,
        }))  # fmt: skip
    table = pd.concat(tables, ignore_index=True)

    z = np.full(len(cis), np.nan)
    z[tested] = (k_cis[tested] - mean_g[g_cis]) / sd_g[g_cis]
    result = cis[["chr", "start", "end", "peak_id", GENE, "distance", "kendall"]].assign(
        z_gene=z, called=k_cis >= cutoff, broad=cis["peak_id"].isin(peak_index[broad])
    )
    folder = out / dataset / "specificity" / ("kendall" if null == "trans" else f"kendall_{null}")
    folder.mkdir(parents=True, exist_ok=True)
    result.to_parquet(folder / f"{element_set}.pairs.parquet")
    pd.DataFrame(
        {GENE: gene_index, "r_g": r_g, "null_mean": mean_g, "null_sd": sd_g, "tests": n_g}
    ).to_parquet(folder / f"{element_set}.genes.parquet")
    pd.DataFrame(
        {"peak_id": peak_index, "k_p": k_p, "tests": n_p, "p_value": p_value, "broad": broad}
    ).to_parquet(folder / f"{element_set}.peaks.parquet")
    table.to_csv(folder / f"{element_set}.distance.tsv", sep="\t", index=False)

    left_peaks = cis["peak_id"].nunique() - n_peaks
    left_genes = cis[GENE].nunique() - n_genes
    print(
        f"{dataset} {element_set}: {len(cis)} cis pairs with RNA, {tested.sum()} tested "
        f"({n_peaks} peaks, {n_genes} genes; {left_peaks} peaks and {left_genes} genes without "
        f"a finite Kendall left out)"
    )
    print(
        f"background: {len(g_side)} gene-side and {len(p_elem)} element-side tests, cutoff "
        f"{cutoff:.4f}, pooled rate {pooled:.4%}, mean r_g {r_g.mean():.4%}"
    )
    print(f"broad peaks: {broad.sum()} of {n_peaks}")
    pd.set_option("display.width", 250)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
