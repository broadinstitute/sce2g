"""Kendall background: correlations of genes with peaks that cannot regulate them in cis.

Each gene of the tested peak-gene pairs (those with a Kendall correlation) is correlated with
peaks of the tested pairs drawn from a null: ``trans``, peaks on other chromosomes (without
repeats), or ``far_cis``, peaks on the gene's chromosome at least ``far`` bp from its TSS (with
repeats). The mean and standard deviation of these background correlations calibrate the gene's
cis correlations (:mod:`sce2g.predictors.kendall_z`); the specificity report compares the cis
call rates with the background by distance. See the methods.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp

from sce2g import kendall
from sce2g.features import GENE

NULLS = ("trans", "far_cis")
GENE_TESTS = 100  # background peaks per gene
PEAK_TESTS = 50  # background genes per peak, for the specificity report
FAR = 10_000_000  # least distance of far-cis background peaks from the TSS
QUANTILE = 0.99  # tests are called from this quantile of the gene-side background on
BROAD_P = 1e-3  # p-value under which a peak is broad
DRAWS = 1000  # bootstrap draws of the specificity report
EDGES = (10_000, 50_000, 100_000, 250_000, 1_000_000)  # distance bins, closed on the left
BINS = ("0-10k", "10k-50k", "50k-100k", "100k-250k", "250k-1M", "1M-5M")
BLOCK = 2**24  # numbers held per block of bootstrap draws


def nulls(
    cis: pd.DataFrame,
    matrices: kendall.Matrices,
    genes: pd.DataFrame,
    null: str,
    *,
    specificity: bool = False,
    gene_tests: int = GENE_TESTS,
    peak_tests: int = PEAK_TESTS,
    far: int = FAR,
    seed: int = 0,
    threads: int | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame] | None]:
    """Background statistics of the genes and, with ``specificity``, the specificity report.

    Parameters
    ----------
    cis
        Peak-gene pairs with their Kendall correlation; ``matrices`` holds the cells they were
        computed from (:func:`sce2g.kendall.expression_tests`).
    genes
        Genes with their TSS (``gene_tss``).
    null
        ``trans``, ``far_cis`` or ``both``.
    gene_tests, peak_tests
        Background peaks per gene, and background genes per peak of the specificity report.
    far
        Least distance of far-cis background tests between TSS and peak midpoint.
    seed
        Seed of the draws, the same for each null.

    Returns
    -------
    The genes of the tested pairs with, per null, the mean, standard deviation and call rate of
    their background correlations and the call cutoff
    (``kendall_null_{mean,sd,rate,cutoff}_<null>``); genes without enough eligible peaks get
    NaN, with a warning. With ``specificity``, the tables of :func:`report` (``distance`` and
    ``peaks``) of each null, else None.
    """
    kinds = NULLS if null == "both" else (null,)
    if not set(kinds) <= set(NULLS):
        raise ValueError(f"unknown Kendall null {null!r}: use {', '.join(NULLS)} or both")
    tss = genes.drop_duplicates(GENE).set_index(GENE)["gene_tss"]
    tested = cis[np.isfinite(cis["kendall"].to_numpy())]
    gene_pool, peak_pool = pools(tested, matrices, tss)
    if gene_pool["pos"].isna().any():
        raise ValueError("genes of the Kendall pairs without a TSS in the gene table")
    out = gene_pool[[GENE]].copy()
    distance, peaks = [], []
    for kind in kinds:
        rng = np.random.default_rng(seed)
        drawn, picks = draw(rng, kind, gene_pool, peak_pool, gene_tests, far)
        gene_rows = np.repeat(np.flatnonzero(drawn), gene_tests)
        k = correlations(matrices, gene_pool, peak_pool, gene_rows, picks.ravel(), threads)
        cutoff = np.quantile(k, QUANTILE) if k.size else np.nan
        by_gene = np.full((len(gene_pool), gene_tests), np.nan)
        by_gene[drawn] = k.reshape(-1, gene_tests)
        out[f"kendall_null_mean_{kind}"] = by_gene.mean(axis=1)
        out[f"kendall_null_sd_{kind}"] = by_gene.std(axis=1, ddof=1)
        out[f"kendall_null_rate_{kind}"] = np.where(drawn, (by_gene >= cutoff).mean(axis=1), np.nan)
        out[f"kendall_null_cutoff_{kind}"] = np.where(drawn, cutoff, np.nan)
        if specificity:
            tables = report(
                rng, kind, tested, gene_pool, peak_pool, (gene_rows, picks.ravel(), k >= cutoff),
                cutoff, matrices, n=peak_tests, far=far, threads=threads,
            )  # fmt: skip
            distance.append(tables[0])
            peaks.append(tables[1])
    if not specificity:
        return out, None
    return out, {
        "distance": pd.concat(distance, ignore_index=True),
        "peaks": pd.concat(peaks, ignore_index=True),
    }


def pools(
    tested: pd.DataFrame, matrices: kendall.Matrices, tss: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Genes and peaks of the tested pairs, the items background tests are drawn from.

    Each has a chromosome code (``chrom``), a position (``pos``: TSS, or peak midpoint) and its
    column in ``matrices`` (``column``); ``tss`` is indexed by ``gene_id``.
    """
    chroms = pd.Index(pd.unique(tested["chr"]))
    genes = tested.drop_duplicates(GENE)
    peaks = tested.drop_duplicates("peak_id")
    gene_pool = pd.DataFrame(
        {
            GENE: genes[GENE].to_numpy(),
            "chrom": chroms.get_indexer(genes["chr"]),
            "pos": tss.reindex(genes[GENE]).to_numpy(np.float64),
            "column": pd.Index(matrices.genes).get_indexer(genes[GENE]),
        }
    )
    peak_pool = pd.DataFrame(
        {
            "peak_id": peaks["peak_id"].to_numpy(),
            "chrom": chroms.get_indexer(peaks["chr"]),
            "pos": ((peaks["start"] + peaks["end"]) / 2).to_numpy(np.float64),
            "column": pd.Index(matrices.peaks).get_indexer(peaks["peak_id"]),
        }
    )
    return gene_pool, peak_pool


def draw(
    rng: np.random.Generator,
    null: str,
    rows: pd.DataFrame,
    pool: pd.DataFrame,
    n: int,
    far: int = FAR,
) -> tuple[np.ndarray, np.ndarray]:
    """``n`` background items of ``pool`` for each of ``rows`` (both with ``chrom`` and ``pos``).

    Returns whether each row has enough eligible items, and the pool indices drawn for those that
    do (one row of ``n`` each); the others are left out with a warning.
    """
    if null == "trans":
        picks = draw_trans(rng, rows["chrom"].to_numpy(), pool["chrom"].to_numpy(), n)
    else:
        picks = draw_far(
            rng, rows["chrom"].to_numpy(), rows["pos"].to_numpy(), pool["chrom"].to_numpy(),
            pool["pos"].to_numpy(), n, far,
        )  # fmt: skip
    drawn = picks[:, 0] >= 0
    if not drawn.all():
        what, items = ("genes", "peaks") if GENE in rows else ("peaks", "genes")
        warnings.warn(
            f"{null} Kendall background: {(~drawn).sum()} of {len(drawn)} {what} without enough "
            f"eligible {items} are left out",
            stacklevel=2,
        )
    return drawn, picks[drawn]


def draw_trans(
    rng: np.random.Generator, chrom: np.ndarray, pool_chrom: np.ndarray, n: int
) -> np.ndarray:
    """``n`` distinct pool items for each row, on chromosomes other than the row's ``chrom``.

    Rows with fewer than ``n`` such items get -1.
    """
    size = np.bincount(pool_chrom, minlength=chrom.max(initial=0) + 1)
    order = np.argsort(pool_chrom, kind="stable")
    first = (np.cumsum(size) - size)[chrom][:, None]
    own = size[chrom][:, None]
    other = len(pool_chrom) - own
    ok = other[:, 0] >= n
    first, own, other = first[ok], own[ok], other[ok]
    picks = rng.integers(0, other, (len(other), n))
    while True:  # redraw repeated items until each row's are distinct
        picks.sort(axis=1)
        repeated = np.zeros(picks.shape, bool)
        repeated[:, 1:] = picks[:, 1:] == picks[:, :-1]
        if not repeated.any():
            break
        picks[repeated] = rng.integers(0, np.broadcast_to(other, picks.shape)[repeated])
    out = np.full((len(chrom), n), -1)
    out[ok] = order[picks + (picks >= first) * own]
    return out


def draw_far(
    rng: np.random.Generator,
    chrom: np.ndarray,
    pos: np.ndarray,
    pool_chrom: np.ndarray,
    pool_pos: np.ndarray,
    n: int,
    far: int = FAR,
) -> np.ndarray:
    """``n`` pool items for each row, with repeats, on its ``chrom`` at least ``far`` from ``pos``.

    Rows without such items get -1.
    """
    order = np.lexsort((pool_pos, pool_chrom))
    key = pool_chrom[order] * 1e10 + pool_pos[order]  # sorted by chromosome, then position
    first = np.searchsorted(key, chrom * 1e10, "left")
    last = np.searchsorted(key, (chrom + 1) * 1e10, "left")
    below = np.searchsorted(key, chrom * 1e10 + pos - far, "right") - first
    above = np.searchsorted(key, chrom * 1e10 + pos + far, "left")
    eligible = below + last - above
    ok = eligible > 0
    first, below, above = first[ok, None], below[ok, None], above[ok, None]
    u = (rng.random((ok.sum(), n)) * eligible[ok, None]).astype(np.int64)
    out = np.full((len(chrom), n), -1)
    out[ok] = order[np.where(u < below, first + u, above + u - below)]
    return out


def correlations(
    matrices: kendall.Matrices,
    gene_pool: pd.DataFrame,
    peak_pool: pd.DataFrame,
    gene_rows: np.ndarray,
    peak_rows: np.ndarray,
    threads: int | None = None,
) -> np.ndarray:
    """Kendall correlations of tests given as rows of the gene and peak pools."""
    return kendall.tau(
        matrices.expression, matrices.accessibility, gene_pool["column"].to_numpy()[gene_rows],
        peak_pool["column"].to_numpy()[peak_rows], threads=threads,
    )  # fmt: skip


def report(
    rng: np.random.Generator,
    null: str,
    tested: pd.DataFrame,
    gene_pool: pd.DataFrame,
    peak_pool: pd.DataFrame,
    gene_tests: tuple[np.ndarray, np.ndarray, np.ndarray],
    cutoff: float,
    matrices: kendall.Matrices,
    *,
    n: int = PEAK_TESTS,
    far: int = FAR,
    threads: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Broad peaks, and cis call rates by distance against the background of one null.

    ``gene_tests`` are the gene side's tests: gene and peak pool rows, and whether each is
    called (at or above ``cutoff``).

    - Element side: each peak is tested with ``n`` genes drawn from the null. A peak is broad
      when its calls exceed the element side's call rate (one-sided binomial test,
      p < ``BROAD_P``).
    - Distance table: per bin of distance between peak midpoint and TSS, the call rate of the
      cis tests of genes with a background, the background rate (each gene's call rate
      averaged over its cis tests), and the links above background
      ``(cis rate - background) / cis rate``, with 95% intervals from ``DRAWS`` bootstrap draws
      of the peaks. ``without_broad`` rows leave broad peaks out of both sides, with the cutoff
      and flags fixed.

    Returns the distance table and the peaks with their element-side tests, calls, p-value and
    flag.
    """
    from scipy.stats import binom

    n_genes, n_peaks = len(gene_pool), len(peak_pool)
    drawn, picks = draw(rng, null, peak_pool, gene_pool, n, far)
    peak_rows = np.repeat(np.flatnonzero(drawn), n)
    k = correlations(matrices, gene_pool, peak_pool, picks.ravel(), peak_rows, threads)
    called = k >= cutoff
    n_tests = np.bincount(peak_rows, minlength=n_peaks)
    n_called = np.bincount(peak_rows[called], minlength=n_peaks)
    rate = called.mean() if called.size else np.nan
    p_value = np.where(drawn, binom.sf(n_called - 1, n_tests, rate), np.nan)
    broad = p_value < BROAD_P
    peaks = pd.DataFrame(
        {"null": null, "peak_id": peak_pool["peak_id"], "n_tests": n_tests,
         "n_called": n_called, "p_value": p_value, "is_broad": broad}
    )  # fmt: skip

    g_side, p_side, c_side = gene_tests
    g_cis = pd.Index(gene_pool[GENE]).get_indexer(tested[GENE])
    p_cis = pd.Index(peak_pool["peak_id"]).get_indexer(tested["peak_id"])
    mid = (tested["start"] + tested["end"]).to_numpy() / 2
    b_cis = np.searchsorted(EDGES, np.abs(mid - gene_pool["pos"].to_numpy()[g_cis]), "right")
    c_cis = tested["kendall"].to_numpy() >= cutoff
    use = (np.bincount(g_side, minlength=n_genes) > 0)[g_cis]  # genes with a background
    b_cis, g_cis, p_cis, c_cis = b_cis[use], g_cis[use], p_cis[use], c_cis[use]
    mats = (
        _incidence(b_cis, p_cis, len(BINS), n_peaks),
        _incidence(b_cis[c_cis], p_cis[c_cis], len(BINS), n_peaks),
        _incidence(g_side, p_side, n_genes, n_peaks),
        _incidence(g_side[c_side], p_side[c_side], n_genes, n_peaks),
        _incidence(b_cis * n_genes + g_cis, p_cis, len(BINS) * n_genes, n_peaks),
    )
    tables = []
    for name, keep in (("all", np.ones(n_peaks)), ("without_broad", (~broad).astype(float))):
        above = _bootstrap(rng, mats, keep, n_genes)
        cis_rate, background, point = (x[:, 0] for x in _estimate(keep[:, None], *mats))
        with warnings.catch_warnings():  # bins without tests or calls
            warnings.simplefilter("ignore", RuntimeWarning)
            low, high = np.nanpercentile(above, [2.5, 97.5], axis=1)
        tables.append(
            pd.DataFrame(
                {"null": null, "peaks": name, "bin": BINS,
                 "n_tests": (mats[0] @ keep).astype(int), "n_called": (mats[1] @ keep).astype(int),
                 "cis_rate": cis_rate, "background_rate": background, "above_background": point,
                 "above_background_low": low, "above_background_high": high}
            )
        )  # fmt: skip
    return pd.concat(tables, ignore_index=True), peaks


def _incidence(rows, peaks, n_rows, n_peaks) -> sp.csr_matrix:
    """Sparse ``n_rows`` by peaks matrix counting the tests at (row, peak)."""
    return sp.csr_matrix((np.ones(len(peaks)), (rows, peaks)), shape=(n_rows, n_peaks))


def _estimate(w, tests, calls, bg_tests, bg_calls, gene_tests):
    """Cis rate, background and links above background per bin, per column of peak weights.

    Cis ``tests`` and ``calls`` are bins by peaks, the gene-side ``bg_tests`` and ``bg_calls``
    genes by peaks, and ``gene_tests`` the cis tests by bin and gene (bin * genes + gene) by
    peaks.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        n = tests @ w
        cis_rate = (calls @ w) / n
        rate = np.nan_to_num((bg_calls @ w) / (bg_tests @ w))
        by_gene = (gene_tests @ w).reshape(len(BINS), len(rate), w.shape[1])
        background = (by_gene * rate).sum(axis=1) / n
        return cis_rate, background, (cis_rate - background) / cis_rate


def _bootstrap(rng, mats, keep, n_genes) -> np.ndarray:
    """Links above background (bins by draws) of bootstrap draws of the kept peaks."""
    kept, n_peaks = np.flatnonzero(keep), len(keep)
    if not len(kept):
        return np.full((len(BINS), DRAWS), np.nan)
    block = max(1, min(DRAWS, BLOCK // n_peaks, BLOCK // (len(BINS) * n_genes)))
    draws = []
    for start in range(0, DRAWS, block):
        k = min(block, DRAWS - start)
        picks = kept[rng.integers(0, len(kept), (len(kept), k))] * k + np.arange(k)
        w = np.bincount(picks.ravel(), minlength=n_peaks * k).reshape(n_peaks, k).astype(float)
        draws.append(_estimate(w, *mats)[2])
    return np.hstack(draws)
