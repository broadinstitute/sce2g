"""Open4Gene's hurdle-model association of each peak with its gene, on the CRISPR-tested pairs.

python open4gene_features.py OUT DATASET [WORKERS] [chroms=chr22,...]

Open4Gene (github.com/hbliu/Open4Gene v1.1.0, AssociationTest with Celltype "All") fits, for each
peak-gene pair, a hurdle model of the gene's UMIs per cell, RNA ~ ATAC + log nCount_RNA +
percent.mt: a logistic zero part (UMIs > 0) and a zero-truncated negative binomial count part (log
link) on the cells with UMIs. The hurdle likelihood factorizes, so the parts are fitted apart,
with the estimates of pscl::hurdle(dist="negbin"): statsmodels Logit, and ztnb() for the count
part, with log alpha as pscl's log theta (statsmodels' TruncatedLFNegativeBinomialP takes alpha
itself and fails when alpha goes to 0, near Poisson counts). alpha stops at ALPHA_MIN, where the
count part is Poisson; the se of ATAC then comes from the coefficients alone, as pscl's at a
large theta. Covariates are standardized for the optimizer, which leaves ATAC's beta and se as
they are. A pair is tested with at least one cell without UMIs and MIN_CELLS
cells with UMIs and MIN_CELLS with ATAC. ATAC is the number of Tn5 cut sites of the cell in the
peak (each fragment's start and end - 1, each fragment once). Covariates stay continuous
(Open4Gene truncates them with as.integer).

Pairs: the store pairs (OUT/DATASET/store) overlapping a CRISPR pair of their gene (the training
file and the K562 screens of the validation file), and the peaks of the store's Kendall table
overlapping them for that gene (the peak-gene pairs Kendall is computed on). Cells: all cells of
the RNA matrix, as predict.cluster. Writes OUT/open4gene/DATASET.tests.parquet (one row per
peak-gene pair, with its Kendall) and adds the table `open4gene` to the store, keyed by pair, max
over the element's peaks, fill 0: o4g_zero_z and o4g_count_z (z of ATAC, clipped at 0),
o4g_tested (a peak passed the cell thresholds) and o4g_zero_r (o4g_zero_z / sqrt(cells)).
chroms= limits the run to those chromosomes and writes only OUT/open4gene/smoke/.
Run with OMP_NUM_THREADS=1 (one fit per worker process).
"""

import sys
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pysam
import scipy.sparse as sp
from common import CRISPR, ROOT, fragments, rna
from scipy import optimize, special, stats
from statsmodels.discrete.discrete_model import Logit

from sce2g import _intervals, reference, train
from sce2g import rna as _rna
from sce2g.abc import io
from sce2g.store import Store

MIN_CELLS = 5  # Open4Gene's MinNum.Cells
ALPHA_MIN, ALPHA_MAX = 1e-4, 1e4  # bounds of the count part's overdispersion
PAIR = ["chr", "start", "end", "gene_id"]
STATS = ["zero_beta", "zero_se", "zero_z", "count_beta", "count_se", "count_z"]
_DATA = {}  # expression, accessibility and covariates, shared with forked workers
# validation.py's VALIDATION (the folder `validation` shadows that module under pytest)
VALIDATION = (
    "Users/sheth/scE2G_analysis/2025_0129_gene_filtering/intersect_gene_universe/"
    "EPCrisprBenchmark_validation_data_GRCh38.intGENCODEv43.tsv.gz"
)


def crispr_pairs() -> pd.DataFrame:
    """chr, start, end and gene_id of the training CRISPR pairs and the K562 validation screens."""
    genes = io.read_genes(reference.load().tss)
    screens = train.read_crispr(ROOT / VALIDATION)
    parts = []
    for table in (train.read_crispr(ROOT / CRISPR), screens[screens["CellType"] == "K562"]):
        t = train.with_gene_ids(table, genes)
        parts.append(pd.DataFrame({"chr": t["chrom"], "start": t["chromStart"],
                                   "end": t["chromEnd"], "gene_id": t["gene_id"]}))  # fmt: skip
    return pd.concat(parts, ignore_index=True).drop_duplicates(ignore_index=True)


def tests_of(store_pairs: pd.DataFrame, kendall: pd.DataFrame, crispr: pd.DataFrame):
    """Store pairs overlapping a CRISPR pair of their gene, and their peak-gene tests.

    Returns the pairs, the tests (rows of ``kendall``), and for each pair-test link the pair row
    and the test row.
    """
    _, ib = _intervals.overlap_by_gene(crispr, store_pairs)
    pairs = store_pairs.iloc[np.unique(ib)].reset_index(drop=True)
    ip, ik = _intervals.overlap_by_gene(pairs, kendall)
    rows, link = np.unique(ik, return_inverse=True)
    return pairs, kendall.iloc[rows].reset_index(drop=True), ip, link


def cut_counts(path, peaks: pd.DataFrame, cells) -> sp.csr_matrix:
    """Peaks by cells: Tn5 cut sites (fragment start and end - 1) of each cell in each peak."""
    index = {c: i for i, c in enumerate(cells)}
    rows, cols = [], []
    with pysam.TabixFile(str(path)) as tabix:
        for row, (chrom, start, end) in enumerate(
            peaks[["chr", "start", "end"]].itertuples(index=False)
        ):
            if chrom not in tabix.contigs:
                continue
            for line in tabix.fetch(chrom, start, end):
                fields = line.split("\t", 4)
                cell = index.get(fields[3])
                if cell is None:
                    continue
                cuts = (start <= int(fields[1]) < end) + (start <= int(fields[2]) - 1 < end)
                rows += [row] * cuts
                cols += [cell] * cuts
    shape = (len(peaks), len(cells))
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=shape)


def covariates(counts: _rna.Counts) -> tuple[np.ndarray, int]:
    """Cells by covariates: log total UMIs and percent of UMIs from MT- genes (dropped without
    such genes); and the number of MT- genes."""
    total = np.asarray(counts.matrix.sum(axis=0)).ravel()
    if (total <= 0).any():
        raise ValueError("cells without UMIs")
    mt = pd.Series(counts.genes, dtype=object).str.upper().str.startswith("MT-").to_numpy()
    columns = [np.log(total)]
    if mt.any():
        columns.append(100 * np.asarray(counts.matrix[mt].sum(axis=0)).ravel() / total)
    return np.column_stack(columns), int(mt.sum())


def _coefficient(model) -> tuple[float, float, float]:
    """beta, se and z of the second column (ATAC) of a fitted model; NaN if it fails."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = model()
            beta, se = float(result.params[1]), float(result.bse[1])
    except Exception:  # singular designs, separation, failed optimizations
        return np.nan, np.nan, np.nan
    converged = result.mle_retvals.get("converged", True)
    if not converged or not np.isfinite(se) or se <= 0 or not np.isfinite(beta):
        return np.nan, np.nan, np.nan
    return beta, se, beta / se


def fit(y: np.ndarray, x: np.ndarray, covars: np.ndarray) -> dict:
    """Open4Gene's statistics of one pair: UMIs ``y`` and ATAC ``x`` per cell, cells by covariates.

    The numbers of cells with UMIs and with ATAC, whether the pair passes the cell thresholds
    (``tested``), beta, se and z of ATAC in the zero and count parts (NaN when not tested or the
    fit fails), and the Spearman rho of ATAC and UMIs.
    """
    expressing = y > 0
    out = {"n_expressing": int(expressing.sum()), "n_open": int((x > 0).sum())}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out["spearman_rho"] = float(stats.spearmanr(x, y).statistic)
    out["tested"] = bool(
        not expressing.all() and out["n_expressing"] >= MIN_CELLS and out["n_open"] >= MIN_CELLS
    )
    out.update(dict.fromkeys(STATS, np.nan))
    if not out["tested"]:
        return out
    sd = covars.std(axis=0)
    covars = (covars[:, sd > 0] - covars[:, sd > 0].mean(axis=0)) / sd[sd > 0]
    design = np.column_stack([np.ones(len(y)), x, covars])
    zero = _coefficient(
        lambda: Logit(expressing.astype(np.float64), design).fit(disp=0, maxiter=100)
    )
    beta, se, _ = ztnb(y[expressing], design[expressing])
    out.update(zip(STATS, (*zero, beta, se, beta / se), strict=True))
    return out


def ztnb_loglik(params: np.ndarray, y: np.ndarray, design: np.ndarray) -> tuple[float, np.ndarray]:
    """Log-likelihood of a zero-truncated NB2 with log link, and its gradient.

    ``params`` are the coefficients of ``design``'s columns and, last, log alpha (variance
    mu + alpha mu^2); ``y`` are counts >= 1.
    """
    alpha = np.exp(params[-1])
    r = 1 / alpha
    mu = np.exp(design @ params[:-1])
    amu = alpha * mu
    log1p_amu = np.log1p(amu)
    log_p0 = -r * log1p_amu  # log P(0) of the untruncated NB
    p_pos = -np.expm1(log_p0)
    ll = (special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
          + y * np.log(amu) - (y + r) * log1p_amu - np.log(p_pos))  # fmt: skip
    d_eta = (y - mu / p_pos) / (1 + amu)
    d_log_p0 = log1p_amu * r**2 - r * mu / (1 + amu)  # d log P(0) / d alpha
    d_alpha = (-(special.digamma(y + r) - special.digamma(r)) * r**2 + y * r
               - (y + r) * mu / (1 + amu) + log1p_amu * r**2
               + np.exp(log_p0) / p_pos * d_log_p0)  # fmt: skip
    return float(ll.sum()), np.append(design.T @ d_eta, alpha * d_alpha.sum())


def ztnb(y: np.ndarray, design: np.ndarray) -> tuple[float, float, float]:
    """beta and se of the second column of ``design`` (ATAC) in a zero-truncated NB2 of ``y``
    (counts >= 1), and alpha; NaN if the fit fails.

    Maximum likelihood over the coefficients and log alpha (L-BFGS-B, log alpha within
    ALPHA_MIN-ALPHA_MAX); se from the numerical Hessian of the analytic gradient, of the
    coefficients alone when alpha is at ALPHA_MIN (the Poisson limit).
    """
    start = np.zeros(design.shape[1] + 1)
    start[0] = np.log(y.mean())
    bounds = [(None, None)] * design.shape[1] + [(np.log(ALPHA_MIN), np.log(ALPHA_MAX))]
    with np.errstate(all="ignore"):
        result = optimize.minimize(
            lambda p: tuple(-v for v in ztnb_loglik(p, y, design)), start, jac=True,
            method="L-BFGS-B", bounds=bounds, options={"maxiter": 2000},
        )  # fmt: skip
        if not result.success or not np.all(np.isfinite(result.x)):
            return np.nan, np.nan, np.nan
        params = result.x
        k = len(params)
        hessian = np.empty((k, k))
        for j in range(k):
            step = 1e-5 * max(1.0, abs(params[j]))
            up, down = params.copy(), params.copy()
            up[j] += step
            down[j] -= step
            hessian[:, j] = (ztnb_loglik(up, y, design)[1] - ztnb_loglik(down, y, design)[1]) / (
                2 * step
            )
        hessian = (hessian + hessian.T) / 2
        free = k if params[-1] > np.log(ALPHA_MIN) + 1e-6 else k - 1
        try:
            cov = np.linalg.inv(-hessian[:free, :free])
        except np.linalg.LinAlgError:
            return np.nan, np.nan, np.nan
    se = np.sqrt(cov[1, 1]) if cov[1, 1] > 0 else np.nan
    return float(params[1]), float(se), float(np.exp(params[-1]))


def _fit_rows(rows: np.ndarray) -> list[dict]:
    """fit() of tests ``rows`` (indices into _DATA's gene and peak rows of each test)."""
    expression, access = _DATA["expression"], _DATA["accessibility"]
    out = []
    for gene_row, peak_row in _DATA["tests"][rows]:
        y = expression[gene_row].toarray().ravel()
        x = access[peak_row].toarray().ravel()
        out.append(fit(y, x, _DATA["covariates"]))
    return out


def fit_all(tests: np.ndarray, workers: int) -> pd.DataFrame:
    """fit() of every test (gene row, peak row of _DATA), in forked worker processes."""
    _DATA["tests"] = tests
    chunk = int(np.clip(len(tests) // (4 * workers), 1, 50))  # keeps every worker busy
    order = np.argsort(tests[:, 0], kind="stable")  # chunks share genes
    chunks = [order[i : i + chunk] for i in range(0, len(order), chunk)]
    with get_context("fork").Pool(workers) as pool:
        results = pool.map(_fit_rows, chunks, chunksize=1)
    table = pd.DataFrame([r for part in results for r in part])
    table.index = np.concatenate(chunks) if chunks else []
    return table.sort_index()


def pair_features(pairs, tests, pair_rows, test_rows, n_cells) -> pd.DataFrame:
    """The pairs with the max over their tests of the clipped z values, tested and zero r."""
    zero = np.clip(tests["zero_z"].to_numpy(np.float64), 0, None)
    values = {
        "o4g_zero_z": zero,
        "o4g_count_z": np.clip(tests["count_z"].to_numpy(np.float64), 0, None),
        "o4g_tested": tests["tested"].to_numpy(np.float64),
        "o4g_zero_r": zero / np.sqrt(n_cells),
    }
    out = pairs[PAIR].copy()
    for name, value in values.items():
        column = np.full(len(pairs), np.nan)
        np.fmax.at(column, pair_rows, value[test_rows])
        out[name] = np.nan_to_num(column, nan=0.0)
    return out


def main(out, dataset, workers="8", *options):
    out, workers = Path(out), int(workers)
    chroms = None
    for option in options:
        key, value = option.split("=", 1)
        if key != "chroms":
            raise ValueError(f"unknown option {option}")
        chroms = value.split(",")
    start = time.time()
    store = Store(out / dataset / "store")
    crispr = crispr_pairs()
    store_pairs = pd.read_parquet(store.root / "pairs.parquet", columns=PAIR)
    kendall = pd.read_parquet(store.root / "kendall.parquet")
    if chroms is not None:
        crispr = crispr[crispr["chr"].isin(chroms)]
        store_pairs = store_pairs[store_pairs["chr"].isin(chroms)].reset_index(drop=True)
        kendall = kendall[kendall["chr"].isin(chroms)].reset_index(drop=True)
    pairs, tests, pair_rows, test_rows = tests_of(store_pairs, kendall, crispr)
    del store_pairs, kendall
    print(f"{dataset}: {len(crispr)} CRISPR pairs, {len(pairs)} store pairs over them, "
          f"{len(tests)} peak-gene tests ({tests['peak_id'].nunique()} peaks, "
          f"{tests['gene_id'].nunique()} genes)")  # fmt: skip

    counts = _rna.read_counts(rna(dataset))
    ids = _rna.gene_ids(counts, io.read_genes(reference.load().genes))
    covars, n_mt = covariates(counts)
    present = pd.Series(ids, dtype=object)
    present = present[present.notna() & ~present.duplicated()]
    gene_rows = pd.Series(present.index.to_numpy(), index=present.to_numpy(object))
    genes = tests["gene_id"].drop_duplicates().to_numpy(object)
    genes = genes[pd.Index(gene_rows.index).get_indexer(genes) >= 0]
    _DATA["expression"] = sp.csr_matrix(counts.matrix[gene_rows[genes].to_numpy()])
    peaks = tests.drop_duplicates("peak_id")[["peak_id", "chr", "start", "end"]]
    cells = counts.cells
    del counts
    print(f"{len(cells)} cells, {n_mt} MT- genes; covariates: log UMIs"
          f"{', percent MT' if n_mt else ''}; {time.time() - start:.0f} s")  # fmt: skip
    _DATA["accessibility"] = cut_counts(fragments(dataset), peaks, cells)
    _DATA["covariates"] = covars
    print(f"cut sites in {len(peaks)} peaks: {_DATA['accessibility'].sum():.0f}; "
          f"{time.time() - start:.0f} s")  # fmt: skip

    gene_index = pd.Index(genes).get_indexer(tests["gene_id"])
    peak_index = pd.Index(peaks["peak_id"]).get_indexer(tests["peak_id"])
    fitted = gene_index >= 0
    began = time.time()
    results = fit_all(np.column_stack([gene_index, peak_index])[fitted], workers)
    results.index = np.flatnonzero(fitted)
    tests = tests.join(results.reindex(range(len(tests))))
    tests["tested"] = tests["tested"].fillna(False).astype(bool)
    tests["n_cells"] = len(cells)
    took = time.time() - began
    tested = tests["tested"]
    print(f"{fitted.sum()} tests with the gene in the RNA matrix, {tested.sum()} pass the cell "
          f"thresholds; zero part fitted {tests['zero_z'].notna().sum()}, count part "
          f"{tests['count_z'].notna().sum()}; {took:.0f} s of fits "
          f"({fitted.sum() / max(took, 1e-9):.1f} per s with {workers} workers)")  # fmt: skip
    both = tests["zero_z"].notna() & tests["kendall"].notna()
    for column in ("zero_z", "count_z", "spearman_rho"):
        ok = both & tests[column].notna()
        rho = stats.spearmanr(tests.loc[ok, column], tests.loc[ok, "kendall"]).statistic
        print(f"Spearman of {column} with kendall over {ok.sum()} tests: {rho:.3f}")

    folder = out / "open4gene" / ("smoke" if chroms else "")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{dataset}.tests.parquet"
    tests.to_parquet(path)
    table = pair_features(pairs, tests, pair_rows, test_rows, len(cells))
    table.to_parquet(folder / f"{dataset}.pairs.parquet")
    print(f"pairs with a tested peak: {table['o4g_tested'].mean():.3f}; with zero z > 0: "
          f"{(table['o4g_zero_z'] > 0).mean():.3f}; written {path}")  # fmt: skip
    if chroms is None:
        added = store.add_features(table, "open4gene", aggregate="max", fill=0, source=path)
        print(f"added to {store.root}: {', '.join(added)}")
    print(f"{time.time() - start:.0f} s in all")


if __name__ == "__main__":
    main(*sys.argv[1:])
