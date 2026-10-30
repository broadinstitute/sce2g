"""Metacell correlations of peak-gene pairs, calibrated by trans and far-cis nulls.

python metacell_background.py OUT DATASET [THREADS]

The cis pairs, cells and matrices are kendall_background.py's (expressed genes of the baseline ABC
on the paper's peaks, or for a validation cell line of common.LINES on MACS3 peaks called on its
fragments). Cells are pooled as ArchR's peak-to-gene links pool them: an LSI of the
accessibility (TF-IDF, COMPONENTS components, the first dropped), then AGGREGATES seed cells in
random order, each with its K - 1 nearest neighbours, a seed kept only if it shares at most OVERLAP
of its cells with every kept aggregate. Per aggregate, accessibility and RNA counts are summed and
log-normalized (per 10,000), and each pair gets the Pearson correlation of the two across
aggregates (r). Each gene's null is the correlations of GENE_TESTS peaks drawn on other chromosomes
(trans) or at least 10 Mb away on its own (far): z = (r - null mean) / max(null sd, median null sd
over genes). Writes OUT/DATASET/specificity/metacell/PEAKS.{pairs,genes}.parquet, PEAKS being
paper_macs2 or, for the lines, macs3.
"""

import sys
from pathlib import Path

import abc_pairs
import numpy as np
import pandas as pd
import scipy.sparse as sp
from common import LINES, chrom_sizes, fragments, peak_file, peaks_of
from common import rna as rna_path
from kendall_background import MAX_CELLS, cis_tests, draw, draw_far
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors

from sce2g import elements, matrix, reference, rna
from sce2g.abc import io, peaks
from sce2g.features import GENE

AGGREGATES, K, OVERLAP = 500, 50, 0.8
COMPONENTS = 30
GENE_TESTS = 500
CHUNK = 200_000  # pairs per block of correlations


def lsi(access):
    """Cells x components of the TF-IDF of the peaks x cells accessibility, first component dropped."""
    x = sp.csr_matrix(access, dtype=np.float32)
    tf = sp.csr_matrix(x.multiply(1 / np.maximum(np.asarray(x.sum(axis=0)).ravel(), 1)))
    idf = np.log1p(x.shape[1] / np.maximum(np.asarray(x.sum(axis=1)).ravel(), 1))
    emb = TruncatedSVD(COMPONENTS, random_state=0).fit_transform(tf.multiply(idf[:, None]).T)
    emb = emb[:, 1:]
    return emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)


def aggregates(emb, rng):
    """Cells x aggregates membership matrix of overlap-limited nearest-neighbour groups."""
    k = min(K, len(emb))
    neighbours = NearestNeighbors(n_neighbors=k).fit(emb).kneighbors(emb, return_distance=False)
    kept, sets = [], []
    for seed in rng.permutation(len(emb)):
        members = set(neighbours[seed])
        if all(len(members & s) <= OVERLAP * k for s in sets):
            kept.append(neighbours[seed])
            sets.append(members)
            if len(kept) == AGGREGATES:
                break
    cols = np.repeat(np.arange(len(kept)), k)
    return sp.csr_matrix((np.ones(len(cols)), (np.concatenate(kept), cols)), (len(emb), len(kept)))


def standardized(counts, members):
    """Rows of the log-normalized aggregate sums, centred and scaled to unit norm (NaN if flat)."""
    summed = np.asarray((sp.csr_matrix(counts, dtype=np.float64) @ members).todense())
    x = np.log1p(1e4 * summed / np.maximum(summed.sum(axis=0, keepdims=True), 1))
    x -= x.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.where(norm > 0, norm, np.nan)).astype(np.float32)


def pearson(genes, peaks, gene_rows, peak_rows):
    """Correlation of each (gene row, peak row) across aggregates."""
    out = np.empty(len(gene_rows), dtype=np.float64)
    for start in range(0, len(gene_rows), CHUNK):
        g, p = gene_rows[start : start + CHUNK], peak_rows[start : start + CHUNK]
        out[start : start + CHUNK] = np.einsum("ij,ij->i", genes[g], peaks[p])
    return out


def main(out, dataset, threads="4"):
    out, threads = Path(out), int(threads)
    peak_set, n_strongest = peaks_of("paper_macs2")
    sizes = chrom_sizes(dataset)
    frags = elements.read_fragments(fragments(dataset), sizes)
    if dataset in LINES:
        peak_set = "macs3"
        chroms = pd.Categorical.from_codes(frags.chrom_codes, frags.chroms)
        called = peaks.call_fragments(
            chroms, frags.starts, frags.ends, name=dataset, threads=threads
        )
    else:
        called = io.read_narrowpeak(peak_file(out, dataset, peak_set))
    abc = abc_pairs.run(
        frags, called, n_strongest, name=dataset, chrom_sizes=sizes, threads=threads
    )
    counts = rna.read_counts(rna_path(dataset))
    genes = io.read_genes(reference.load().genes)
    cis, _, ids, access, peak_ids = cis_tests(abc, frags, counts, genes, threads)

    # aggregates of the same cells as the Kendall correlations
    cells = matrix.select_cells(list(counts.cells), MAX_CELLS)
    members = aggregates(lsi(access), np.random.default_rng(0))
    raw = counts.cells_subset(cells).matrix
    gene_ids = pd.Series(rna.gene_ids(counts, genes), dtype=object)
    rows = np.flatnonzero(gene_ids.notna().to_numpy() & ~gene_ids.duplicated().to_numpy())
    zg = standardized(raw[rows], members)  # rows in the order of ids
    zp = standardized(access, members)
    gene_row = pd.Index(ids).get_indexer(cis[GENE])
    peak_row = pd.Index(peak_ids).get_indexer(cis["peak_id"])
    cis["r_meta"] = pearson(zg, zp, gene_row, peak_row)

    # per-gene nulls: GENE_TESTS peaks per gene, trans or far-cis
    tested = cis[np.isfinite(cis["r_meta"])]
    peak_table, gene_table = tested.drop_duplicates("peak_id"), tested.drop_duplicates(GENE)
    chroms = pd.Index(pd.unique(tested["chr"]))
    peak_chrom, gene_chrom = (chroms.get_indexer(t["chr"]) for t in (peak_table, gene_table))
    tss = abc.pred.drop_duplicates(GENE).set_index(GENE)["gene_tss"]
    gene_pos = tss.reindex(gene_table[GENE]).to_numpy(float)
    peak_pos = ((peak_table["start"] + peak_table["end"]) / 2).to_numpy(float)
    g_rows = pd.Index(ids).get_indexer(gene_table[GENE])
    p_rows = pd.Index(peak_ids).get_indexer(peak_table["peak_id"])
    stats = gene_table[[GENE]].reset_index(drop=True)
    g_cis = pd.Index(gene_table[GENE]).get_indexer(cis[GENE])
    for null in ("trans", "far"):
        rng = np.random.default_rng(0)
        if null == "trans":
            picks = draw(rng, gene_chrom, peak_chrom, GENE_TESTS)
        else:
            picks = draw_far(rng, gene_chrom, gene_pos, peak_chrom, peak_pos, GENE_TESTS)
        r_bg = pearson(zg, zp, np.repeat(g_rows, GENE_TESTS), p_rows[picks.ravel()])
        r_bg = r_bg.reshape(len(gene_table), GENE_TESTS)
        mean, sd = np.nanmean(r_bg, axis=1), np.nanstd(r_bg, axis=1, ddof=1)
        stats[f"null_mean_{null}"], stats[f"null_sd_{null}"] = mean, sd
        floor = np.maximum(sd, np.nanmedian(sd))
        with np.errstate(invalid="ignore"):
            z = (cis["r_meta"].to_numpy() - mean[g_cis]) / floor[g_cis]
        cis[f"z_meta_{null}"] = np.where(g_cis >= 0, z, np.nan)

    folder = out / dataset / "specificity" / "metacell"
    folder.mkdir(parents=True, exist_ok=True)
    keep = ["chr", "start", "end", "peak_id", GENE, "distance", "kendall", "r_meta", "z_meta_trans",
            "z_meta_far"]  # fmt: skip
    cis[keep].to_parquet(folder / f"{peak_set}.pairs.parquet")
    stats.to_parquet(folder / f"{peak_set}.genes.parquet")
    both = cis[["kendall", "r_meta"]].dropna()
    print(
        f"{dataset}: {len(cells)} cells in {members.shape[1]} aggregates of {K}; {len(cis)} cis "
        f"pairs, r finite for {np.isfinite(cis['r_meta']).mean():.3f}; Spearman(Kendall, r) "
        f"{both.corr(method='spearman').iloc[0, 1]:.3f}"
    )
    for null in ("trans", "far"):
        print(f"  {null}: null mean {np.nanmean(stats[f'null_mean_{null}']):.4f}, median null sd "
              f"{np.nanmedian(stats[f'null_sd_{null}']):.4f}")  # fmt: skip


if __name__ == "__main__":
    main(*sys.argv[1:])
