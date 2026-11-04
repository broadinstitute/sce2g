"""Sequence and gene-neighbourhood features of a store's elements and pairs (step 5).

python seq_gene_features.py STORE_ROOT DATASET OUT_DIR

Reads the elements, pairs and genes of STORE_ROOT/DATASET/store and the hg38 genome (GENOME: FASTA
decompressed with igzip -d and indexed with pysam.faidx). Writes one table per feature group to
OUT_DIR/<group>/DATASET.parquet, keyed by element (chr, start, end) or pair (chr, start, end,
gene_id):

- ctcf_motif (elements)
  - element_ctcf_motif_odds: 2 to the power of the best log2-odds score of the JASPAR CTCF matrix
    MA0139.1 (counts plus a pseudocount of 1 per position, spread evenly over the bases;
    background 0.25 per base) over the 19 bp windows inside the element, on both strands; windows
    with N are skipped, so elements without a window are NaN. Odds, not bits, so the models'
    log(|x| + 0.01) keeps the order (about 0.69 x bits above -5 bits, floored below).
- n_expressed_tss_between (pairs)
  - n_expressed_tss_between: number of expressed genes' TSSs strictly between the element
    midpoint and the pair's TSS (one TSS per gene, so never the pair's own gene).
- gene_neighbourhood (pairs, the values of the pair's gene)
  - gene_nearest_tss_distance: distance from the gene's TSS to the nearest TSS of another gene
    (0 for a shared TSS; NaN without another gene on the chromosome).
  - gene_nearest_expressed_tss_distance: the same, to the nearest TSS of another expressed gene.

TSSs are the gene_tss of genes.parquet; expressed genes are those of the pairs with
gene_is_expressed.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pysam

FASTA = "/data/annotations/human/hg38/IGVFFI0653VCGH.fasta.gz"
GENOME = Path("/scratch/emattei/reference/hg38/GRCh38_no_alt_analysis_set.fa")
ELEMENT = ["chr", "start", "end"]
PAIR = [*ELEMENT, "gene_id"]
# JASPAR MA0139.1 (CTCF) counts: rows A, C, G, T; columns the 19 motif positions
CTCF = np.array([
    [87, 167, 281, 56, 8, 744, 40, 107, 851, 5, 333, 54, 12, 56, 104, 372, 82, 117, 402],
    [291, 145, 49, 800, 903, 13, 528, 433, 11, 0, 3, 12, 0, 8, 733, 13, 482, 322, 181],
    [76, 414, 449, 21, 0, 65, 334, 48, 32, 903, 566, 504, 890, 775, 5, 507, 307, 73, 266],
    [459, 187, 134, 36, 2, 91, 11, 324, 18, 3, 9, 341, 8, 71, 67, 17, 37, 396, 59],
])  # fmt: skip
PSEUDOCOUNT = 1.0
# base codes: A, C, G, T (either case) 0-3, anything else (N) 4
CODES = np.full(256, 4, np.uint8)
CODES[np.frombuffer(b"ACGTacgt", np.uint8)] = [0, 1, 2, 3, 0, 1, 2, 3]


def log_odds(counts: np.ndarray, pseudocount: float = PSEUDOCOUNT) -> np.ndarray:
    """Position x base log2-odds of a count matrix (bases x positions), with -inf for N."""
    freq = (counts.T + pseudocount / 4) / (counts.sum(axis=0)[:, None] + pseudocount)
    return np.column_stack([np.log2(freq / 0.25), np.full(counts.shape[1], -np.inf)])


def reverse_complement(pwm: np.ndarray) -> np.ndarray:
    """The matrix of the other strand: positions reversed, A with T and C with G swapped."""
    return pwm[::-1][:, [3, 2, 1, 0, 4]]


def best_scores(codes: np.ndarray, starts, ends, pwm: np.ndarray) -> np.ndarray:
    """Best score of ``pwm`` over the windows inside each [start, end) of ``codes``, both strands.

    NaN for intervals without a window free of N.
    """
    width = len(pwm)
    n = np.maximum(np.minimum(ends, len(codes)) - starts - width + 1, 0)
    offsets = np.cumsum(n) - n
    position = np.repeat(starts - offsets, n) + np.arange(n.sum())
    scores = np.full(len(position), -np.inf)
    for matrix in (pwm, reverse_complement(pwm)):
        strand = np.zeros(len(position))
        for k in range(width):
            strand += matrix[k, codes[position + k]]
        scores = np.maximum(scores, strand)
    best = np.full(len(n), -np.inf)
    if len(position):
        best[n > 0] = np.maximum.reduceat(scores, offsets[n > 0])
    return np.where(np.isfinite(best), best, np.nan)


def ctcf_odds(elements: pd.DataFrame, genome) -> np.ndarray:
    """element_ctcf_motif_odds of each element (module documentation)."""
    pwm = log_odds(CTCF)
    out = np.full(len(elements), np.nan)
    starts, ends = elements["start"].to_numpy(), elements["end"].to_numpy()
    with pysam.FastaFile(str(genome)) as fasta:
        for chrom, rows in elements.groupby("chr", sort=False).indices.items():
            codes = CODES[np.frombuffer(fasta.fetch(chrom).encode(), np.uint8)]
            out[rows] = best_scores(codes, starts[rows], ends[rows], pwm)
    return 2.0**out


def n_tss_between(pairs: pd.DataFrame, tss: pd.DataFrame) -> np.ndarray:
    """Number of ``tss`` (chr, gene_tss) strictly between each pair's element midpoint and TSS."""
    out = np.zeros(len(pairs), np.int64)
    sites = {chrom: np.sort(2 * t["gene_tss"].to_numpy()) for chrom, t in tss.groupby("chr")}
    starts, ends, tss2 = (pairs[c].to_numpy() for c in ("start", "end", "gene_tss"))
    for chrom, rows in pairs.groupby("chr", sort=False).indices.items():
        twice = sites.get(chrom, np.empty(0, np.int64))
        mid2 = starts[rows] + ends[rows]  # twice the midpoint
        lo, hi = np.minimum(mid2, 2 * tss2[rows]), np.maximum(mid2, 2 * tss2[rows])
        count = np.searchsorted(twice, hi, "left") - np.searchsorted(twice, lo, "right")
        out[rows] = np.maximum(count, 0)
    return out


def nearest_other(genes: pd.DataFrame, members: np.ndarray) -> np.ndarray:
    """Distance from each gene's TSS to the nearest TSS of another gene of ``members`` (a mask).

    NaN without such a gene on the chromosome.
    """
    out = np.full(len(genes), np.nan)
    tss = genes["gene_tss"].to_numpy()
    for rows in genes.groupby("chr", sort=False).indices.values():
        ref = np.sort(tss[rows][members[rows]])
        if not len(ref):
            continue
        pos = tss[rows]
        lo, hi = np.searchsorted(ref, pos, "left"), np.searchsorted(ref, pos, "right")
        same = hi - lo - members[rows].astype(np.int64)  # other genes at the same TSS
        left = np.where(lo > 0, pos - ref[np.maximum(lo - 1, 0)], np.inf)
        right = np.where(hi < len(ref), ref[np.minimum(hi, len(ref) - 1)] - pos, np.inf)
        distance = np.where(same > 0, 0.0, np.minimum(left, right))
        out[rows] = np.where(np.isfinite(distance), distance, np.nan)
    return out


def summary(values: np.ndarray) -> str:
    """Rows, share NaN, share nonzero and quantiles (0, 10, 50, 90, 100 %) of a column."""
    finite = values[~np.isnan(values)]
    quantiles = np.quantile(finite, [0, 0.1, 0.5, 0.9, 1]) if len(finite) else []
    return (
        f"{len(values)} rows, NaN {1 - len(finite) / max(len(values), 1):.4f}, "
        f"nonzero {np.mean(finite != 0):.4f}, quantiles {np.round(quantiles, 2).tolist()}"
    )


def main(store_root, dataset, out_dir, genome=GENOME):
    if not Path(f"{genome}.fai").exists():
        raise FileNotFoundError(f"{genome}.fai missing: decompress {FASTA} there, then faidx it")
    store = Path(store_root) / dataset / "store"
    elements = pd.read_parquet(store / "elements.parquet", columns=ELEMENT)
    pairs = pd.read_parquet(
        store / "pairs.parquet", columns=[*PAIR, "gene_tss", "gene_is_expressed"]
    )
    genes = pd.read_parquet(store / "genes.parquet", columns=["chr", "gene_id", "gene_tss"])
    expressed = genes["gene_id"].isin(pairs.loc[pairs["gene_is_expressed"], "gene_id"]).to_numpy()
    nearest = genes[["gene_id"]].assign(
        gene_nearest_tss_distance=nearest_other(genes, np.ones(len(genes), bool)),
        gene_nearest_expressed_tss_distance=nearest_other(genes, expressed),
    )
    tables = {
        "ctcf_motif": elements.assign(element_ctcf_motif_odds=ctcf_odds(elements, genome)),
        "n_expressed_tss_between": pairs[PAIR].assign(
            n_expressed_tss_between=n_tss_between(pairs, genes[expressed])
        ),
        "gene_neighbourhood": pairs[PAIR].merge(nearest, on="gene_id", how="left"),
    }
    for group, table in tables.items():
        path = Path(out_dir) / group / f"{dataset}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path, index=False, compression="zstd")
        for column in table.columns.drop(PAIR, errors="ignore"):
            print(f"{dataset} {column}: {summary(table[column].to_numpy(float))}")
        print(f"{dataset}: wrote {path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
