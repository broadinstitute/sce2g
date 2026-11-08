"""Best match of the CTCF motif in each element's sequence (reference genome only)."""

import numpy as np
import pandas as pd

from sce2g import reference

COLUMNS = ("element_ctcf_motif_odds",)
NEEDS = ("pairs", "elements")
VERSION = 1
AGGREGATE = {"element_ctcf_motif_odds": "max"}
FILL = {"element_ctcf_motif_odds": 0}
PARAMS = {}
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


def compute(inputs) -> pd.DataFrame:
    """2 to the power of the best CTCF log2-odds score in each pair's element."""
    elements = inputs.elements
    odds = motif_odds(elements, reference.load().genome_fasta)
    rows = pd.Index(elements["element_id"]).get_indexer(inputs.pairs["element_id"])
    return pd.DataFrame({"element_ctcf_motif_odds": np.where(rows >= 0, odds[rows], np.nan)})


def motif_odds(elements: pd.DataFrame, fasta, counts: np.ndarray = CTCF) -> np.ndarray:
    """2 ** best log2-odds of the motif ``counts`` over each element, both strands.

    NaN for elements without a 19 bp window free of N, or on a chromosome the FASTA lacks.
    """
    import pysam

    pwm = log_odds(counts)
    out = np.full(len(elements), np.nan)
    starts, ends = elements["start"].to_numpy(), elements["end"].to_numpy()
    with pysam.FastaFile(str(fasta)) as genome:
        for chrom, rows in elements.groupby("chr", sort=False).indices.items():
            if chrom in genome.references:
                codes = CODES[np.frombuffer(genome.fetch(chrom).encode(), np.uint8)]
                out[rows] = best_scores(codes, starts[rows], ends[rows], pwm)
    return 2.0**out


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
