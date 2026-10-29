"""Relocation background of ABC links: how many score above their element placed elsewhere.

python abc_background.py OUT DATASET ELEMENT_SET [THREADS]

The ABC score of a pair is n / D_g, with n = activity x contact and D_g the sum of n over the
gene's pairs. Its relocation background is the score n / (D_g' + n) the element would get at the
same distance from a gene g' on another chromosome in the same promoter activity decile (expressed
genes), over all such genes: the pair's percentile (relocations scoring below it, ties half) and
link share (relocations scoring at least 0.013). Expressed-gene pairs that are not self-promoters
are tested. Elements with more relocation links than expected at their pairs' distances are
broad: 100 nominal relocations per pair, each expected to be a link at the pooled rate of the
pair's distance bin, one-sided test of the element's links against that Poisson binomial (normal
approximation with continuity correction), p < 1e-3. Links above background per distance bin are
(cis rate - mean link share) / cis rate, with 95% intervals over 1,000 bootstrap draws of elements,
with all elements and without the broad ones.

Writes OUT/DATASET/specificity/abc/ELEMENT_SET.{pairs,elements}.parquet and .distance.tsv.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from abc_pairs import run
from common import chrom_sizes, fragments, peak_file, peaks_of
from scipy import stats

from sce2g import elements
from sce2g.abc import io, score

THRESHOLD = 0.013  # ATAC power-law ABC threshold (abc_thresholds.tsv)
RELOCATIONS = 100  # nominal relocations per pair in the broad-effect test
BROAD_P = 1e-3
EDGES = [10_000, 50_000, 100_000, 250_000, 1_000_000]
BINS = ["[0, 10k)", "[10k, 50k)", "[50k, 100k)", "[100k, 250k)", "[250k, 1M)", "[1M, 5M]"]
RATES = ["cis_rate", "background", "above"]
DRAWS = 1000
CHUNK = 10_000_000  # draws x elements held at once by the bootstrap


def relocation(d, decile, chrom, expressed, gene, n):
    """Per pair, the shares of its matched genes on which its element scores below its own score
    (ties half) and at least THRESHOLD.

    ``d``, ``decile``, ``chrom`` and ``expressed`` are per gene, ``gene`` and ``n`` per pair.
    """
    rest = d[gene] - n  # ABC' < ABC  <=>  D_g' > D_g - n
    most = n * (1 / THRESHOLD - 1)  # ABC' >= THRESHOLD  <=>  D_g' <= n (1 / THRESHOLD - 1)
    percentile, share = np.full(len(n), np.nan), np.full(len(n), np.nan)
    cells = pd.DataFrame({"decile": decile[gene], "chrom": chrom[gene]})
    for (k, c), rows in cells.groupby(["decile", "chrom"]).indices.items():
        matched = np.sort(d[expressed & (decile == k) & (chrom != c)])
        below = np.searchsorted(matched, rest[rows], "left")
        below += np.searchsorted(matched, rest[rows], "right")
        percentile[rows] = 1 - below / (2 * len(matched))
        share[rows] = np.searchsorted(matched, most[rows], "right") / len(matched)
    percentile[n == 0] = 0.5  # scores 0 with every gene
    return percentile, share


def rates(pairs, links, background):
    """Cis rate, background and links above background."""
    cis, back = links / pairs, background / pairs
    return cis, back, (cis - back) / cis


def distance_table(sums, rng):
    """Per bin: pairs, links, and the rates with 95% intervals over bootstrap draws of elements.

    ``sums``: elements x (pairs, links, link shares) x bins.
    """
    n = len(sums)
    flat = sums.reshape(n, -1)
    step = max(1, CHUNK // n)
    draws = []
    for start in range(0, DRAWS, step):
        size = min(step, DRAWS - start)
        picks = rng.integers(0, n, (size, n)) + n * np.arange(size)[:, None]
        weights = np.bincount(picks.ravel(), minlength=size * n).reshape(size, n)
        draws.append(weights @ flat)
    draws = np.concatenate(draws).reshape(DRAWS, *sums.shape[1:]).transpose(1, 0, 2)
    total = sums.sum(0)
    table = pd.DataFrame(
        {"distance": BINS, "pairs": total[0].astype(int), "links": total[1].astype(int)}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # bins without links: -inf or NaN
        for name, value, values in zip(RATES, rates(*total), rates(*draws), strict=True):
            table[name] = value
            table[f"{name}_lo"], table[f"{name}_hi"] = np.nanpercentile(values, [2.5, 97.5], 0)
    return table


def main(out, dataset, element_set, threads="4"):
    out = Path(out)
    peak_set, n_strongest = peaks_of(element_set)
    sizes = chrom_sizes(dataset)
    frags = elements.read_fragments(fragments(dataset), sizes)
    peaks = io.read_narrowpeak(peak_file(out, dataset, peak_set))
    abc = run(frags, peaks, n_strongest, name=dataset, chrom_sizes=sizes, threads=int(threads))
    pred = abc.pred

    # numerators, gene denominators (genes as abc.score.scores) and genes
    n = pred["element_activity"].to_numpy(float) * pred["contact"].to_numpy(float)
    gene = score.gene_groups(pred)
    d = np.bincount(gene, weights=n)
    first = np.unique(gene, return_index=True)[1]
    chrom = pd.factorize(pred["chr"])[0][first]
    decile = np.minimum(pred["promoter_activity_quantile"].to_numpy()[first] * 10, 9).astype(int)
    expressed = pred["gene_is_expressed"].to_numpy(bool)
    tested = expressed & ~pred["is_self_promoter"].to_numpy(bool)
    n, gene = n[tested], gene[tested]
    percentile, share = relocation(d, decile, chrom, expressed[first], gene, n)
    link = n / d[gene] >= THRESHOLD

    # broad-effect elements: relocation links against those expected at each pair's distance
    element, ids = pd.factorize(pred["element_id"])
    e = element[tested]
    b = np.searchsorted(EDGES, pred["distance"].to_numpy()[tested], "right")
    rate = np.bincount(b, share, len(BINS)) / np.maximum(np.bincount(b, minlength=len(BINS)), 1)
    tests = RELOCATIONS * np.bincount(e, minlength=len(ids))
    calls = np.bincount(e, np.round(RELOCATIONS * share), minlength=len(ids)).astype(int)
    mean = RELOCATIONS * np.bincount(e, rate[b], len(ids))
    sd = np.sqrt(RELOCATIONS * np.bincount(e, rate[b] * (1 - rate[b]), len(ids)))
    with np.errstate(divide="ignore", invalid="ignore"):
        p_value = stats.norm.sf((calls - 0.5 - mean) / sd)
    p_value = np.where(sd > 0, p_value, (calls <= mean).astype(float))
    broad = p_value < BROAD_P

    # links above background by distance, with all elements and without the broad ones
    cell = e * len(BINS) + np.searchsorted(EDGES, pred["distance"].to_numpy()[tested], "right")
    sums = np.stack(
        [np.bincount(cell, w, minlength=len(ids) * len(BINS)) for w in (None, link, share)]
    )
    sums = sums.reshape(3, len(ids), len(BINS)).transpose(1, 0, 2)
    rng = np.random.default_rng(0)
    used = tests > 0
    table = pd.concat(
        [
            distance_table(sums[used], rng).assign(elements="all"),
            distance_table(sums[used & ~broad], rng).assign(elements="not_broad"),
        ]
    )
    table.insert(0, "elements", table.pop("elements"))

    folder = out / dataset / "specificity" / "abc"
    folder.mkdir(parents=True, exist_ok=True)
    values = np.full((2, len(pred)), np.nan)
    values[:, tested] = percentile, share
    pairs = pred[["chr", "start", "end", "gene_id", "distance", "abc_score"]].assign(
        percentile=values[0], link_share=values[1], broad=broad[element]
    )
    pairs[expressed].reset_index(drop=True).to_parquet(folder / f"{element_set}.pairs.parquet")
    rows = np.unique(element, return_index=True)[1]
    pred.iloc[rows][["chr", "start", "end"]].reset_index(drop=True).assign(
        tests=tests, calls=calls, expected=mean, p_value=p_value, broad=broad
    ).to_parquet(folder / f"{element_set}.elements.parquet")
    table.to_csv(folder / f"{element_set}.distance.tsv", sep="\t", index=False)

    pd.set_option("display.width", 250)
    print(table.round(4).to_string(index=False))
    print(
        f"{dataset} {element_set}: {len(n)} pairs, {link.sum()} links, relocation link rate by "
        f"distance {np.round(rate, 4).tolist()}, {broad.sum()} broad elements of {used.sum()}"
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
