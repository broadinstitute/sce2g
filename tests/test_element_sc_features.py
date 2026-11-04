"""Toy tests of validation/abc/robustness/element_sc_features.py."""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sce2g.abc.signal import Fragments

SCRIPTS = Path(__file__).parents[1] / "validation" / "abc" / "robustness"


def _script():
    os.environ.setdefault("USER", "ci")  # common.py, imported by the script, reads it
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(
        "element_sc_features", SCRIPTS / "element_sc_features.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


esf = _script()


def test_calibrated_z_floors_the_sd_at_its_median():
    genes = pd.DataFrame(
        {"gene_id": ["a", "b", "c", "d"], "kendall_null_mean_far_cis": [0.0, 0.01, 0.02, np.nan],
         "kendall_null_sd_far_cis": [0.01, 0.02, 0.001, np.nan]}
    )  # fmt: skip
    kendall = pd.DataFrame({"gene_id": ["a", "b", "c", "d", "e"], "kendall": 0.05})
    # median sd 0.01: c is floored; d has no null and e no statistics
    np.testing.assert_allclose(esf.calibrated_z(kendall, genes), [5, 2, 3, np.nan, np.nan])


def test_z_features_over_the_genes_of_overlapping_peaks():
    elements = pd.DataFrame({"chr": "chr1", "start": [100, 1000, 5000], "end": [600, 1500, 5500]})
    peaks = {"p1": (200, 300), "p2": (500, 1100), "p3": (1200, 1300)}
    tests = [("p1", "a", 2.0), ("p1", "b", 1.0), ("p1", "d", 3.0), ("p2", "a", 0.5),
             ("p2", "b", 3.0), ("p3", "a", 1.5), ("p3", "c", np.nan)]  # fmt: skip
    kendall = pd.DataFrame(
        [("chr1", *peaks[p], p, g, k) for p, g, k in tests],
        columns=["chr", "start", "end", "peak_id", "gene_id", "kendall"],
    )
    genes = pd.DataFrame(
        {"gene_id": list("abcd"), "kendall_null_mean_far_cis": 0.0, "kendall_null_sd_far_cis": 1.0}
    )
    pairs = pd.DataFrame({"element": [0, 0, 0, 1, 1, 2], "gene_id": list("abdaca")})
    best, z, rank = esf.z_features(elements, pairs, kendall, genes)
    # element 0 has p1 and p2 (a 2, b 3, d 3), element 1 p2 and p3 (a 1.5, b 3), element 2 none
    np.testing.assert_allclose(best, [3, 3, np.nan])
    np.testing.assert_allclose(z, [2, 3, 3, 1.5, np.nan, np.nan])
    np.testing.assert_allclose(rank, [3, 1, 1, 2, np.nan, np.nan])


def test_rank_in_ranks_largest_first_with_ties_best():
    ranks = esf.rank_in([0.1, 0.5, 0.5, np.nan, 2.0], ["g", "g", "g", "g", "h"])
    np.testing.assert_allclose(ranks, [3, 1, 1, np.nan, 1])


def test_pair_features_are_reciprocal_ranks_and_exp_gaps():
    pairs = pd.DataFrame(
        {"chr": "chr1", "start": [100, 100, 100, 1000, 1000], "end": [600, 600, 600, 1500, 1500],
         "gene_id": list("abcab"), "element": [0, 0, 0, 1, 1],
         "element_class": ["promoter"] * 3 + ["distal"] * 2,
         "is_self_promoter": [True, False, False, False, False],
         "abc_score": [0.5, 0.1, 0.2, 0.5, 0.3]}
    )  # fmt: skip
    z = np.array([3.0, 1.0, np.nan, 2.0, np.nan])
    table = esf.pair_features(pairs, np.array([3.0, 2.0]), z, np.array([1, 2, np.nan, 1, np.nan]))
    pd.testing.assert_frame_equal(table[esf.KEYS], pairs[esf.KEYS])
    expected = {
        "z_gene_reciprocal_rank": [1, 0.5, np.nan, 1, np.nan],
        "exp_z_gap": [1, np.exp(-2), np.nan, 1, np.nan],
        "is_other_promoter": [0, 1, 1, 0, 0],
        # gene a ties at 0.5; gene b: 0.3 above 0.1
        "abc_reciprocal_rank_in_gene": [1, 0.5, 1, 1, 1],
        # gene a: 3 above 2; the pairs without a z have none
        "z_reciprocal_rank_in_gene": [1, 1, np.nan, 0.5, np.nan],
    }
    for column, values in expected.items():
        np.testing.assert_allclose(table[column], values, err_msg=column)


@pytest.mark.parametrize("saturating", [False, True])
@pytest.mark.parametrize("block", [1 << 24, 60])
def test_dispersion_matches_brute_force(monkeypatch, block, saturating):
    monkeypatch.setattr(esf, "BLOCK", block)  # 60: blocks of two rows
    rng = np.random.default_rng(0)
    x = (rng.random((7, 30)) < rng.random((7, 1))).astype(float)
    x[3] = 0
    x[5] = 1
    p, relative = x.mean(axis=1), x.sum(axis=0) / x.sum(axis=0).mean()
    expected = np.full(7, np.nan)
    for e in np.flatnonzero(p > 0):
        terms = []
        for v, r in zip(x[e], relative, strict=True):
            m = 1 - (1 - p[e]) ** r if saturating else p[e] * r
            m = min(max(m, 1e-6), 1 - 1e-6)
            terms.append((v - m) ** 2 / (m * (1 - m)))
        expected[e] = np.mean(terms)
    np.testing.assert_allclose(esf.dispersion(sp.csc_matrix(x), saturating), expected)


def test_short_share_counts_fragments_under_147_bp():
    starts = np.array([100, 150, 400, 990, 100, 2000], dtype=np.int32)
    lengths = np.array([146, 147, 300, 20, 146, 100], dtype=np.int32)
    frags = Fragments(
        "toy", np.array([0, 0, 0, 0, 1, 0], dtype=np.int32), np.array(["chr1", "chr2"], object),
        starts, starts + lengths,
    )  # fmt: skip
    elements = pd.DataFrame(
        {"chr": ["chr1", "chr1", "chr2", "chr3", "chr1"], "start": [200, 1000, 0, 0, 5000],
         "end": [700, 1500, 50, 100, 5100]}
    )  # fmt: skip
    # [200, 700): 146, 147 and 300 bp fragments; [1000, 1500): a 20 bp one; then none
    np.testing.assert_allclose(esf.short_share(frags, elements), [1 / 3, 1, np.nan, np.nan, np.nan])


def test_aurocs_use_the_crispr_pairs_with_a_value():
    genes = pd.DataFrame(
        {"chr": "chr1", "start": [100_000], "end": [100_001], "gene_name": ["A"],
         "gene_id": ["ENSG1"]}
    )  # fmt: skip
    sites = {"c1": 120_000, "c2": 130_000, "c3": 300_000, "c4": 140_000, "c5": 150_000}
    crispr = pd.DataFrame(
        {"dataset": "toy", "chrom": "chr1", "chromStart": list(sites.values()),
         "chromEnd": [s + 500 for s in sites.values()], "name": list(sites),
         "measuredGeneSymbol": "A", "startTSS": 100_000, "endTSS": 100_001,
         "Regulated": [True, False, False, False, True]}
    )  # fmt: skip
    # c4 has no candidate element and c5's has no value: both are left out
    pairs = pd.DataFrame(
        {"chr": "chr1", "start": [119_900, 129_900, 299_900, 149_900],
         "end": [120_600, 130_600, 300_600, 150_600], "gene_id": "ENSG1",
         "f": [0.9, 0.2, 0.95, np.nan]}
    )  # fmt: skip
    row = esf.aurocs(pairs, ["f"], crispr, genes).iloc[0]
    assert (row["pairs"], row["positives"], row["band_pairs"]) == (3, 1, 2)
    assert row["coverage"] == pytest.approx(0.6)
    assert (row["auroc"], row["auroc_10k_50k"]) == (0.5, 1.0)
