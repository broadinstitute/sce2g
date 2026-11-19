"""Toy tests of open4gene_features.py.

cd validation/abc/robustness && PYTHONPATH=../../../src python -m pytest test_open4gene.py
"""

import numpy as np
import open4gene_features as of
import pandas as pd
import pysam
import pytest
from statsmodels.discrete.truncated_model import TruncatedLFNegativeBinomialP, TruncatedLFPoisson


def simulate(n=4000, seed=1):
    """Hurdle data: zero part logit(-0.5 + 0.8 ATAC + 0.6 c), count part zero-truncated NB2 with
    log mean 0.4 + 0.3 ATAC + 0.2 c and alpha 0.5; c a centred log depth."""
    rng = np.random.default_rng(seed)
    atac = rng.poisson(0.4, n).astype(float)
    depth = rng.normal(0, 0.5, n)
    detected = rng.random(n) < 1 / (1 + np.exp(-(-0.5 + 0.8 * atac + 0.6 * depth)))
    mu = np.exp(0.4 + 0.3 * atac + 0.2 * depth)
    alpha = 0.5
    y = np.zeros(n)
    for i in np.flatnonzero(detected):
        draw = 0
        while draw == 0:  # zero-truncated by rejection
            draw = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu[i]))
        y[i] = draw
    return y, atac, depth[:, None]


def test_fit_recovers_both_parts():
    y, atac, covars = simulate()
    out = of.fit(y, atac, covars)
    assert out["tested"]
    assert abs(out["zero_beta"] - 0.8) < 3 * out["zero_se"], out
    assert abs(out["count_beta"] - 0.3) < 3 * out["count_se"], out
    assert out["zero_z"] == pytest.approx(out["zero_beta"] / out["zero_se"])
    assert out["spearman_rho"] > 0


def truncated_counts(rng, mu, alpha):
    """Zero-truncated NB2 draws (Poisson when alpha is 0), by rejection."""
    y = np.zeros(len(mu))
    for i, m in enumerate(mu):
        while y[i] == 0:
            y[i] = (
                rng.poisson(m)
                if alpha == 0
                else rng.negative_binomial(1 / alpha, 1 / (1 + alpha * m))
            )
    return y


def count_data(alpha, n=3000, seed=3):
    rng = np.random.default_rng(seed)
    design = np.column_stack([np.ones(n), rng.poisson(0.5, n), rng.normal(0, 1, n)])
    y = truncated_counts(rng, np.exp(design @ [0.3, 0.25, 0.2]), alpha)
    return y, design


def test_ztnb_gradient():
    y, design = count_data(0.5)
    for params in (
        [0.2, 0.1, -0.1, np.log(0.3)],
        [0.5, 0.3, 0.2, np.log(2.0)],
        [0.3, 0.2, 0.1, -9.0],
    ):
        params = np.array(params)
        _, grad = of.ztnb_loglik(params, y, design)
        numeric = np.empty(len(params))
        for j in range(len(params)):
            step = np.zeros(len(params))
            step[j] = 1e-4  # smaller steps meet rounding near alpha 1e-4
            numeric[j] = (of.ztnb_loglik(params + step, y, design)[0]
                          - of.ztnb_loglik(params - step, y, design)[0]) / 2e-4  # fmt: skip
        assert grad == pytest.approx(numeric, rel=1e-4, abs=1e-3)


def test_ztnb_matches_statsmodels_when_it_converges():
    y, design = count_data(0.5)
    beta, se, alpha = of.ztnb(y, design)
    ref = TruncatedLFNegativeBinomialP(y, design, p=2).fit(disp=0, maxiter=500)
    assert ref.mle_retvals["converged"]
    assert beta == pytest.approx(ref.params[1], rel=1e-3)
    assert se == pytest.approx(ref.bse[1], rel=1e-2)
    assert alpha == pytest.approx(ref.params[-1], rel=1e-2)


def test_ztnb_poisson_limit():
    """Poisson counts: statsmodels' NB fails; ztnb stops at ALPHA_MIN with the Poisson fit."""
    y, design = count_data(0.0)
    beta, se, alpha = of.ztnb(y, design)
    ref = TruncatedLFPoisson(y, design).fit(disp=0)
    assert alpha == pytest.approx(of.ALPHA_MIN)
    assert beta == pytest.approx(ref.params[1], rel=1e-2)
    assert se == pytest.approx(ref.bse[1], rel=1e-2)


def test_cell_thresholds():
    y, atac, covars = simulate(n=200)
    assert not of.fit(y + 1, atac, covars)["tested"]  # no cell without UMIs
    few = np.zeros(200)
    few[:4] = 3
    assert not of.fit(few, atac, covars)["tested"]  # 4 cells with UMIs
    open_ = np.zeros(200)
    open_[:4] = 1
    out = of.fit(y, open_, covars)
    assert not out["tested"]  # 4 cells with ATAC
    assert np.isnan(out["zero_z"])


def test_cut_counts(tmp_path):
    rows = [
        ("chr1", 100, 200, "A"),  # cuts 100 (outside) and 199 (inside)
        ("chr1", 160, 180, "B"),  # both cuts inside
        ("chr1", 120, 300, "B"),  # spans the peak: no cut inside
        ("chr1", 240, 260, "C"),  # cut 240 inside, 259 outside
        ("chr1", 170, 190, "X"),  # not a cell
        ("chr2", 150, 170, "A"),  # other chromosome
    ]
    plain = tmp_path / "fragments.tsv"
    plain.write_text("".join(f"{c}\t{s}\t{e}\t{b}\t1\n" for c, s, e, b in sorted(rows)))
    path = pysam.tabix_index(str(plain), preset="bed", force=True)
    peaks = pd.DataFrame({"chr": ["chr1", "chr3"], "start": [150, 0], "end": [250, 10]})
    counts = of.cut_counts(path, peaks, ["A", "B", "C"]).toarray()
    assert counts.tolist() == [[1, 2, 1], [0, 0, 0]]


def test_pair_features_max_clip_and_fill():
    pairs = pd.DataFrame({"chr": ["chr1"] * 3, "start": [0, 100, 200], "end": [50, 150, 250],
                          "gene_id": ["G"] * 3})  # fmt: skip
    tests = pd.DataFrame({"zero_z": [2.0, 5.0, -3.0, np.nan], "count_z": [-1.0, 1.0, np.nan, np.nan],
                          "tested": [True, True, True, False]})  # fmt: skip
    # pair 0: tests 0 and 1; pair 1: test 2; pair 2: test 3
    table = of.pair_features(pairs, tests, np.array([0, 0, 1, 2]), np.array([0, 1, 2, 3]), 4)
    assert table["o4g_zero_z"].tolist() == [5.0, 0.0, 0.0]
    assert table["o4g_count_z"].tolist() == [1.0, 0.0, 0.0]
    assert table["o4g_tested"].tolist() == [1.0, 1.0, 0.0]
    assert table["o4g_zero_r"].tolist() == [2.5, 0.0, 0.0]
