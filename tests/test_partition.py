"""Toy tests of partition_benchmark.py and partition_features.py (validation/abc/robustness)."""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).parents[1] / "validation" / "abc" / "robustness"


def _script(name):
    os.environ.setdefault("USER", "ci")  # common.py, imported through accuracy.py, reads it
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pb = _script("partition_benchmark")
pf = _script("partition_features")


def toy_pairs(seed=0, n_elements=30):
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_elements):
        for g in range(rng.integers(1, 5)):
            rows.append(("chr1", 1000 * e, 1000 * e + 500, f"G{e}_{g}", rng.random() < 0.3))
    pairs = pd.DataFrame(rows, columns=[*pb.ELEMENT, "gene_id", "Regulated"])
    pairs["distance"] = rng.integers(0, 200_000, len(pairs))
    pairs["score"] = rng.random(len(pairs))
    pairs.loc[rng.random(len(pairs)) < 0.1, "score"] = 0.0
    return pairs


def test_recondition_matches_brute_force():
    pairs = toy_pairs()
    element = pairs.groupby(pb.ELEMENT).ngroup()
    got = pb.recondition(pairs["score"], element)
    for e in element.unique():
        p = pairs["score"][element == e].to_numpy()
        some = 1 - np.prod(1 - p)
        expected = p / some if some > 0 else np.zeros_like(p)
        np.testing.assert_allclose(got[element == e], expected)
        assert np.all(got[element == e] <= 1 + 1e-12)


def test_recondition_of_an_element_without_scores_is_zero():
    got = pb.recondition(pd.Series([0.0, 0.0, 0.5]), pd.Series([0, 0, 1]))
    np.testing.assert_array_equal(got, [0.0, 0.0, 1.0])


def test_oracles_and_conditioning_match_brute_force():
    pairs = toy_pairs(seed=1)
    out = pb.variants(pairs, "score")
    for i, row in pairs.iterrows():
        same = (pairs[pb.ELEMENT] == row[pb.ELEMENT]).all(axis=1)
        has_positive = pairs["Regulated"][same].any()
        assert out.at[i, "is_conditioned"] == (has_positive and same.sum() >= 2)
        gene = 0.0 if has_positive and not row["Regulated"] else row["score"]
        assert out.at[i, "gene_oracle"] == gene
        assert out.at[i, "element_oracle"] == (row["score"] if has_positive else 0.0)
        best = pairs["score"][same].max()
        choice = (best if row["Regulated"] else 0.0) if has_positive else row["score"]
        assert out.at[i, "choice_oracle"] == choice
        assert out.at[i, "full"] == out.at[i, "conditioned"] == row["score"]


def test_shares_of_an_element_sum_to_one_over_its_candidates():
    rng = np.random.default_rng(2)
    element = rng.integers(0, 20, 300)
    values = rng.random(300)
    candidate = rng.random(300) < 0.6
    got = pf.shares(values, element, candidate)
    assert np.all(got[~candidate] == 0)
    for e in np.unique(element):
        rows = (element == e) & candidate
        if rows.any():
            np.testing.assert_allclose(got[rows].sum(), 1.0)
            np.testing.assert_allclose(got[rows], values[rows] / values[rows].sum())


def test_shares_of_an_element_without_signal_are_zero():
    got = pf.shares(np.array([0.0, 0.0, 2.0]), np.array([0, 0, 1]), np.array([True, True, False]))
    np.testing.assert_array_equal(got, [0.0, 0.0, 0.0])


gc = _script("gene_choice")


def toy_elements(seed=3, n_elements=25):
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_elements):
        n = rng.integers(2, 6)
        y = rng.random(n) < 0.35
        y[0] = True  # every element has a positive
        for g in range(n):
            rows.append(("chr1", 1000 * e, 1000 * e + 500, f"G{e}_{g % 4}", y[g]))
    pairs = pd.DataFrame(rows, columns=[*gc.ELEMENT, "gene_id", "Regulated"])
    pairs["element"] = pairs.groupby(gc.ELEMENT).ngroup()
    pairs["distance"] = rng.integers(0, 5, len(pairs)) * 1000.0  # ties
    pairs["kendall"] = rng.integers(0, 4, len(pairs)) / 4  # ties
    return pairs


def brute_auroc(pairs, signal, lower):
    wins = n = 0
    for _, part in pairs.groupby("element"):
        for _, p in part[part["Regulated"]].iterrows():
            for _, q in part[~part["Regulated"]].iterrows():
                if p["gene_id"] == q["gene_id"]:
                    continue
                a, b = (-p[signal], -q[signal]) if lower else (p[signal], q[signal])
                wins += 1.0 if a > b else 0.5 if a == b else 0.0
                n += 1
    return wins / n


def brute_top1(pairs, signal, lower):
    shares = []
    for _, part in pairs.groupby("element"):
        value = -part[signal] if lower else part[signal]
        shares.append(part["Regulated"][value == value.max()].mean())
    return np.mean(shares)


def test_gene_choice_auroc_and_top1_match_brute_force():
    pairs = toy_elements()
    out = gc.table(pairs, ["distance", "kendall"]).set_index("signal")
    for signal, lower in (("distance", True), ("kendall", False)):
        assert out.at[signal, "auroc"] == pytest.approx(brute_auroc(pairs, signal, lower))
        assert out.at[signal, "top1"] == pytest.approx(brute_top1(pairs, signal, lower))
        assert (
            out.at[signal, "auroc_low"] <= out.at[signal, "auroc"] <= out.at[signal, "auroc_high"]
        )
    assert out.at["distance", "delta_distance"] == 0.0


def test_gene_choice_lower_is_better_and_ties_count_half():
    pairs = pd.DataFrame(
        {"chrom": "chr1", "chromStart": 0, "chromEnd": 10, "gene_id": ["A", "B", "C"],
         "Regulated": [True, False, False], "distance": [10.0, 20.0, 10.0]}
    )  # fmt: skip
    pairs["element"] = 0
    out = gc.table(pairs, ["distance"])
    assert out["auroc"].item() == pytest.approx(0.75)  # beats B, ties C
    assert out["top1"].item() == pytest.approx(0.5)  # tied first with C
