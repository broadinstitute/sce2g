import numpy as np
import pandas as pd
import pytest

from sce2g import evaluate


def data(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    signal = rng.lognormal(size=n)
    noise = rng.lognormal(size=n)
    logit = 2.0 * np.log(signal + 0.01) - 2.5
    y = rng.random(n) < 1 / (1 + np.exp(-logit))
    chroms = rng.choice([f"chr{i}" for i in range(1, 6)], n)
    return pd.DataFrame({"signal": signal, "noise": noise, "Regulated": y, "chr": chroms})


def test_better_features_score_better_with_paired_deltas():
    out = evaluate.evaluate(data(), {"noise": ["noise"], "signal": ["noise", "signal"]}, n_boot=200)
    noise, signal = out.set_index("set").loc["noise"], out.set_index("set").loc["signal"]
    assert signal["AUPRC"] > noise["AUPRC"] + 0.1
    assert signal["delta_AUPRC_low"] > 0
    assert noise["AUPRC_low"] <= noise["AUPRC"] <= noise["AUPRC_high"]
    assert np.isnan(noise.get("delta_AUPRC", np.nan))
    assert set(signal["coefficients"]) == {"noise", "signal"}


def test_evaluation_is_reproducible():
    sets = {"a": ["signal"], "b": ["signal", "noise"]}
    first = evaluate.evaluate(data(), sets, n_boot=50, seed=3)
    again = evaluate.evaluate(data(), sets, n_boot=50, seed=3)
    pd.testing.assert_frame_equal(
        first.drop(columns="coefficients"), again.drop(columns="coefficients")
    )


def test_from_stores_ignores_the_params_a_store_recorded(tmp_path, monkeypatch):
    from sce2g.store import Store
    from tests.test_predictors import toy_inputs

    store = Store.create(tmp_path / "s", toy_inputs(), {})
    store.features(["n_tss_between"], {"anchor": "near"})
    seen = []
    monkeypatch.setattr(
        evaluate, "crispr_data", lambda pairs, *args: seen.append(pairs) or pd.DataFrame()
    )
    monkeypatch.setattr(evaluate, "evaluate", lambda *args, **kwargs: None)
    evaluate.from_stores([store], pd.DataFrame(), pd.DataFrame(), {"a": ["n_tss_between"]})
    assert seen[0]["n_tss_between"].tolist() == [2, 2, 1]  # far, the default


def test_benchmark_metrics_group_tied_scores():
    y = np.array([True, False, False, True, False])
    scores = np.array([0.9, 0.9, 0.9, 0.5, 0.0])
    # points (recall, precision): (1/2, 1/3), (1, 1/2); the lowest score's point is dropped
    assert evaluate.benchmark_auprc(y, scores) == pytest.approx(
        1 / 2 * 1 / 3 + 1 / 2 * (1 / 3 + 1 / 2) / 2
    )
    assert evaluate.benchmark_precision(y, scores) == pytest.approx(1 / 2)
    assert evaluate.benchmark_precision(y, scores, recall=0.4) == pytest.approx(1 / 3)


def test_crispr_scores_take_the_largest_overlapping_score_and_zero_without_one():
    crispr = pd.DataFrame(
        {
            "dataset": "d",
            "chrom": "chr1",
            "chromStart": [100, 400, 2_000_000, 100, 100, 600],
            "chromEnd": [200, 500, 2_000_100, 200, 200, 700],
            "measuredGeneSymbol": ["A", "A", "A", "C", "B", "A"],
            "startTSS": [1000, 1000, 1000, 1000, 1000, np.nan],
            "endTSS": [1001, 1001, 1001, 1001, 1001, np.nan],
            "Regulated": [True, False, False, True, np.nan, True],
        }
    )
    genes = pd.DataFrame(
        {"chr": "chr1", "start": [750, 750], "end": [1250, 1250], "gene_name": ["A", "B"],
         "gene_id": ["ENSG1", "ENSG2"]}
    )  # fmt: skip
    predictions = pd.DataFrame(
        {"chr": "chr1", "start": [150, 190], "end": [250, 300], "gene_id": "ENSG1",
         "score": [0.5, 0.8]}
    )  # fmt: skip
    out = evaluate.crispr_scores(predictions, crispr, genes, ["score"])
    assert out[["chromStart", "score"]].values.tolist() == [[100, 0.8], [400, 0.0]]
    table = evaluate.benchmark(out.assign(other=[0.0, 1.0]), ["score", "other"], n_boot=20)
    assert table["score"].tolist() == ["score", "other"]
    assert table.loc[1, "delta_AUPRC"] == pytest.approx(
        table.loc[1, "AUPRC"] - table.loc[0, "AUPRC"]
    )


def test_feature_table_uses_predictor_defaults():
    table = evaluate.feature_table(
        ["n_tss_between", "abc_score", "my_score"], aggregate={"my_score": "max"}
    )
    assert table.set_index("feature")["aggregate"].to_dict() == {
        "n_tss_between": "max", "abc_score": "sum", "my_score": "max"
    }  # fmt: skip
    assert (table["fill"] == 0).all()
