import numpy as np
import pandas as pd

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


def test_feature_table_uses_predictor_defaults():
    table = evaluate.feature_table(
        ["numTSSEnhGene", "ABC.Score", "my_score"], aggregate={"my_score": "max"}
    )
    assert table.set_index("feature")["aggregate_function"].to_dict() == {
        "numTSSEnhGene": "max", "ABC.Score": "sum", "my_score": "max"
    }  # fmt: skip
    assert (table["fill_value"] == 0).all()
