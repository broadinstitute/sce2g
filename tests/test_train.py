import numpy as np
import pandas as pd
import pytest

from sce2g import model, train


def table(n=600, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.lognormal(size=(n, 2))
    logit = 1.5 * np.log(x[:, 0] + 0.01) - 1.0 * np.log(x[:, 1] + 0.01) - 0.5
    y = rng.random(n) < 1 / (1 + np.exp(-logit))
    return pd.DataFrame(
        {"chr": rng.choice(["chr1", "chr2", "chr3"], n), "a": x[:, 0], "b": x[:, 1], "Regulated": y}
    )


FEATURES = pd.DataFrame({"feature": ["a", "b"], "input": ["a", "b"], "aggregate": "max", "fill": 0})


def test_logistic_regression_is_the_likelihood_maximum():
    data = table()
    x = np.log(data[["a", "b"]].to_numpy() + 0.01)
    coef, intercept = train.logistic_regression(x, data["Regulated"].to_numpy(float))
    p = model._probability(x, coef, intercept)
    gradient = np.column_stack([np.ones(len(x)), x]).T @ (data["Regulated"] - p)
    assert np.abs(gradient).max() < 1e-8
    np.testing.assert_allclose(coef, [1.5, -1.0], atol=0.4)


def test_fit_holds_out_each_chromosome(tmp_path):
    fit = train.fit(table(), FEATURES)
    assert set(fit.cv) == {"chr1", "chr2", "chr3"}
    assert fit.predictions["e2g_score"].notna().all()
    assert len(fit.metrics) == 3
    ref = train.qnorm_reference(fit.predictions["e2g_score_full"], n=101)
    m = fit.model("toy", qnorm_reference=ref, params={"anchor": "midpoint"})
    assert 0 < m.score_threshold < 1
    train.save(m, tmp_path / "toy")
    loaded = model.Model.load(tmp_path / "toy")
    np.testing.assert_array_equal(loaded.coef, m.coef)
    assert loaded.score_threshold == m.score_threshold
    assert loaded.params == {"anchor": "midpoint"}


@pytest.mark.parametrize("recall", [0.5, 0.7])
def test_threshold_at_recall(recall):
    y = np.array([1, 1, 0, 1, 0, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.75, 0.7, 0.6, 0.5, 0.4, 0.1])
    t = train.threshold_at_recall(y, s, recall)
    assert t in s
    assert train.auprc(y, s) > 0.5


def test_crispr_overlap_aggregates_and_fills():
    feats = pd.DataFrame(
        {
            "chr": "chr1",
            "start": [100, 200, 900],
            "end": [200, 300, 1000],
            "gene_name": "G",
            "gene_id": "ENSG1",
            "a": [1.0, 3.0, 5.0],
            "b": [np.nan, 2.0, 1.0],
        }
    )
    crispr = pd.DataFrame(
        {
            "dataset": "d",
            "chrom": "chr1",
            "chromStart": [150, 500, 950],
            "chromEnd": [250, 600, 960],
            "name": ["x", "y", "z"],
            "measuredGeneSymbol": ["G", "G", "H"],
            "Regulated": [True, False, True],
        }
    )
    tss = pd.DataFrame(
        {"chr": "chr1", "start": [0], "end": [500], "gene_name": ["G"], "gene_id": ["ENSG1"]}
    )
    merged, missing = train.crispr_overlap(feats, crispr, FEATURES, tss)
    assert merged["name"].tolist() == ["x"]
    assert merged[["a", "b"]].to_numpy().tolist() == [[3.0, 2.0]]
    assert missing["name"].tolist() == ["y"]


def test_fit_on_one_chromosome_needs_a_threshold():
    data = table().assign(chr="chr1")
    fit = train.fit(data, FEATURES)
    assert fit.predictions["e2g_score"].isna().all()
    ref = train.qnorm_reference(fit.predictions["e2g_score_full"], n=11)
    with pytest.raises(ValueError, match="no held-out scores"):
        fit.model("toy", qnorm_reference=ref)
    assert fit.model("toy", qnorm_reference=ref, score_threshold=0.5).score_threshold == 0.5


def test_cv_score_uses_the_full_model_without_a_cv_model():
    data = table()
    fit = train.fit(data, FEATURES)
    fit.cv.pop("chr3")
    m = fit.model("toy", qnorm_reference=pd.DataFrame(), score_threshold=0.5)
    cv, full = m.cv_score(data), m.score(data)
    chr3 = data["chr"].to_numpy() == "chr3"
    np.testing.assert_allclose(cv[chr3], full[chr3], rtol=1e-12)
    np.testing.assert_allclose(cv[~chr3], fit.predictions["e2g_score"][~chr3], rtol=1e-12)
