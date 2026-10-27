import numpy as np
import pandas as pd
import pytest

from sce2g import legacy as names
from sce2g import model, outputs, reference
from tests import legacy_reference as legacy

MODELS = reference.data_dir() / "models"
pytestmark = pytest.mark.skipif(
    not MODELS.is_dir(), reason=f"models not found in {MODELS} (see sce2g.reference.data_dir)"
)
OLD = {"element_class": "class", "is_self_promoter": "isSelfPromoter", "gene_tss": "TargetGeneTSS",
       "gene_name": "TargetGene", "element_id": "name", "e2g_score_qnorm": "E2G.Score.qnorm"}  # fmt: skip
NAMES = sorted(p.name for p in MODELS.iterdir()) if MODELS.is_dir() else []


@pytest.mark.parametrize("name", NAMES)
def test_models_count_tss_from_the_far_edge(name):
    assert model.Model.load(name).params == {"anchor": "far"}


def feature_table(m, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f: rng.lognormal(0, 2, n) for f in m.features})
    df.iloc[::7, 0] = 0
    df.iloc[::11, 1] = np.nan
    df.iloc[::13, 2] = np.inf
    df["chr"] = rng.choice([f"chr{i}" for i in range(1, 23)] + ["chrX"], n)
    df["rna_tpm"] = rng.choice([0.0, 0.5, 1.0, 3.0], n)
    df["element_class"] = rng.choice(["promoter", "genic", "intergenic"], n)
    df["is_self_promoter"] = rng.random(n) < 0.3
    return df


@pytest.mark.parametrize("name", NAMES)
def test_models_load(name):
    m = model.Model.load(name)
    assert len(m.features) == len(m.coef) == 6
    assert len(m.cv) == 23
    assert 0 < m.score_threshold < 1


@pytest.mark.parametrize("name", NAMES)
def test_predict_matches_legacy_qnorm_and_tpm(name):
    m = model.Model.load(name)
    df = feature_table(m)
    out = model.predict(df, m, cv=True)
    legacy_df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    legacy_df = legacy_df.rename(columns={"rna_tpm": "RNA_pseudobulkTPM", **OLD})
    legacy_df["E2G.Score"] = out["e2g_score"]
    legacy_df["E2G.Score.cv"] = out["e2g_score_cv"]
    legacy_df = legacy.qnorm_scores(legacy_df, m.qnorm_reference, "True")
    legacy_df = legacy.filter_by_tpm(legacy_df, m.tpm_threshold, "True")
    pd.testing.assert_frame_equal(out, names.rename(legacy_df), check_like=True)


def test_scores_are_logistic_regression():
    m = model.Model.load("scATAC_powerlaw_v3")
    df = feature_table(m).fillna(0).replace(np.inf, 0)
    x = np.log(np.abs(df[m.features].to_numpy()) + 0.01)
    expected = 1 / (1 + np.exp(-(x @ m.coef + m.intercept)))
    np.testing.assert_allclose(m.score(df), expected, rtol=1e-15)


def test_quantiles_ties_and_zeros():
    scores = np.array([0, 0, 0.2, 0.5, 0.5, 0.9])
    expected = legacy.calculate_quantiles(pd.Series(scores)).to_numpy()
    np.testing.assert_array_equal(model.quantiles(scores), expected)


@pytest.mark.parametrize("self_promoter", [True, False])
def test_threshold_and_bedpe_match_legacy(tmp_path, self_promoter):
    m = model.Model.load("multiome_powerlaw_v3")
    df = model.predict(feature_table(m), m)
    df["start"], df["end"], df["gene_tss"] = 100, 600, 5000
    df["gene_name"], df["element_id"] = "G", "chr1:100-600"
    got = model.threshold(df, 0.177, "e2g_score_qnorm", include_self_promoter=self_promoter)
    old = df.rename(columns=OLD)
    want = legacy.threshold_predictions(old, 0.177, "E2G.Score.qnorm", self_promoter)
    pd.testing.assert_frame_equal(got, names.rename(want), check_like=True)
    legacy.write_connections_bedpe_format(want, tmp_path / "x.bedpe", "E2G.Score.qnorm")
    bedpe = outputs.bedpe(got, "e2g_score_qnorm")
    bedpe["name"] = got["gene_name"] + "_" + got["element_id"]  # legacy names
    bedpe.to_csv(tmp_path / "y.bedpe", sep="\t", header=False, index=False)
    assert (tmp_path / "x.bedpe").read_text() == (tmp_path / "y.bedpe").read_text()
