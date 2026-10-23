"""sce2g with the legacy shims against legacy scE2G outputs of the two chr22 clusters."""

import numpy as np
import pandas as pd
import pytest

from tests.golden import legacy, stages

pytestmark = pytest.mark.golden

CLUSTERS = {
    name: c
    for name, c in {**legacy.chr22_clusters(), **legacy.chr22_hic_clusters()}.items()
    if c.golden.exists() and (c.hic is None or c.hic.exists())
}
if not CLUSTERS:
    pytest.skip("legacy goldens not available", allow_module_level=True)


@pytest.fixture(
    scope="module",
    params=[pytest.param(c, marks=pytest.mark.xdist_group(c)) for c in sorted(CLUSTERS)],
)
def result(request):
    return stages.run(CLUSTERS[request.param])


def differing(report: list[str]) -> dict[str, str]:
    """Columns reported as different, without the row-count line."""
    return {line.split(":")[0]: line for line in report[1:]}


def test_kendall_within_one_ulp_of_r(result):
    assert set(differing(result.reports["Kendall"])) <= {"Kendall"}
    ours = result.kendall.set_index("PairName")["Kendall"]
    old = pd.read_csv(
        result.cluster.file("Kendall/Pairs.Kendall.tsv.gz"), sep="\t", usecols=["PairName", "Kendall"],
        float_precision="round_trip",
    ).set_index("PairName")["Kendall"]  # fmt: skip
    np.testing.assert_allclose(ours.reindex(old.index), old, rtol=1e-14, atol=1e-17)


def test_arc_within_lm_rounding(result):
    assert set(differing(result.reports["ARC"])) <= {"missing columns", "Kendall", "ARC.E2G.Score"}
    old = pd.read_csv(
        result.cluster.file("ARC/EnhancerPredictionsAllPutative_ARC.tsv.gz"), sep="\t",
        usecols=["name", "TargetGene", "ARC.E2G.Score"], float_precision="round_trip",
    ).set_index(["name", "TargetGene"])["ARC.E2G.Score"]  # fmt: skip
    ours = result.arc.set_index(["name", "TargetGene"])["ARC.E2G.Score"].reindex(old.index)
    np.testing.assert_allclose(ours, old, rtol=1e-12)


@pytest.mark.parametrize("stage", ["ActivityOnly", "genomewide"])
def test_features_identical(result, stage):
    assert differing(result.reports[stage]) == {}


def test_predictions_identical_but_tied_qnorm(result):
    qnorm = {"E2G.Score.qnorm", "E2G.Score.qnorm.ignoreTPM"}
    for name in result.cluster.models:
        assert set(differing(result.reports[name])) <= qnorm
        pred, old = result.predictions[name], result.legacy_predictions(name)
        col = stages.QNORM if stages.QNORM in old else "E2G.Score.qnorm"
        diff = ~np.isclose(pred[col], old[col])
        assert np.unique(np.round(pred.loc[diff, "E2G.Score"], 12)).size <= 1


def test_thresholded_identical(result):
    for ours, old in result.thresholded.values():
        assert ours == old
