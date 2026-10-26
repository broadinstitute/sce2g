from unittest import mock

import pytest

from sce2g.abc import activity, score
from tests.abc.golden import check, legacy

PRECISION = {"abc_numerator"}


@pytest.mark.parametrize("name", list(legacy.mini_samples()))
def test_mini_matches_legacy(name, mini):
    sample = legacy.mini_samples()[name]
    reports = check.reports(sample, legacy.run(sample))
    failed = [str(r) for r in reports if not r.ok]
    assert not failed, "\n".join(failed)


@pytest.mark.parametrize("name", list(legacy.mini_samples()))
def test_fixes_change_only_documented_outputs(name, mini):
    sample = legacy.mini_samples()[name]
    # elements without reads are tested in test_activity and test_score
    with (
        mock.patch.object(activity, "_zero_without_signal", legacy.legacy_zero_without_signal),
        mock.patch.object(score, "scores", legacy.legacy_scores),
    ):
        fixed = {r.name: r for r in check.reports(sample, legacy.run(sample, shims=False))}
    for key in ("candidateRegions", "EnhancerList", "slim"):
        assert fixed[key].ok, str(fixed[key])
    for key in ("expressed", "nonexpressed", "variant_overlap", "full"):
        report = fixed[key]
        assert report.rows[0] == report.rows[1]
        assert set(report.mismatches) <= PRECISION, str(report)
        assert all(report.max_abs[c] < 1e-4 for c in report.mismatches), str(report)
    assert set(fixed["stats"].mismatches) <= {"n_elements", "n_distal_links"}
