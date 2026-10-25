import pytest

from tests.abc.golden import check, legacy

PRECISION = {"activity_base_squared_enh", "ABC.Score.Numerator", "powerlaw.Score.Numerator"}


@pytest.mark.parametrize("name", list(legacy.mini_samples()))
def test_mini_matches_legacy(name, mini):
    sample = legacy.mini_samples()[name]
    reports = check.reports(sample, legacy.run(sample))
    failed = [str(r) for r in reports if not r.ok]
    assert not failed, "\n".join(failed)


@pytest.mark.parametrize("name", list(legacy.mini_samples()))
def test_fixes_change_only_documented_outputs(name, mini):
    sample = legacy.mini_samples()[name]
    fixed = {r.name: r for r in check.reports(sample, legacy.run(sample, shims=False))}
    for key in ("candidateRegions", "EnhancerList", "slim"):
        assert fixed[key].ok, str(fixed[key])
    for key in ("expressed", "nonexpressed", "variant_overlap", "full"):
        report = fixed[key]
        assert report.rows[0] == report.rows[1]
        assert set(report.mismatches) <= PRECISION, str(report)
        assert all(report.max_abs[c] < 1e-4 for c in report.mismatches), str(report)
    assert set(fixed["stats"].mismatches) <= {"nEnhancersConsidered", "nDistalEnhancersPredicted"}
