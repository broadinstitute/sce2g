import pytest

from tests.golden import check, legacy

SAMPLES = legacy.chr22_samples() | legacy.scatac_samples()
GENOME = legacy.genome_samples()
pytestmark = [
    pytest.mark.golden,
    pytest.mark.slow,
    pytest.mark.skipif(not legacy.GOLDEN.exists(), reason="legacy golden outputs not available"),
]


@pytest.mark.parametrize(
    "name",
    [pytest.param(n, marks=pytest.mark.network) if SAMPLES[n].hic else n for n in SAMPLES],
)
def test_chr22_matches_legacy(name):
    sample = SAMPLES[name]
    reports = check.reports(sample, legacy.run(sample))
    failed = [str(r) for r in reports if not r.ok]
    assert not failed, "\n".join(failed)


@pytest.mark.genome
@pytest.mark.skipif(
    not GENOME["genome_dhs_k27"].golden.exists(), reason="genome-wide legacy run not available"
)
def test_genome_matches_legacy():
    sample = GENOME["genome_dhs_k27"]
    reports = check.reports(sample, legacy.run(sample))
    failed = [str(r) for r in reports if not r.ok]
    assert not failed, "\n".join(failed)
