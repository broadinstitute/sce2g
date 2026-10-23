import gzip

import pytest
from click.testing import CliRunner

import abcmodel as abc
from abcmodel.cli import main


def test_version():
    assert isinstance(abc.__version__, str)


def test_lazy_submodules():
    assert abc.reference.load is not None
    with pytest.raises(AttributeError):
        _ = abc.not_a_module


@pytest.mark.parametrize("genome", ["hg38", "hg19"])
def test_reference_files(genome):
    ref = abc.reference.load(genome)
    for path in (ref.chrom_sizes, ref.qnorm, ref.ubiquitous_genes, ref.thresholds):
        assert path.read_text().strip()
    for path in (ref.genes, ref.tss, ref.exclusion_list):
        with gzip.open(path, "rt") as f:
            assert f.readline().strip()


def test_unknown_genome():
    with pytest.raises(ValueError, match="unknown genome"):
        abc.reference.load("mm10")


def test_cli_help():
    result = CliRunner().invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "Activity-by-Contact" in result.output
