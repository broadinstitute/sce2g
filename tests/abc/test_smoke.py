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


def test_reference_files(ref):
    for path in (ref.chrom_sizes, ref.qnorm, ref.ubiquitous_genes, ref.thresholds):
        assert path.read_text().strip()
    for path in (ref.genes, ref.tss, ref.exclusion_list):
        with gzip.open(path, "rt") as f:
            assert f.readline().strip()


@pytest.mark.parametrize("genome", ["mm10", "hg19"])
def test_unknown_genome(genome):
    with pytest.raises(ValueError, match="unknown genome"):
        abc.reference.load(genome)


def test_missing_reference_file_is_explained(tmp_path, monkeypatch):
    monkeypatch.setenv("ABCMODEL_DATA", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="ABCMODEL_DATA"):
        _ = abc.reference.load().genes


def test_cli_help():
    result = CliRunner().invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "Activity-by-Contact" in result.output
