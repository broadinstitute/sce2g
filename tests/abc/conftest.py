from pathlib import Path

import pytest

from abcmodel import io, reference

DATA = reference.data_dir()
MINI = Path(__file__).parent / "data" / "mini" / "inputs"


def needs(path):
    if not path.exists():
        pytest.skip(f"reference file {path} not found (see abcmodel.reference.data_dir)")
    return path


@pytest.fixture(scope="session")
def mini():
    return MINI


@pytest.fixture(scope="session")
def ref():
    needs(DATA / "hg38" / "chrom_sizes.tsv")
    return reference.load("hg38")


@pytest.fixture(scope="session")
def hg38_sizes(ref):
    return io.read_chrom_sizes(ref.chrom_sizes)
