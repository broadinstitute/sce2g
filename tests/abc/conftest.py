from pathlib import Path

import pytest

from abcmodel import io, reference

MINI = Path(__file__).parent / "data" / "mini" / "inputs"


@pytest.fixture(scope="session")
def mini() -> Path:
    return MINI


@pytest.fixture(scope="session")
def hg38_sizes() -> dict[str, int]:
    return io.read_chrom_sizes(reference.load("hg38").chrom_sizes)
