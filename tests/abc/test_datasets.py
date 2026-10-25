import re
from pathlib import Path

import pytest

from sce2g import reference
from sce2g.abc import datasets

QUICKSTART = Path(__file__).parents[2] / "docs" / "abc" / "quickstart.md"


def test_k562_chr22_reads_the_reference_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("SCE2G_DATA", str(tmp_path))
    root = tmp_path / "examples" / "chr22"
    root.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="ENCFF860XAE"):
        datasets.k562_chr22()
    for name in ("ENCFF860XAE.chr22.sorted.se.bam", "ENCFF790GFL.chr22.sorted.se.bam"):
        (root / name).touch()
    (root / "chr22.sorted.tagAlign.gz").touch()
    data = datasets.k562_chr22()
    assert data.dhs == root / "ENCFF860XAE.chr22.sorted.se.bam"
    assert data.atac.parent == root


@pytest.mark.slow
def test_quickstart_runs(tmp_path, monkeypatch, ref):
    if not (reference.data_dir() / "examples" / "chr22").is_dir():
        pytest.skip("no example data in the reference directory")
    code = re.search(r"```python\n(.*?)```", QUICKSTART.read_text().split("## Python")[1], re.S)
    monkeypatch.chdir(tmp_path)
    namespace = {}
    exec(code.group(1), namespace)
    hits = namespace["hits"]
    assert len(hits) > 100
    assert set(hits["chr"]) == {"chr22"}
