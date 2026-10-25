import pandas as pd
import pytest

from abcmodel import sc


@pytest.fixture(scope="module")
def groups(mini):
    return pd.read_csv(mini / "groups.tsv", sep="\t").set_index("barcode")["group"]


def test_pseudobulk_groups(mini, groups):
    sources = sc.pseudobulk(mini / "fragments.tsv.gz", groups)
    assert sorted(sources) == ["g1", "g2"]
    assert all(s.total > 0 for s in sources.values())


@pytest.mark.slow
def test_predict_groups_with_macs3(mini, groups):
    pred = sc.predict_groups(
        mini / "fragments.tsv.gz", groups, genes=mini / "genes.bed", tss=mini / "tss.bed"
    )
    assert set(pred["group"]) == {"g1", "g2"}
    assert (pred["ABC.Score"] > 0.013).all()
    links = sc.link_matrix(pred, group="g1")
    assert links.shape[0] == len(
        pred[pred["group"] == "g1"][["chr", "start", "end"]].drop_duplicates()
    )


def test_predict_groups_shared_regions(mini, groups):
    regions = pd.DataFrame({"chr": "chr22", "start": range(19_500_000, 20_500_000, 2_000)}).assign(
        end=lambda d: d["start"] + 500
    )
    pred = sc.predict_groups(
        mini / "fragments.tsv.gz",
        groups,
        genes=mini / "genes.bed",
        tss=mini / "tss.bed",
        candidate_regions=regions,
        flavor="paired-insertion",
        keep_all=True,
    )
    assert pred.groupby("group").size().nunique() == 1


def test_write_tracks(tmp_path, mini, groups):
    import numpy as np
    import pyBigWig

    paths = sc.write_tracks(
        mini / "fragments.tsv.gz", groups, tmp_path, flavor="fragment", cpm=False
    )
    frags = pd.read_csv(mini / "fragments.tsv.gz", sep="\t", comment="#", header=None)
    sub = frags[frags[3].map(groups) == "g1"]
    with pyBigWig.open(str(paths["g1"])) as bw:
        total = bw.stats("chr22", 0, bw.chroms("chr22"), type="sum", exact=True)[0]
        assert total == pytest.approx(float((sub[2] - sub[1]).sum()))
        pos = 20_000_000
        covered = np.sum((sub[1] <= pos) & (sub[2] > pos))
        assert bw.values("chr22", pos, pos + 1)[0] == pytest.approx(covered)


def test_parse_regions():
    out = sc.parse_regions(["chr1:100-600", "chrX:5-10"])
    assert out.values.tolist() == [["chr1", 100, 600], ["chrX", 5, 10]]
    with pytest.raises(ValueError, match="chr1:100-600"):
        sc.parse_regions(["chr1-100"])


def test_reference_files_as_arguments(tmp_path, mini, groups, ref, monkeypatch):
    files = {
        "chrom_sizes": ref.chrom_sizes,
        "exclusion_list": ref.exclusion_list,
        "qnorm": ref.qnorm,
        "ubiquitous_genes": ref.ubiquitous_genes,
    }
    monkeypatch.setenv("ABCMODEL_DATA", str(tmp_path / "empty"))
    regions = pd.DataFrame({"chr": "chr22", "start": range(19_500_000, 20_500_000, 2_000)})
    pred = sc.predict_groups(
        mini / "fragments.tsv.gz",
        groups,
        genes=mini / "genes.bed",
        tss=mini / "tss.bed",
        candidate_regions=regions.assign(end=regions["start"] + 500),
        threshold=0.02,
        **files,
    )
    assert set(pred["group"]) == {"g1", "g2"}
    paths = sc.write_tracks(
        mini / "fragments.tsv.gz", groups, tmp_path, chrom_sizes=files["chrom_sizes"]
    )
    assert sorted(paths) == ["g1", "g2"]
