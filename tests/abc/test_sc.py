import numpy as np
import pandas as pd
import pytest

from sce2g.abc import sc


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
    assert (pred["abc_score"] > 0.013).all()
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


def test_predict_groups_all_skipped(mini, groups):
    regions = pd.DataFrame({"chr": ["chr22"], "start": [19_500_000], "end": [19_500_500]})
    pred = sc.predict_groups(
        mini / "fragments.tsv.gz",
        groups,
        genes=mini / "genes.bed",
        tss=mini / "tss.bed",
        candidate_regions=regions,
        min_reads=10**12,
    )
    assert pred.empty


def test_predict_groups_reads_hic_once(monkeypatch, mini, groups):
    from sce2g.abc import contact

    calls = []

    def chunks(self, chrom, rows):
        calls.append(chrom)
        rows.resize(10_000)
        keys = contact._bin_key(np.arange(3900, 4100), np.arange(3900, 4100) + 1)
        values = np.ones(len(keys))
        rows.add(keys >> 32, keys & 0xFFFFFFFF, values)
        yield keys, values

    monkeypatch.setattr(contact.HiC, "_chunks", chunks)
    regions = pd.DataFrame({"chr": "chr22", "start": range(19_500_000, 20_500_000, 2_000)}).assign(
        end=lambda d: d["start"] + 500
    )
    pred = sc.predict_groups(
        mini / "fragments.tsv.gz",
        groups,
        genes=mini / "genes.bed",
        tss=mini / "tss.bed",
        candidate_regions=regions,
        hic=contact.HiC("/data/x.hic"),
        keep_all=True,
    )
    assert set(pred["group"]) == {"g1", "g2"}
    assert calls == ["chr22"]


def test_link_matrix():
    pred = pd.DataFrame(
        {
            "chr": ["chr1", "chr1", "chr1", "chr2"],
            "start": [10, 10, 10, 5],
            "end": [20, 20, 20, 9],
            "gene_id": ["B", "B", "A", "A"],
            "abc_score": [0.1, 0.3, 0.2, 0.4],
        }
    )
    links = sc.link_matrix(pred)
    expected = pd.DataFrame(
        [[0.2, 0.3], [0.4, 0.0]], index=["chr1:10-20", "chr2:5-9"], columns=["A", "B"]
    )
    pd.testing.assert_frame_equal(
        links.sparse.to_dense(), expected, check_names=False, check_index_type=False
    )
    assert (links.dtypes == pd.SparseDtype(float, 0.0)).all()
    assert links.sparse.density == 0.75


def test_reference_files_as_arguments(tmp_path, mini, groups, ref, monkeypatch):
    files = {
        "chrom_sizes": ref.chrom_sizes,
        "exclusion_list": ref.exclusion_list,
        "qnorm": ref.qnorm,
        "ubiquitous_genes": ref.ubiquitous_genes,
    }
    monkeypatch.setenv("SCE2G_DATA", str(tmp_path / "empty"))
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


def test_predict_groups_abc_options(mini, groups):
    from unittest import mock

    from sce2g.abc import io
    from sce2g.abc import signal as sig

    peaks = io.read_narrowpeak(mini.parent / "legacy/mini_atac/macs2_peaks.narrowPeak.gz")
    inputs = {
        "fragments": mini / "fragments.tsv.gz", "groups": groups, "genes": mini / "genes.bed",
        "tss": mini / "tss.bed", "group_peaks": {"g1": peaks, "g2": peaks}, "keep_all": True,
    }  # fmt: skip
    source, calls = sig._source, []

    def legacy_source(name, fragments, flavor):  # the golden shims' signature
        calls.append(name)
        return source(name, fragments, flavor)

    with mock.patch.object(sig, "_source", legacy_source):
        base = sc.predict_groups(**inputs)
    assert len(calls) == 2
    split = sc.predict_groups(
        **inputs, split_summits=True, qnorm_method="quantile", accessibility_measure="density"
    )
    for group in ("g1", "g2"):
        n_base = base.loc[base["group"] == group, "start"].nunique()
        assert split.loc[split["group"] == group, "start"].nunique() > n_base
    with pytest.raises(ValueError, match="candidate_regions"):
        sc.predict_groups(**inputs, candidate_regions=peaks, split_summits=True, qnorm_method=None)
    with pytest.raises(ValueError, match="split_summits needs"):
        sc.predict_groups(**inputs, split_summits=True)
