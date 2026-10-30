import numpy as np
import pandas as pd
import pytest

from sce2g import features
from sce2g.predictors import n_tss_between


def pairs():
    # elements on chr1, genes at TSS 1000 (downstream of the elements) or 0 (upstream)
    pred = pd.DataFrame(
        {
            "chr": "chr1",
            "start": [100, 400, 2000],
            "end": [300, 600, 2200],
            "gene_name": ["A", "A", "A"],
            "gene_tss": [1000, 1000, 1000],
        }
    )
    mid = (pred["start"] + pred["end"]) / 2
    pred["distance"] = np.abs(mid - pred["gene_tss"])
    return pred


def tss(*positions):
    return pd.DataFrame(
        {"chr": "chr1", "start": [p - 1 for p in positions], "end": [p + 1 for p in positions]}
    )


@pytest.mark.parametrize(
    ("anchor", "expected"),
    [
        ("far", [3, 2, 2]),  # spans 100-1000, 400-1000, 1000-2200
        ("near", [2, 2, 1]),  # 300-1000, 600-1000, 1000-2000
        ("midpoint", [2, 2, 2]),  # 200-1000, 500-1000, 1000-2100
        ("start", [3, 2, 1]),  # 100-1000, 400-1000, 1000-2000
        ("end", [2, 2, 2]),  # 300-1000, 600-1000, 1000-2200
    ],
)
def test_n_tss_between_anchors(anchor, expected):
    regions = tss(150, 700, 1000, 2100)
    assert n_tss_between.count(pairs(), regions, anchor=anchor).tolist() == expected


def test_n_tss_between_rejects_unknown_anchor():
    with pytest.raises(ValueError, match="anchor"):
        n_tss_between.count(pairs(), tss(1000), anchor="center")


def test_self_genic_is_overlap_with_own_gene():
    pred = pd.DataFrame(
        {
            "start": [100, 900, 5000, 100],
            "end": [600, 1100, 5500, 600],
            "element_class": ["genic", "genic", "genic", "intergenic"],
            "gene_name": ["G", "G", "G", "G"],
            "gene_id": ["ENSG1", "ENSG1", "ENSG1", "ENSG1"],
        }
    )
    genes = pd.DataFrame({"gene_name": ["G"], "gene_id": ["ENSG1"], "start": [500], "end": [1000]})
    assert features.self_genic(pred, genes).tolist() == [True, True, False, False]


def test_rna_counts_from_anndata():
    import anndata as ad
    import scipy.sparse as sp

    from sce2g import rna

    x = sp.csr_matrix(np.array([[1, 0, 3], [0, 2, 0]], dtype=float))
    adata = ad.AnnData(x, layers={"counts": x * 2})
    adata.obs_names, adata.var_names = ["c1", "c2"], ["g1", "g2", "g3"]
    counts = rna.read_counts(adata, layer="counts")
    assert counts.matrix.shape == (3, 2)
    assert counts.matrix.toarray().tolist() == [[2, 0], [0, 4], [6, 0]]
    assert list(counts.cells) == ["c1", "c2"]


def test_rna_gene_ids_from_ids_or_names():
    from sce2g import rna

    genes = pd.DataFrame({"gene_name": ["A", "B", "C"], "gene_id": ["E1", "E2", "E3"]})
    counts = rna.Counts(None, np.array(["A", "B", "X"], dtype=object), np.array([]))
    names = pd.DataFrame({"gene_name": ["A", "B", "B", "X"], "gene_id": ["E1", "E2", "E9", "E3"]})
    assert rna.gene_ids(counts, genes, names).tolist() == ["E1", "E2", "E3"]
    counts.gene_ids = np.array(["E1.4", "E5", "E3"], dtype=object)
    assert rna.gene_ids(counts, genes).tolist() == ["E1", None, "E3"]


def test_arc_integrate_keeps_abc_without_two_usable_pairs():
    from sce2g import arc

    abc = np.array([0.1, 0.2, 0.3])
    for kendall in ([np.nan, np.nan, np.nan], [0.5, np.nan, np.nan], [0.2, 0.2, 0.2]):
        with pytest.warns(UserWarning, match="ARC-E2G is ABC"):
            np.testing.assert_array_equal(arc.integrate(abc, np.array(kendall)), abc)
    out = arc.integrate(abc, np.array([0.1, 0.3, 0.2]))
    assert np.isfinite(out).all()
    assert not np.array_equal(out, abc)


def test_10x_readers_keep_gene_expression_only(tmp_path):
    import gzip

    import h5py
    import scipy.io
    import scipy.sparse as sp

    from sce2g import rna

    x = sp.csc_matrix(np.array([[1.0, 0], [0, 2], [3, 4]]))
    kinds = ["Gene Expression", "Peaks", "Gene Expression"]
    with h5py.File(tmp_path / "m.h5", "w") as f:
        g = f.create_group("matrix")
        for key, value in (("data", x.data), ("indices", x.indices), ("indptr", x.indptr)):
            g[key] = value
        g["shape"], g["barcodes"] = x.shape, [b"c1", b"c2"]
        g["features/id"], g["features/name"] = [b"E1", b"chr1:1-9", b"E3"], [b"A", b"P", b"C"]
        g["features/feature_type"] = [k.encode() for k in kinds]
    folder = tmp_path / "dir"
    folder.mkdir()
    scipy.io.mmwrite(folder / "matrix.mtx", x)
    with gzip.open(folder / "features.tsv.gz", "wt") as f:
        f.writelines(
            f"{i}\t{n}\t{k}\n" for i, n, k in zip(["E1", "P", "E3"], "APC", kinds, strict=True)
        )
    (folder / "barcodes.tsv").write_text("c1\nc2\n")
    for counts in (rna.read_counts(tmp_path / "m.h5"), rna.read_counts(folder)):
        assert list(counts.genes) == ["A", "C"]
        assert list(counts.gene_ids) == ["E1", "E3"]
        assert counts.matrix.toarray().tolist() == [[1, 0], [3, 4]]


def test_csv_counts_are_read_gzipped_or_not_whatever_the_name(tmp_path):
    import gzip

    from sce2g import rna

    text = ",c1,c2\nA,1,0\nC,3,4\n"
    (tmp_path / "plain.csv.gz").write_text(text)  # plain text despite the name
    (tmp_path / "plain.csv").write_text(text)
    with gzip.open(tmp_path / "packed.csv.gz", "wt") as f:
        f.write(text)
    for name in ("plain.csv.gz", "plain.csv", "packed.csv.gz"):
        counts = rna.read_counts(tmp_path / name)
        assert list(counts.genes) == ["A", "C"]
        assert list(counts.cells) == ["c1", "c2"]
        assert counts.matrix.toarray().tolist() == [[1, 0], [3, 4]]


def ft(features, inputs, second=None):
    n = len(features)
    return pd.DataFrame(
        {
            "feature": features, "input": inputs, "second_input": second or [np.nan] * n,
            "aggregate": ["sum"] * n, "fill": [0] * n, "label": features,
        }
    )  # fmt: skip


@pytest.mark.parametrize(
    ("table", "expected"),
    [
        (ft(["abc_score", "atac"], ["abc_score", "element_atac_normalized"]), False),
        (ft(["expression"], ["rna_tpm"]), True),
        (ft(["kendall_x_abc"], ["abc_score"], ["kendall"]), True),
        (ft(["arc_z"], ["arc_z_far_cis"]), True),
    ],
)
def test_uses_rna_reads_the_inputs(table, expected):
    assert features.uses_rna(table) is expected


def test_final_features_per_model():
    df = pd.DataFrame(
        {"element_id": ["a", "b"], "abc_score": [0.1, np.nan], "powerlaw_abc_score": [0.3, 0.4]}
    )
    megamap = features.final_features(df, ft(["abc_score"], ["abc_score"]))
    powerlaw = features.final_features(
        df, ft(["abc_score", "abc_copy"], ["powerlaw_abc_score", "powerlaw_abc_score"])
    )
    assert megamap.columns.tolist() == ["element_id", "abc_score"]
    assert megamap["abc_score"].tolist() == [0.1, 0.0]
    assert powerlaw.columns.tolist() == ["element_id", "abc_score", "abc_copy"]
    assert powerlaw["abc_score"].tolist() == powerlaw["abc_copy"].tolist() == [0.3, 0.4]
    with pytest.raises(ValueError, match="defined twice"):
        features.final_features(df, ft(["x", "x"], ["abc_score", "powerlaw_abc_score"]))
