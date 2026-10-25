import numpy as np
import pandas as pd
import pytest

from sce2g import features
from sce2g.predictors import num_tss_enh_gene


def pairs():
    # elements on chr1, genes at TSS 1000 (downstream of the elements) or 0 (upstream)
    pred = pd.DataFrame(
        {
            "chr": "chr1",
            "start": [100, 400, 2000],
            "end": [300, 600, 2200],
            "TargetGene": ["A", "A", "A"],
            "TargetGeneTSS": [1000, 1000, 1000],
        }
    )
    mid = (pred["start"] + pred["end"]) / 2
    pred["distance"] = np.abs(mid - pred["TargetGeneTSS"])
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
def test_num_tss_enh_gene_anchors(anchor, expected):
    regions = tss(150, 700, 1000, 2100)
    assert num_tss_enh_gene.count(pairs(), regions, anchor=anchor).tolist() == expected


def test_num_tss_enh_gene_rejects_unknown_anchor():
    with pytest.raises(ValueError, match="anchor"):
        num_tss_enh_gene.count(pairs(), tss(1000), anchor="center")


def test_self_genic_is_overlap_with_own_gene():
    pred = pd.DataFrame(
        {
            "start": [100, 900, 5000, 100],
            "end": [600, 1100, 5500, 600],
            "class": ["genic", "genic", "genic", "intergenic"],
            "TargetGene": ["G", "G", "G", "G"],
            "TargetGeneEnsembl_ID": ["ENSG1", "ENSG1", "ENSG1", "ENSG1"],
        }
    )
    genes = pd.DataFrame({"name": ["G"], "Ensembl_ID": ["ENSG1"], "start": [500], "end": [1000]})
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

    genes = pd.DataFrame({"name": ["A", "B", "C"], "Ensembl_ID": ["E1", "E2", "E3"]})
    counts = rna.Counts(None, np.array(["A", "B", "X"], dtype=object), np.array([]))
    names = pd.DataFrame(
        {"gene_ref_name": ["A", "B", "B", "X"], "Ensembl_ID": ["E1", "E2", "E9", "E3"]}
    )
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


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (["ABC.Score", "normalizedATAC_enh"], False),
        (["ABC.Score", "RNA_pseudobulkTPM"], True),
        (["Kendall"], True),
    ],
)
def test_uses_rna_also_adds_rna_features(names, expected):
    table = pd.DataFrame({"feature": names})
    assert features.uses_rna(names) is expected
    combined = features.combine_feature_tables([table])
    assert ("RNA_meanLogNorm" in combined["feature"].to_numpy()) is expected
