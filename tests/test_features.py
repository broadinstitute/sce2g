import numpy as np
import pandas as pd
import pytest

from sce2g import features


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
    assert features.num_tss_enh_gene(pairs(), regions, anchor=anchor).tolist() == expected


def test_num_tss_enh_gene_rejects_unknown_anchor():
    with pytest.raises(ValueError, match="anchor"):
        features.num_tss_enh_gene(pairs(), tss(1000), anchor="center")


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
