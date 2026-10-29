from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sce2g import legacy, model


def test_signal_columns():
    assert legacy.column("DHS.RPM", "elements") == "element_dhs_rpm"
    assert (
        legacy.column("H3K27ac.RPKM.quantile.TSS1Kb", "genes") == "promoter_h3k27ac_rpkm_quantile"
    )
    assert legacy.column("ATAC.RPKM", "genes") == "gene_atac_rpkm"
    assert legacy.column("DHS.dnase.bam.readCount", "elements") is None
    assert legacy.column("table.tsv.Expression", "genes") is None
    assert legacy.column("name", "genes") == "gene_name"
    assert legacy.column("name") == "element_id"


def test_rename_pairs_without_hic():
    old = pd.DataFrame(
        columns=[
            "name",
            "TargetGene",
            "powerlaw_contact",
            "ABC.Score",
            "powerlaw.Score",
            "CellType",
        ]
    )
    assert list(legacy.rename(old).columns) == ["element_id", "gene_name", "contact", "abc_score"]


def test_feature_table():
    old = pd.DataFrame(
        {
            "feature": ["numTSSEnhGene", "ABC.Score"],
            "input_col": ["numTSSEnhGene", "powerlaw.Score"],
            "second_input": [None, None],
            "aggregate_function": ["max", "sum"],
            "fill_value": [0, 0],
            "nice_name": ["a", "b"],
        }
    )
    new = legacy.feature_table(old)
    assert new["feature"].tolist() == ["n_tss_between", "abc_score"]
    assert new["input"].tolist() == ["n_tss_between", "powerlaw_abc_score"]


def test_legacy_denominator_is_not_kept():
    # legacy ABC.Denominator is 1 / abc_denominator
    old = pd.DataFrame(columns=["ABC.Numerator", "ABC.Denominator"])
    assert list(legacy.rename(old).columns) == ["abc_numerator"]
    table = pd.DataFrame(
        {
            "feature": ["ABC.Denominator"],
            "input_col": ["ABC.Denominator"],
            "second_input": [None],
            "aggregate_function": ["mean"],
            "fill_value": [0],
            "nice_name": ["a"],
        }
    )
    with pytest.raises(ValueError, match=r"ABC\.Denominator"):
        legacy.feature_table(table)


def test_gene_classes_get_the_id_of_their_name_and_chromosome():
    classes = pd.DataFrame(
        {
            "gene_name": ["A", "A", "B", "C"],
            "chr": ["chr1", "chr2", "chr1", "chr3"],
            "gene_is_ubiquitous_uniform": [True, False, True, True],
        }
    )
    genes = pd.DataFrame(
        {
            "chr": ["chr1", "chr2", "chr1", "chr4"],
            "gene_name": ["A", "A", "B", "C"],
            "gene_id": ["ENSG1", "ENSG2", "ENSG3", "ENSG4"],
        }
    )
    out = legacy.gene_classes_by_id(classes, genes)
    assert out["gene_id"].tolist() == ["ENSG1", "ENSG2", "ENSG3"]
    assert out["gene_is_ubiquitous_uniform"].tolist() == [True, False, True]


def test_gene_classes_need_genes(tmp_path):
    source = tmp_path / "classes.tsv"
    pd.DataFrame({"TargetGene": ["A"], "gene_chr": ["chr1"]}).to_csv(source, sep="\t", index=False)
    with pytest.raises(ValueError, match="need genes"):
        legacy.convert_table(source, tmp_path / "out.tsv", "gene_classes")


def test_every_legacy_column_is_documented():
    page = (Path(__file__).parents[1] / "docs" / "from-legacy.md").read_text()
    for table in legacy.TABLES.values():
        for name in table:
            assert f"`{name}`" in page, name


def test_rename_drops_duplicate_targets():
    old = pd.DataFrame(columns=["name", "normalized_atac", "normalizedATAC_enh", "CellType"])
    assert list(legacy.rename(old, "elements").columns) == ["element_id", "element_atac_normalized"]
    assert list(legacy.rename(pd.DataFrame(columns=["name", "CellType"]), "genes").columns) == [
        "gene_name"
    ]


def test_convert_pickled_model(tmp_path):
    import pickle

    sklearn = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(0)
    x, y = rng.random((50, 2)), np.r_[np.zeros(25), np.ones(25)]
    source = tmp_path / "old"
    (source / "cv_models").mkdir(parents=True)
    fit = sklearn.LogisticRegression().fit(
        pd.DataFrame(x, columns=["numTSSEnhGene", "ABC.Score"]), y
    )
    for path in (source / "model.pkl", source / "cv_models" / "model_test_chr1.pkl"):
        path.write_bytes(pickle.dumps(fit))
    (source / "score_threshold_0.177").touch()
    (source / "tpm_threshold_1").touch()
    pd.DataFrame(
        {
            "feature": ["numTSSEnhGene", "ABC.Score"], "input_col": ["numTSSEnhGene", "ABC.Score"],
            "second_input": [None, None], "aggregate_function": ["max", "sum"],
            "fill_value": [0, 0], "nice_name": ["a", "b"],
        }
    ).to_csv(source / "feature_table.tsv", sep="\t", index=False)  # fmt: skip
    pd.DataFrame({"quantile": [0.0, 1.0], "reference_score": [0.0, 1.0]}).to_csv(
        source / "qnorm_reference.tsv.gz", sep="\t", index=False
    )
    m = model.Model.load(legacy.convert_model(source, tmp_path / "new"))
    assert (m.score_threshold, m.tpm_threshold) == (0.177, 1.0)
    assert m.features == ["n_tss_between", "abc_score"]
    assert m.params == {"anchor": "far"}
    np.testing.assert_allclose(m.coef, fit.coef_[0])
    assert set(m.cv) == {"chr1"}
