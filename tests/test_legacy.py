from pathlib import Path

import pandas as pd

from sce2g import legacy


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


def test_every_legacy_column_is_documented():
    page = (Path(__file__).parents[1] / "docs" / "from-legacy.md").read_text()
    for table in legacy.TABLES.values():
        for name in table:
            assert f"`{name}`" in page, name
