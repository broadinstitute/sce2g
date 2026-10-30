import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from sce2g import legacy as names
from sce2g.abc import activity, signal
from tests.abc import legacy_reference as legacy

SIZES = {"chr1": 100_000}


def reads(chroms, starts, ends, total=None):
    return signal.Reads.from_intervals(
        "f.bam",
        np.array(chroms, dtype=object),
        np.array(starts),
        np.array(ends),
        total or len(starts),
    )


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@settings(max_examples=100, deadline=None)
@given(
    st.lists(st.floats(0, 1000), min_size=2, max_size=20, unique=True),
    st.lists(st.floats(-500, 1500), min_size=1, max_size=20),
)
def test_interp_matches_legacy_scipy(x, xnew):
    x = np.array(x)
    y = np.random.default_rng(len(x)).random(len(x))
    xnew = np.array(xnew)
    f = legacy.interp1d(x, y, kind="linear", fill_value="extrapolate")
    np.testing.assert_array_equal(activity._interp_extrapolate(x, y, xnew), f(xnew))


def test_normalize_matches_legacy(ref):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "DHS.RPM": rng.gamma(1, 5, 500),
            "H3K27ac.RPM": rng.gamma(1, 5, 500),
            "class": rng.choice(["promoter", "genic", "intergenic"], 500),
        }
    )
    table = pd.read_csv(ref.qnorm, sep="\t")
    old_table = table.rename(columns={v: k for k, v in names.TABLES["qnorm"].items()})
    got = activity.normalize(names.rename(df, "elements"), table)
    want = names.rename(legacy.run_qnorm(df.copy(), old_table), "elements")
    for col in want.columns:
        np.testing.assert_array_equal(got[col].to_numpy(), want[col].to_numpy(), err_msg=col)


def test_normalize_gives_zero_without_reads(ref):
    df = pd.DataFrame(
        {"element_dhs_rpm": [0.0, 0.0, 3.0, 5.0], "element_class": ["promoter", "genic"] * 2}
    )
    out = activity.normalize(df, pd.read_csv(ref.qnorm, sep="\t"))
    assert out["element_dhs_normalized"].tolist()[:2] == [0.0, 0.0]
    assert (out["element_dhs_normalized"].iloc[2:] > 0).all()


def test_normalize_by_quantile():
    reference = pd.DataFrame(
        {
            "element_class": ["promoter", "promoter", "nonpromoter", "nonpromoter"],
            "quantile": [0.5, 1.0, 0.5, 1.0],
            "dhs_rpm": [1.0, 9.0, 10.0, 20.0],
        }
    )
    df = pd.DataFrame(
        {
            "element_dhs_rpm": [0.0, 3.0, 1.0, 2.0, 1.0, 2.0, 3.0, 4.0],
            "element_class": ["genic"] * 2 + ["intergenic"] * 2 + ["promoter"] * 4,
        }
    )
    out = activity.normalize(df, reference, method="quantile")
    # quantiles 1/4 (no reads), 1, 1/2, 3/4; promoters 1/4 (clipped at 0), 1/2, 3/4, 1
    assert out["element_dhs_normalized"].tolist() == [0.0, 20.0, 10.0, 15.0, 0.0, 1.0, 5.0, 9.0]
    with pytest.raises(ValueError, match="'quantile' column"):
        activity.normalize(df, reference.drop(columns="quantile"), method="quantile")
    with pytest.raises(ValueError, match="qnorm method"):
        activity.normalize(df, reference, method="median")


def test_quantile_method_keeps_activity_of_large_element_sets(ref):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"element_atac_rpm": rng.gamma(1, 5, 200_000) + 0.01})
    df["element_class"] = "intergenic"
    table = pd.read_csv(ref.qnorm, sep="\t")
    rank = activity.normalize(df, table)["element_atac_normalized"]
    quantile = activity.normalize(df, table, method="quantile")["element_atac_normalized"]
    assert (rank == 0).sum() > 40_000  # ranks beyond the reference's clip to 0
    assert (quantile > 0).all()


def test_normalize_density_is_zero_without_reads():
    df = pd.DataFrame(
        {
            "element_atac_rpm": [0.0, 1.0, 2.0, 3.0],
            "element_atac_density": [5.0, 4.0, 3.0, 0.5],
            "element_class": "genic",
        }
    )
    out = activity.normalize(df, None, accessibility_measure="density")
    assert out["element_atac_normalized"].tolist() == [0.0, 4.0, 3.0, 0.5]
    reference = pd.DataFrame(
        {
            "element_class": "nonpromoter",
            "quantile": [0.5, 1.0],
            "rank": [2, 0],
            "dhs_rpm": [10.0, 20.0],
        }
    )
    # by density: quantiles 1, 3/4, 1/2, 1/4, i.e. reference ranks 0, 1, 2, 3
    for method in ("rank", "quantile"):
        out = activity.normalize(df, reference, method=method, accessibility_measure="density")
        assert out["element_atac_normalized"].tolist() == [0.0, 15.0, 10.0, 5.0], method
    with pytest.raises(ValueError, match="accessibility_measure"):
        activity.normalize(df, None, accessibility_measure="cuts")


def test_enhancers_with_midpoints_and_density():
    frags = signal.Fragments(
        "f", np.zeros(3, dtype=np.int32), np.array(["chr1"], dtype=object),
        np.array([20, 90, 150], dtype=np.int32), np.array([40, 130, 170], dtype=np.int32),
    )  # fmt: skip
    source = signal._source("f", frags, "fragment", midpoints=True)
    pieces = pd.DataFrame({"chr": "chr1", "start": [0, 100], "end": [100, 200]})
    genes = activity.prepare_genes(
        pd.DataFrame(
            {"chr": ["chr1"], "start": [50_000], "end": [60_000], "gene_name": ["A"],
             "gene_id": ["E1"], "strand": ["+"]}
        ),
        SIZES,
    )  # fmt: skip
    signals = {"ATAC": [source]}
    out = activity.enhancers(
        pieces, signals, genes, SIZES, accessibility="ATAC", midpoints=True,
        accessibility_measure="density", fragments=frags,
    )  # fmt: skip
    assert out["element_atac_reads"].tolist() == [1, 2]  # [90, 130) counts in its midpoint's piece
    np.testing.assert_array_equal(out["element_atac_density"], signal.density(frags, pieces))
    np.testing.assert_array_equal(out["element_atac_normalized"], out["element_atac_density"])
    overlap = activity.enhancers(pieces, signals, genes, SIZES, accessibility="ATAC")
    assert overlap["element_atac_reads"].tolist() == [2, 2]
    assert "element_atac_density" not in overlap
    with pytest.raises(ValueError, match="needs the fragments"):
        activity.enhancers(
            pieces, signals, genes, SIZES, accessibility="ATAC", accessibility_measure="density"
        )


def test_quantiles_are_zero_without_reads():
    regions = pd.DataFrame(
        {"chr": ["chr1"] * 4, "start": [0, 100, 200, 300], "end": [100, 200, 300, 400]}
    )
    src = reads(["chr1"] * 2, [10, 210], [20, 220], total=1e6)
    out = activity.quantify(regions, {"DHS": [src]}, "element")
    assert out["element_dhs_rpm_quantile"].tolist() == [0.875, 0.0, 0.875, 0.0]
    assert out["element_dhs_rpkm_quantile"].tolist() == [0.875, 0.0, 0.875, 0.0]


def test_promoter_activity_quantile_is_zero_without_reads():
    genes = activity.prepare_genes(
        pd.DataFrame(
            {"chr": "chr1", "start": [1000, 5000, 9000], "end": [2000, 6000, 10000],
             "gene_name": ["A", "B", "C"], "gene_id": ["E1", "E2", "E3"], "strand": "+"}
        ),
        SIZES,
    )  # fmt: skip
    src = reads(["chr1"] * 2, [1000, 9000], [1010, 9010])
    out = activity.genes(genes, {"DHS": [src]}, SIZES, accessibility="DHS")
    assert out["promoter_activity_quantile"].tolist()[1] == 0.0
    assert (out["promoter_activity_quantile"].iloc[[0, 2]] > 0).all()


def test_quantify_formulas():
    regions = pd.DataFrame({"chr": ["chr1"] * 3, "start": [0, 100, 300], "end": [100, 300, 400]})
    src = reads(["chr1"] * 4, [10, 50, 150, 350], [20, 60, 160, 360], total=1e6)
    out = activity.quantify(regions, {"DHS": [src, src]}, "element")
    assert out["element_dhs_reads"].tolist() == [4, 2, 2]
    np.testing.assert_allclose(out["element_dhs_rpm"], [2, 1, 1])
    np.testing.assert_allclose(out["element_dhs_rpkm"], [20, 5, 10])
    np.testing.assert_allclose(out["element_dhs_rpkm_quantile"], [1, 1 / 3, 2 / 3])


def test_prepare_genes_tss_and_checks(hg38_sizes):
    genes = pd.DataFrame(
        {
            "chr": ["chr1", "chr1", "chrUn", "chr1"],
            "start": [100, 500, 5, 100],
            "end": [200, 900, 50, 200],
            "gene_name": ["A", "B", "C", "A"],
            "score": 0,
            "strand": ["+", "-", "+", "+"],
            "gene_id": ["ENSG1", "ENSG2", "ENSG3", "ENSG1"],
            "gene_type": "protein_coding",
        }
    )
    out = activity.prepare_genes(genes, hg38_sizes)
    assert out["gene_name"].tolist() == ["A", "B"]
    assert out["gene_tss"].tolist() == [100, 900]
    genes.loc[3, "start"] = 101
    with pytest.raises(ValueError, match="not unique"):
        activity.prepare_genes(genes, hg38_sizes)


def test_tss_windows_are_clipped():
    genes = pd.DataFrame(
        {
            "chr": ["chr1", "chr1"],
            "gene_tss": [100, 99_900],
            "gene_name": ["A", "B"],
            "strand": "+",
        }
    )
    out = activity.tss_windows(genes, 500, SIZES)
    assert out[["start", "end"]].values.tolist() == [[0, 600], [99_400, 100_000]]


def test_classify_priority_and_symbols():
    genes = pd.DataFrame(
        {
            "chr": ["chr1"] * 3,
            "start": [1000, 1000, 5000],
            "end": [3000, 2500, 9000],
            "gene_name": ["G2", "G1", "G3"],
            "gene_id": ["E2", "E1", "E3"],
            "gene_tss": [1000, 1000, 9000],
            "strand": ["+", "+", "-"],
        }
    )
    elements = pd.DataFrame(
        {"chr": ["chr1"] * 3, "start": [800, 2000, 20_000], "end": [1200, 2100, 20_500]}
    )
    out = activity.classify(elements, genes, SIZES)
    assert out["element_class"].tolist() == ["promoter", "genic", "intergenic"]
    assert out["overlapping_promoters"].tolist() == ["E1,E2", "", ""]
    assert out["overlapping_genes"].tolist() == ["E1,E2", "E1,E2", ""]
    assert out["element_id"].iloc[0] == "promoter|chr1:800-1200"


def test_activity_geometric_mean():
    df = pd.DataFrame(
        {
            "element_dhs_normalized": [4.0],
            "element_h3k27ac_normalized": [9.0],
            "element_dhs_rpm": [1.0],
            "element_h3k27ac_rpm": [4.0],
        }
    )
    out = activity.add_activity(df, "DHS")
    assert out["element_activity"].tolist() == [6.0]


def test_expressed():
    genes = pd.DataFrame(
        {
            "gene_expression": [2.0, 0.5, np.nan, np.nan],
            "promoter_activity_quantile": [0, 1, 0.5, 0.1],
        }
    )
    assert activity.expressed(genes).tolist() == [True, False, True, False]


def test_accessibility_must_be_given():
    with pytest.raises(ValueError, match="no DHS signal"):
        activity._check_accessibility("DHS", {"ATAC": []})


def test_genes_are_identified_by_ensembl_id(hg38_sizes):
    genes = pd.DataFrame(
        {
            "chr": "chr1",
            "start": [100, 500, 900],
            "end": [200, 600, 1000],
            "gene_name": ["A", "A", "B"],
            "score": 0,
            "strand": "+",
            "gene_id": ["ENSG1.3", "ENSG2", "ENSG3"],
            "gene_type": "protein_coding",
        }
    )
    out = activity.prepare_genes(genes, hg38_sizes)
    assert out["gene_id"].tolist() == ["ENSG1", "ENSG2", "ENSG3"]
    table = pd.Series({"ENSG2.1": 5.0, "B": 7.0, "A": 1.0})
    assert activity._by_gene(out, table).tolist() == [1.0, 5.0, 7.0]
