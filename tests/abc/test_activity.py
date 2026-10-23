import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from abcmodel import activity, reference, signal
from tests import legacy_reference as legacy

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


def test_normalize_matches_legacy():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "DHS.RPM": rng.gamma(1, 5, 500),
            "H3K27ac.RPM": rng.gamma(1, 5, 500),
            "class": rng.choice(["promoter", "genic", "intergenic"], 500),
        }
    )
    ref = pd.read_csv(reference.load().qnorm, sep="\t")
    got = activity.normalize(df, ref)
    want = legacy.run_qnorm(df.copy(), ref.copy())
    for col in want.columns:
        np.testing.assert_array_equal(got[col].to_numpy(), want[col].to_numpy(), err_msg=col)


def test_quantify_formulas():
    regions = pd.DataFrame({"chr": ["chr1"] * 3, "start": [0, 100, 300], "end": [100, 300, 400]})
    src = reads(["chr1"] * 4, [10, 50, 150, 350], [20, 60, 160, 360], total=1e6)
    out = activity.quantify(regions, {"DHS": [src]})
    assert out["DHS.f.bam.readCount"].tolist() == [2, 1, 1]
    np.testing.assert_allclose(out["DHS.RPM"], [2, 1, 1])
    np.testing.assert_allclose(out["DHS.RPKM"], [20, 5, 10])
    np.testing.assert_allclose(out["DHS.RPKM.quantile"], [1, 1 / 3, 2 / 3])


def test_prepare_genes_tss_and_checks(hg38_sizes):
    genes = pd.DataFrame(
        {
            "chr": ["chr1", "chr1", "chrUn", "chr1"],
            "start": [100, 500, 5, 100],
            "end": [200, 900, 50, 200],
            "name": ["A", "B", "C", "A"],
            "score": 0,
            "strand": ["+", "-", "+", "+"],
            "Ensembl_ID": ["ENSG1", "ENSG2", "ENSG3", "ENSG1"],
            "gene_type": "protein_coding",
        }
    )
    out = activity.prepare_genes(genes, hg38_sizes)
    assert out["name"].tolist() == ["A", "B"]
    assert out["tss"].tolist() == [100, 900]
    genes.loc[3, "start"] = 101
    with pytest.raises(ValueError, match="not unique"):
        activity.prepare_genes(genes, hg38_sizes)


def test_tss_windows_are_clipped():
    genes = pd.DataFrame(
        {
            "chr": ["chr1", "chr1"],
            "tss": [100, 99_900],
            "name": ["A", "B"],
            "score": 0,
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
            "name": ["G2", "G1", "G3"],
            "symbol": ["G2", "G1", "G3"],
            "tss": [1000, 1000, 9000],
            "score": 0,
            "strand": ["+", "+", "-"],
        }
    )
    elements = pd.DataFrame(
        {"chr": ["chr1"] * 3, "start": [800, 2000, 20_000], "end": [1200, 2100, 20_500]}
    )
    out = activity.classify(elements, genes, SIZES)
    assert out["class"].tolist() == ["promoter", "genic", "intergenic"]
    assert out["promoterSymbol"].tolist() == ["G1,G2", "", ""]
    assert out["genicSymbol"].tolist() == ["G1,G2", "G1,G2", ""]
    assert out["name"].iloc[0] == "promoter|chr1:800-1200"


def test_activity_geometric_mean():
    df = pd.DataFrame(
        {
            "normalized_dhs": [4.0],
            "normalized_h3K27ac": [9.0],
            "DHS.RPM": [1.0],
            "H3K27ac.RPM": [4.0],
        }
    )
    out = activity.add_activity(df, "DHS")
    assert out["activity_base"].tolist() == [6.0]
    assert out["activity_base_no_qnorm"].tolist() == [2.0]


def test_expressed():
    genes = pd.DataFrame(
        {"Expression": [2.0, 0.5, np.nan, np.nan], "PromoterActivityQuantile": [0, 1, 0.5, 0.1]}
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
            "name": ["A", "A", "B"],
            "score": 0,
            "strand": "+",
            "Ensembl_ID": ["ENSG1.3", "ENSG2", "ENSG3"],
            "gene_type": "protein_coding",
        }
    )
    out = activity.prepare_genes(genes, hg38_sizes)
    assert out["Ensembl_ID"].tolist() == ["ENSG1", "ENSG2", "ENSG3"]
    table = pd.Series({"ENSG2.1": 5.0, "B": 7.0, "A": 1.0})
    assert activity._by_gene(out, table).tolist() == [1.0, 5.0, 7.0]
