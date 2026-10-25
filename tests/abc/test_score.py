import numpy as np
import pandas as pd
import pytest

from sce2g import legacy as names
from sce2g.abc import score
from tests.abc import legacy_reference as legacy


def pred_table(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "chr": "chr1",
            "start": rng.integers(0, 10_000, n) * 100,
            "end": 0,
            "element_id": [f"e{i}" for i in range(n)],
            "element_class": rng.choice(["promoter", "genic", "intergenic"], n),
            "gene_name": rng.choice(["A", "B", "C"], n),
            "gene_tss": 0,
            "gene_is_expressed": True,
            "is_self_promoter": rng.random(n) < 0.05,
            "activity": rng.gamma(1, 2, n),
            "contact": rng.random(n),
            "distance": rng.integers(0, 5_000_000, n),
        }
    ).assign(
        end=lambda d: d["start"] + 500,
        gene_tss=lambda d: d["gene_name"].map({"A": 1, "B": 2, "C": 3}),
        gene_id=lambda d: "ENSG" + d["gene_name"],
    )


def test_compute_matches_legacy():
    pred = pred_table()
    got = score.compute(pred, ["activity", "contact"])
    old = pred.rename(columns={v: k for k, v in names.PAIRS.items() if v})
    want = names.rename(legacy.compute_score(old, [pred["activity"], pred["contact"]], "ABC"))
    np.testing.assert_array_equal(got["abc_score"], want["abc_score"])
    np.testing.assert_array_equal(got["abc_numerator"], want["abc_numerator"])


def test_scores_sum_to_one_without_self_promoters():
    pred = pred_table().assign(is_self_promoter=False)
    out = score.compute(pred, ["activity", "contact"])
    np.testing.assert_allclose(out.groupby("gene_name")["abc_score"].sum(), 1)


def test_filter_keeps_self_promoters_only():
    pred = score.compute(pred_table(), ["activity", "contact"])
    kept = score.filter_predictions(pred, 0.01)
    assert (kept["abc_score"] > 0.01).all()
    assert ((kept["element_class"] != "promoter") | kept["is_self_promoter"]).all()
    none = score.filter_predictions(pred, 0.01, include_self_promoter=False)
    assert (none["element_class"] != "promoter").all()


def test_gene_stats_counts_all_pairs():
    pred = score.compute(pred_table(), ["activity", "contact"])
    stats = score.gene_stats(pred, 0.02).set_index("gene_name")
    assert stats["n_elements"].to_dict() == pred.groupby("gene_name").size().to_dict()
    distal = pred[(pred["element_class"] != "promoter") & (pred["abc_score"] > 0.02)]
    assert (
        stats["n_distal_links"].to_dict()
        == distal.groupby("gene_name").size().reindex(stats.index, fill_value=0).to_dict()
    )


@pytest.mark.parametrize(
    ("acc", "k27", "kind", "value"),
    [("DHS", True, "hic", 0.027), ("ATAC", False, "powerlaw", 0.013), ("DHS", True, "avg", 0.016)],
)
def test_default_thresholds(acc, k27, kind, value, ref):
    assert score.default_threshold(acc, k27, kind) == value


def test_unknown_threshold(ref):
    with pytest.raises(ValueError, match="no threshold"):
        score.default_threshold("DHS", True, "bedpe")


def test_variant_overlap_shrinks_elements():
    pred = score.compute(pred_table(), ["activity", "contact"])
    out = score.variant_overlap(pred, {"chr1": 10_000_000})
    assert ((out["end"] - out["start"]) == 200).all()
    assert (out["distance"] <= 2_000_000).all()


def test_bedpe_names():
    pred = score.compute(pred_table(5), ["activity", "contact"])
    bedpe = score.to_bedpe(pred)
    assert (
        bedpe["name"].iloc[0]
        == f"{pred['gene_name'].iloc[0]}|chr1:{pred['start'].iloc[0]}-{pred['end'].iloc[0]}"
    )


def test_compute_leaves_input_unchanged():
    pred = score.compute(pred_table(), ["activity", "contact"])
    before = pred.copy()
    score.compute(pred, ["activity", "contact"], adjust_self_promoters=True)
    pd.testing.assert_frame_equal(pred, before)


def test_genes_are_grouped_by_ensembl_id():
    pred = pred_table()
    pred["gene_name"] = "same name"
    out = score.compute(pred, ["activity", "contact"], adjust_self_promoters=False)
    totals = out.groupby("gene_id")["abc_score"].sum()
    np.testing.assert_allclose(totals, 1)
