import numpy as np
import pandas as pd
import pytest

from sce2g.abc import score
from tests.abc import legacy_reference as legacy


def pred_table(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "chr": "chr1",
            "start": rng.integers(0, 10_000, n) * 100,
            "end": 0,
            "name": [f"e{i}" for i in range(n)],
            "class": rng.choice(["promoter", "genic", "intergenic"], n),
            "TargetGene": rng.choice(["A", "B", "C"], n),
            "TargetGeneTSS": 0,
            "TargetGeneIsExpressed": True,
            "isSelfPromoter": rng.random(n) < 0.05,
            "activity": rng.gamma(1, 2, n),
            "contact": rng.random(n),
            "distance": rng.integers(0, 5_000_000, n),
        }
    ).assign(
        end=lambda d: d["start"] + 500,
        TargetGeneTSS=lambda d: d["TargetGene"].map({"A": 1, "B": 2, "C": 3}),
        TargetGeneEnsembl_ID=lambda d: "ENSG" + d["TargetGene"],
    )


def test_compute_matches_legacy():
    pred = pred_table()
    got = score.compute(pred, ["activity", "contact"], "ABC")
    want = legacy.compute_score(pred.copy(), [pred["activity"], pred["contact"]], "ABC")
    np.testing.assert_array_equal(got["ABC.Score"], want["ABC.Score"])
    np.testing.assert_array_equal(got["ABC.Score.Numerator"], want["ABC.Score.Numerator"])


def test_scores_sum_to_one_without_self_promoters():
    pred = pred_table().assign(isSelfPromoter=False)
    out = score.compute(pred, ["activity", "contact"])
    np.testing.assert_allclose(out.groupby("TargetGene")["ABC.Score"].sum(), 1)


def test_filter_keeps_self_promoters_only():
    pred = score.compute(pred_table(), ["activity", "contact"])
    kept = score.filter_predictions(pred, 0.01)
    assert (kept["ABC.Score"] > 0.01).all()
    assert ((kept["class"] != "promoter") | kept["isSelfPromoter"]).all()
    none = score.filter_predictions(pred, 0.01, include_self_promoter=False)
    assert (none["class"] != "promoter").all()


def test_gene_stats_counts_all_pairs():
    pred = score.compute(pred_table(), ["activity", "contact"])
    stats = score.gene_stats(pred, 0.02).set_index("TargetGene")
    assert stats["nEnhancersConsidered"].to_dict() == pred.groupby("TargetGene").size().to_dict()
    distal = pred[(pred["class"] != "promoter") & (pred["ABC.Score"] > 0.02)]
    assert (
        stats["nDistalEnhancersPredicted"].to_dict()
        == distal.groupby("TargetGene").size().reindex(stats.index, fill_value=0).to_dict()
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
        == f"{pred['TargetGene'].iloc[0]}|chr1:{pred['start'].iloc[0]}-{pred['end'].iloc[0]}"
    )


def test_compute_leaves_input_unchanged():
    pred = score.compute(pred_table(), ["activity", "contact"])
    before = pred.copy()
    score.compute(pred, ["activity", "contact"], adjust_self_promoters=True)
    pd.testing.assert_frame_equal(pred, before)


def test_genes_are_grouped_by_ensembl_id():
    pred = pred_table()
    pred["TargetGene"] = "same name"
    out = score.compute(pred, ["activity", "contact"], adjust_self_promoters=False)
    totals = out.groupby("TargetGeneEnsembl_ID")["ABC.Score"].sum()
    np.testing.assert_allclose(totals, 1)
