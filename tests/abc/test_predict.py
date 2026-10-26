import numpy as np
import pandas as pd
import pytest

from sce2g.abc import predict


def _tables(chroms):
    rng = np.random.default_rng(0)
    enh = pd.DataFrame(
        {
            "chr": np.repeat(chroms, 30),
            "start": np.tile(np.arange(30) * 100_000, len(chroms)),
            "element_class": "intergenic",
            "element_activity": rng.random(30 * len(chroms)),
            "element_dhs_normalized": rng.random(30 * len(chroms)),
        }
    ).assign(end=lambda d: d["start"] + 500, element_id=lambda d: d["chr"] + d["start"].astype(str))
    genes = pd.DataFrame(
        {
            "chr": np.repeat(chroms, 5),
            "gene_name": [f"g{i}" for i in range(5 * len(chroms))],
            "gene_id": [f"ENSG{i}" for i in range(5 * len(chroms))],
            "gene_tss": np.tile(np.arange(5) * 600_000, len(chroms)),
            "gene_expression": np.nan,
            "promoter_activity_quantile": 0.5,
            "promoter_dhs_rpkm_quantile": 0.5,
        }
    )
    return enh, genes


def test_run_scores_each_chromosome_separately():
    enh, genes = _tables(["chr2", "chr1"])
    both = predict.run(enh, genes, accessibility="DHS", window=1_000_000)
    assert list(both["chr"].unique()) == ["chr1", "chr2"]
    for chrom, part in both.groupby("chr"):
        alone = predict.run(
            enh[enh["chr"] == chrom],
            genes[genes["chr"] == chrom],
            accessibility="DHS",
            window=1_000_000,
        )
        pd.testing.assert_frame_equal(part.reset_index(drop=True), alone)


def test_run_without_shared_chromosomes():
    enh, _ = _tables(["chr1"])
    _, genes = _tables(["chr2"])
    assert predict.run(enh, genes, accessibility="DHS").empty


class FakeHiC:
    resolution = 5000

    def contacts(self, chrom, bin1, bin2):
        contacts = np.where(bin1 == bin2, 1.0, 0.1 / (bin2 - bin1 + 1))
        return np.where(bin1 >= 100, 0.0, contacts)  # nothing near gene B


@pytest.mark.parametrize("rescale", [True, False])
def test_hic_contact_follows_legacy_formulas(rescale):
    from sce2g.abc import contact, score

    pred = pd.DataFrame(
        {
            "start": [10_000, 60_000, 999_800, 900_000],
            "gene_tss": [10_200, 10_200, 1_000_000, 1_000_000],
            "gene_id": ["A", "A", "B", "B"],
            "is_self_promoter": [True, False, True, False],
            "element_activity": [2.0, 1.0, 1.0, 3.0],
        }
    ).assign(end=lambda d: d["start"] + 500)
    pred["distance"] = (pred["start"] + 250 - pred["gene_tss"]).abs()
    gamma, scale, ref_gamma = 1.0, 5.0, 0.87
    groups = score.gene_groups(pred)
    out = predict._add_contact(
        pred.copy(), groups, {"chr1": slice(0, 4)}, FakeHiC(), gamma=gamma, scale=scale,
        gamma_reference=ref_gamma, scale_hic_using_powerlaw=rescale, pseudocount_distance=5000,
    )  # fmt: skip
    d = pred["distance"].to_numpy()
    powerlaw = contact.powerlaw(d, gamma, scale)
    hic = np.array([1.0, 0.1 / 11, *contact.powerlaw(d[2:], gamma, scale, min_distance=5000)])
    np.testing.assert_allclose(out["hic_contact"], hic)
    scaled = hic * contact.powerlaw(d, ref_gamma, contact.reference_scale(ref_gamma)) / powerlaw
    pseudocount = np.minimum(powerlaw, contact.powerlaw(5000, gamma, scale))
    np.testing.assert_allclose(out["contact"], (scaled if rescale else hic) + pseudocount)
    activity = pred["element_activity"].to_numpy()
    self_promoter = pred["is_self_promoter"].to_numpy()
    np.testing.assert_allclose(
        out["abc_score"], score.scores(activity * out["contact"].to_numpy(), groups, self_promoter)
    )
    np.testing.assert_allclose(
        out["powerlaw_abc_score"], score.scores(activity * powerlaw, groups, self_promoter)
    )
