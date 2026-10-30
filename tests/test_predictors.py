import numpy as np
import pandas as pd
import pytest

from sce2g import predictors
from sce2g.features import GENE


def toy_inputs():
    pairs = pd.DataFrame(
        {
            "chr": "chr1",
            "start": [100, 1000, 5000],
            "end": [600, 1500, 5500],
            "element_id": ["e1", "e2", "e3"],
            "gene_name": "G",
            GENE: "ENSG1",
            "gene_tss": 3000,
            "distance": [2650.0, 1750.0, 2250.0],
            "element_activity": [1.0, 2.0, 3.0],
            "contact": [1.0, 0.5, 1.0],
            "abc_score": [0.2, 0.2, 0.6],
            "promoter_atac_rpkm_quantile": 4.0,
        }
    )
    tss = pd.DataFrame({"chr": ["chr1", "chr1"], "start": [2750, 1200], "end": [3250, 1300]})
    classes = pd.DataFrame({GENE: ["ENSG1"], "gene_is_ubiquitous_uniform": [True]})
    return predictors.Inputs(
        pairs, elements=pairs[["chr", "start", "end", "element_id"]], tss=tss,
        chrom_sizes={"chr1": 100_000}, genes=classes,
    )  # fmt: skip


def toy_rna_inputs():
    inputs = toy_inputs()
    inputs.kendall = pd.DataFrame(
        {
            "chr": "chr1", "start": [150, 1100, 5100], "end": [250, 1200, 5200],
            "peak_id": ["p1", "p2", "p3"], "gene_name": "G", GENE: "ENSG1",
            "kendall": [0.1, 0.3, np.nan],
        }
    )  # fmt: skip
    inputs.genes = inputs.genes.assign(rna_mean_log_norm=0.5, rna_tpm=2.0, rna_pct_cells=0.1)
    return inputs


def write_genome(root, sequences):
    """A reference directory with ``sequences`` (name: str) as hg38/genome.fa and its index."""
    import pysam

    path = root / "hg38" / "genome.fa"
    path.parent.mkdir(parents=True)
    path.write_text("".join(f">{name}\n{seq}\n" for name, seq in sequences.items()))
    pysam.faidx(str(path))
    return root


@pytest.fixture
def toy_genome(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    chr1 = "".join(rng.choice(list("ACGT"), 10_000))
    monkeypatch.setenv("SCE2G_DATA", str(write_genome(tmp_path, {"chr1": chr1})))


@pytest.mark.parametrize("module", predictors.MODULES, ids=lambda m: m.__name__.split(".")[-1])
def test_predictor_contract(module, toy_genome):
    assert module.COLUMNS
    assert set(module.AGGREGATE) == set(module.COLUMNS)
    assert set(module.FILL) == set(module.COLUMNS)
    assert set(module.AGGREGATE.values()) <= {"max", "mean", "sum", "min"}
    assert isinstance(module.VERSION, int)
    assert set(module.NEEDS) <= {"pairs", "elements", "tss", "chrom_sizes", "genes", "kendall"}
    assert set(predictors.uses(module)) <= set(predictors.REGISTRY) - set(module.COLUMNS)
    out = module.compute(toy_inputs(), **module.PARAMS)
    assert len(out) == 3
    assert set(out.columns) <= set(module.COLUMNS)


def test_registry_columns_are_unique():
    columns = [c for m in predictors.MODULES for c in m.COLUMNS]
    assert len(columns) == len(set(columns))


def test_compute_selects_columns_and_params():
    inputs = toy_inputs()
    out = predictors.compute(
        inputs, ["n_tss_between", "abc_denominator", "gene_is_ubiquitous_uniform"]
    )
    assert list(out.columns) == ["n_tss_between", "abc_denominator", "gene_is_ubiquitous_uniform"]
    np.testing.assert_allclose(out["abc_denominator"], [5.0, 5.0, 5.0])  # sum of activity x contact
    mid = predictors.compute(inputs, ["n_tss_between"], {"anchor": "midpoint"})
    assert mid["n_tss_between"].tolist() == [2, 2, 1]
    assert out["n_tss_between"].tolist() == [2, 2, 1]


def test_defaults_include_used_predictors():
    assert predictors.defaults(["n_tss_between", "abc_score"]) == {"anchor": "far"}
    assert predictors.defaults(["abc_score"]) == {}


def test_unknown_column_is_explained():
    with pytest.raises(ValueError, match="no predictor computes"):
        predictors.compute(toy_inputs(), ["not_a_feature"])


def test_rna_predictors_without_rna_return_nothing():
    out = predictors.compute(toy_inputs(), ["kendall", "rna_tpm", "kendall_z_trans", "arc_z_trans"])
    assert list(out.columns) == []


def test_rna_metrics_come_from_the_genes_not_kendall():
    from sce2g import arc

    inputs = toy_rna_inputs()
    out = predictors.compute(inputs, ["kendall", "arc_e2g_score", "rna_tpm"])
    assert out["kendall"].tolist()[:2] == [0.1, 0.3]
    assert np.isnan(out["kendall"].iloc[2])
    want = arc.integrate(inputs.pairs["abc_score"].to_numpy(), out["kendall"].to_numpy())
    np.testing.assert_array_equal(out["arc_e2g_score"], want)
    assert out["rna_tpm"].tolist() == [2.0, 2.0, 2.0]
    alone = predictors.compute(inputs, ["arc_e2g_score"])
    np.testing.assert_array_equal(alone["arc_e2g_score"], want)
    inputs.kendall["kendall"] = np.nan
    assert predictors.compute(inputs, ["rna_tpm"])["rna_tpm"].tolist() == [2.0, 2.0, 2.0]


def test_kendall_z_per_null_and_arc_z():
    from sce2g import arc

    inputs = toy_rna_inputs()
    inputs.pairs["abc_score"] = [0.2, 0.4, 0.6]
    inputs.genes = inputs.genes.assign(kendall_null_mean_trans=0.1, kendall_null_sd_trans=0.05)
    out = predictors.compute(
        inputs, ["kendall_z_trans", "kendall_z_far_cis", "arc_z_trans", "arc_z_far_cis"]
    )
    assert list(out.columns) == ["kendall_z_trans", "arc_z_trans"]  # no far-cis statistics
    np.testing.assert_allclose(out["kendall_z_trans"].iloc[:2], [0.0, 4.0])
    assert np.isnan(out["kendall_z_trans"].iloc[2])  # no Kendall correlation
    want = arc.integrate(inputs.pairs["abc_score"].to_numpy(), out["kendall_z_trans"].to_numpy())
    np.testing.assert_array_equal(out["arc_z_trans"], want)
    assert out["arc_z_trans"].iloc[1] > 0.4  # raised by its z
    inputs.genes["kendall_null_sd_trans"] = 0.0
    assert predictors.compute(inputs, ["kendall_z_trans"])["kendall_z_trans"].isna().all()


def test_kendall_z_floors_the_null_sd_at_the_median():
    from sce2g import arc

    inputs = toy_rna_inputs()
    inputs.pairs[GENE] = inputs.kendall[GENE] = ["ENSG1", "ENSG2", "ENSG1"]
    inputs.kendall["kendall"] = [0.1, 0.3, 0.2]
    inputs.genes = pd.DataFrame(
        {
            GENE: ["ENSG1", "ENSG2", "ENSG3", "ENSG4"], "kendall_null_mean_trans": 0.1,
            "kendall_null_sd_trans": [0.05, 0.2, 0.1, np.nan],
        }
    )  # fmt: skip
    columns = ["kendall_z_trans", "arc_z_trans"]
    floored = predictors.compute(inputs, columns)
    raw = predictors.compute(inputs, columns, {"sd_floor": "none"})
    np.testing.assert_allclose(floored["kendall_z_trans"], [0.0, 1.0, 1.0])  # 0.05 raised to 0.1
    np.testing.assert_allclose(raw["kendall_z_trans"], [0.0, 1.0, 2.0])
    abc = inputs.pairs["abc_score"].to_numpy()
    for out in (floored, raw):
        want = arc.integrate(abc, out["kendall_z_trans"].to_numpy())
        np.testing.assert_array_equal(out["arc_z_trans"], want)
    assert not np.allclose(floored["arc_z_trans"], raw["arc_z_trans"])
    inputs.genes.loc[0, "kendall_null_sd_trans"] = 0.0  # without spread: the floor, or NaN
    z = predictors.compute(inputs, ["kendall_z_trans"])["kendall_z_trans"]
    np.testing.assert_allclose(z, [0.0, 1.0, 1.0])
    raw = predictors.compute(inputs, ["kendall_z_trans"], {"sd_floor": "none"})
    assert raw["kendall_z_trans"].isna().tolist() == [True, False, True]
    with pytest.raises(ValueError, match="sd_floor"):
        predictors.compute(inputs, ["kendall_z_trans"], {"sd_floor": "mean"})


def test_template_follows_the_contract():
    from sce2g.predictors import _template

    test_predictor_contract(_template, None)
    assert _template not in predictors.MODULES


CTCF_CONSENSUS = "TGGCCACCAGGGGGCGCTA"  # the most likely base at each MA0139.1 position


def test_ctcf_motif_best_scores_match_brute_force():
    from sce2g.predictors import ctcf_motif as cm

    rng = np.random.default_rng(1)
    codes = rng.integers(0, 5, 3000).astype(np.uint8)  # with N (4)
    starts = rng.integers(0, 2900, 50)
    ends = starts + rng.integers(1, 200, 50)
    pwm = cm.log_odds(cm.CTCF)
    rc = cm.reverse_complement(pwm)
    got = cm.best_scores(codes, starts, ends, pwm)
    for i, (start, end) in enumerate(zip(starts, ends, strict=True)):
        scores = [
            max(sum(m[k, codes[p + k]] for k in range(19)) for m in (pwm, rc))
            for p in range(start, min(end, len(codes)) - 18)
        ]
        best = max(scores, default=-np.inf)
        assert got[i] == pytest.approx(best) if np.isfinite(best) else np.isnan(got[i])


def test_ctcf_motif_finds_the_consensus_on_both_strands(tmp_path, monkeypatch):
    from sce2g.predictors import ctcf_motif as cm

    rc = CTCF_CONSENSUS[::-1].translate(str.maketrans("ACGT", "TGCA"))
    seq = "A" * 100 + CTCF_CONSENSUS + "A" * 100 + rc.lower() + "A" * 100 + "N" * 50 + "A" * 50
    monkeypatch.setenv("SCE2G_DATA", str(write_genome(tmp_path, {"chr1": seq})))
    elements = pd.DataFrame(
        {"chr": ["chr1", "chr1", "chr1", "chr1", "chr2"], "start": [90, 210, 330, 430, 0],
         "end": [130, 250, 345, 480, 100], "element_id": ["fwd", "rev", "short", "n", "chr2"]}
    )  # fmt: skip
    pairs = pd.DataFrame({"element_id": ["rev", "fwd", "n", "short", "chr2", "fwd"]})
    out = cm.compute(predictors.Inputs(pairs, elements=elements))["element_ctcf_motif_odds"]
    best = 2.0 ** cm.log_odds(cm.CTCF)[:, :4].max(axis=1).sum()
    np.testing.assert_allclose(out.iloc[[0, 1, 5]], best)  # the consensus on either strand
    assert out.iloc[2:5].isna().all()  # only N, shorter than the motif, chromosome not in FASTA


def test_ctcf_motif_needs_the_genome(tmp_path, monkeypatch):
    monkeypatch.setenv("SCE2G_DATA", str(tmp_path))
    with pytest.raises(FileNotFoundError, match=r"genome\.fa"):
        predictors.compute(toy_inputs(), ["element_ctcf_motif_odds"])
