import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy import stats

from sce2g import background, kendall, rna
from sce2g.features import GENE

OFFSETS = (5_000, 1_500_000, 3_000_000, 4_500_000)  # peaks downstream of each TSS; the first drives


def toy(seed=0, n_cells=300, broad=None):
    """Three chromosomes with 6 genes each, 4 cis peaks per gene; the nearest drives expression.

    Peak ``broad`` also drives the genes of chr2.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for chrom in ("chr1", "chr2", "chr3"):
        for g in range(6):
            tss = 1_000_000 + g * 5_000_000
            for offset in OFFSETS:
                rows.append((chrom, tss + offset, tss + offset + 500, f"{chrom}_{g}", tss))
    cis = pd.DataFrame(rows, columns=["chr", "start", "end", GENE, "gene_tss"])
    cis["peak_id"] = cis["chr"] + "-" + cis["start"].astype(str) + "-" + cis["end"].astype(str)
    genes = cis.drop_duplicates(GENE)[["chr", GENE, "gene_tss"]].reset_index(drop=True)
    access = (rng.random((len(cis), n_cells)) < 0.3).astype(float)
    expression = rng.poisson(1.0, (len(genes), n_cells)).astype(float)
    expression += 3 * access[:: len(OFFSETS)]
    if broad is not None:
        expression[(genes["chr"] == "chr2").to_numpy()] += 3 * access[broad]
    matrices = kendall.Matrices(
        sp.csc_matrix(np.log1p(expression).T), genes[GENE].to_numpy(object),
        sp.csc_matrix(access.T), cis["peak_id"].to_numpy(object),
    )  # fmt: skip
    cis["kendall"] = kendall.tau(
        matrices.expression, matrices.accessibility,
        np.repeat(np.arange(len(genes)), len(OFFSETS)), np.arange(len(cis)),
    )  # fmt: skip
    return cis, matrices, genes


def test_trans_draws_are_distinct_and_on_other_chromosomes():
    pool_chrom = np.repeat([0, 1, 2], [10, 25, 5])
    picks = background.draw_trans(np.random.default_rng(0), np.array([0, 1, 2, 0]), pool_chrom, 20)
    assert (picks[1] == -1).all()  # 15 items on other chromosomes
    for row, chrom in ((0, 0), (2, 2), (3, 0)):
        assert len(set(picks[row])) == 20
        assert (pool_chrom[picks[row]] != chrom).all()
    every = background.draw_trans(np.random.default_rng(0), np.array([2]), pool_chrom, 35)
    assert sorted(every[0]) == list(range(35))


def test_far_cis_draws_are_far_on_the_same_chromosome():
    pool_chrom = np.repeat([0, 1], 50)
    pool_pos = np.tile(np.arange(50) * 1e6, 2)
    chrom, pos = np.array([0, 1, 1, 2]), np.array([10e6, 25e6, 3e6, 5e6])
    rng = np.random.default_rng(0)
    picks = background.draw_far(rng, chrom, pos, pool_chrom, pool_pos, 2000, far=24_000_000)
    for row in range(len(chrom)):
        far = (pool_chrom == chrom[row]) & (np.abs(pool_pos - pos[row]) >= 24e6)
        assert set(picks[row]) == (set(np.flatnonzero(far)) if far.any() else {-1})
    assert 34 in picks[0]  # exactly 24 Mb away


def test_trans_null_of_every_other_peak_is_exact():
    cis, matrices, genes = toy()
    out, report = background.nulls(cis, matrices, genes, "trans", gene_tests=48)
    assert report is None
    values = {
        g: [stats.kendalltau(matrices.expression[:, i].toarray().ravel(),
                             matrices.accessibility[:, j].toarray().ravel())[0]
            for j in np.flatnonzero(cis["chr"].to_numpy() != genes["chr"][i])]
        for i, g in enumerate(genes[GENE])
    }  # fmt: skip
    cutoff = np.quantile(np.concatenate(list(values.values())), background.QUANTILE)
    out = out.set_index(GENE)
    for gene, k in values.items():
        np.testing.assert_allclose(out.loc[gene, "kendall_null_mean_trans"], np.mean(k))
        np.testing.assert_allclose(out.loc[gene, "kendall_null_sd_trans"], np.std(k, ddof=1))
        assert out.loc[gene, "kendall_null_rate_trans"] == np.mean(np.array(k) >= cutoff)
    np.testing.assert_allclose(out["kendall_null_cutoff_trans"], cutoff)


def test_trans_report_of_every_trans_pair_is_exact():
    cis, matrices, genes = toy(broad=1)
    out, report = background.nulls(
        cis, matrices, genes, "trans", specificity=True, gene_tests=48, peak_tests=12
    )
    gene, peak = np.divmod(np.arange(len(genes) * len(cis)), len(cis))
    tau = kendall.tau(matrices.expression, matrices.accessibility, gene, peak)
    tau = tau.reshape(len(genes), len(cis))
    trans = genes["chr"].to_numpy()[:, None] != cis["chr"].to_numpy()  # genes by peaks
    cutoff = np.quantile(tau[trans], background.QUANTILE)
    calls = trans & (tau >= cutoff)
    stored = out.set_index(GENE).loc[genes[GENE], "kendall_null_rate_trans"]
    np.testing.assert_allclose(stored, calls.sum(axis=1) / trans.sum(axis=1))
    peaks = report["peaks"].set_index("peak_id").loc[cis["peak_id"]]
    assert (peaks["n_tests"] == 12).all()
    n_called = calls.sum(axis=0)
    np.testing.assert_array_equal(peaks["n_called"], n_called)
    side = calls.sum() / trans.sum()
    p_value = [stats.binomtest(k, 12, side, alternative="greater").pvalue for k in n_called]
    np.testing.assert_allclose(peaks["p_value"], p_value)
    assert np.flatnonzero(peaks["is_broad"]).tolist() == [1]
    driver = np.tile(np.arange(len(OFFSETS)) == 0, len(genes))  # 0-10k from the TSS, others 1M-5M
    called = cis["kendall"].to_numpy() >= cutoff
    of_gene = pd.Index(genes[GENE]).get_indexer(cis[GENE])
    kept = {"all": np.full(len(cis), True), "without_broad": np.arange(len(cis)) != 1}
    distance = report["distance"].set_index(["peaks", "bin"])
    for name, keep in kept.items():
        rate = (calls & keep).sum(axis=1) / (trans & keep).sum(axis=1)
        for label, tests in (("0-10k", driver & keep), ("1M-5M", ~driver & keep)):
            row = distance.loc[(name, label)]
            assert row["n_tests"] == tests.sum()
            assert row["n_called"] == called[tests].sum()
            np.testing.assert_allclose(row["background_rate"], rate[of_gene[tests]].mean())
        assert distance.loc[name, "n_tests"].sum() == keep.sum()  # the other bins are empty


def test_report_without_background_tests_is_empty():
    cis, matrices, genes = toy()
    for tested in (cis.assign(kendall=np.nan), cis[cis["chr"] == "chr1"]):  # none; one chromosome
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out, report = background.nulls(tested, matrices, genes, "trans", specificity=True)
        assert {w.category for w in caught} <= {UserWarning}
        assert out.filter(like="kendall_null").isna().all().all()
        assert (report["distance"]["n_tests"] == 0).all()
        assert report["distance"]["background_rate"].isna().all()
        assert not report["peaks"]["is_broad"].any()


def test_planted_cis_links_are_above_background():
    cis, matrices, genes = toy()
    out, report = background.nulls(
        cis, matrices, genes, "both", specificity=True, gene_tests=20, peak_tests=10,
        far=5_000_000,
    )  # fmt: skip
    out = out.set_index(GENE).reindex(cis[GENE])
    driver = np.tile(np.arange(len(OFFSETS)) == 0, len(genes))
    for null in background.NULLS:
        z = (cis["kendall"].to_numpy() - out[f"kendall_null_mean_{null}"].to_numpy()) / out[
            f"kendall_null_sd_{null}"
        ].to_numpy()
        assert z[driver].min() > 5
        assert abs(z[~driver].mean()) < 1
        near = report["distance"].query("null == @null and peaks == 'all' and bin == '0-10k'")
        assert near["n_tests"].item() == len(genes)
        assert near["above_background"].item() > 0.9
        assert near["above_background_low"].item() > 0.5
    assert set(report["peaks"]["null"]) == set(background.NULLS)
    assert len(report["peaks"]) == 2 * len(cis)
    assert set(report["distance"]["peaks"]) == {"all", "without_broad"}


def test_genes_without_eligible_peaks_get_nan():
    cis, matrices, genes = toy()
    with pytest.warns(UserWarning, match="18 of 18 genes without enough eligible peaks"):
        out, _ = background.nulls(cis, matrices, genes, "far_cis", far=40_000_000)
    assert out.filter(like="kendall_null").isna().all().all()
    with pytest.warns(UserWarning, match="trans Kendall background"):
        out, _ = background.nulls(cis, matrices, genes, "trans", gene_tests=49)
    assert out["kendall_null_mean_trans"].isna().all()
    with pytest.warns(UserWarning, match="9 of 18 genes"):  # the middle genes of each chromosome
        out, _ = background.nulls(cis, matrices, genes, "far_cis", far=22_000_000)
    found = out.filter(like="kendall_null").notna()
    assert found.sum(axis=1).isin([0, 4]).all()
    assert found.all(axis=1).sum() == 9


def test_draws_are_reproducible():
    cis, matrices, genes = toy()
    first, _ = background.nulls(cis, matrices, genes, "both", gene_tests=10, far=5_000_000)
    again, _ = background.nulls(cis, matrices, genes, "both", gene_tests=10, far=5_000_000)
    pd.testing.assert_frame_equal(first, again)
    other, _ = background.nulls(cis, matrices, genes, "both", gene_tests=10, far=5_000_000, seed=1)
    assert not np.allclose(first["kendall_null_mean_trans"], other["kendall_null_mean_trans"])


def test_unknown_null_is_explained():
    cis, matrices, genes = toy()
    with pytest.raises(ValueError, match="unknown Kendall null 'cis'"):
        background.nulls(cis, matrices, genes, "cis")


def test_expression_tests_return_the_matrices_of_the_correlations():
    rng = np.random.default_rng(0)
    counts = rna.Counts(
        sp.csc_matrix(rng.poisson(2.0, (3, 40)).astype(float)), np.array(["A", "B", "C"]),
        np.array([f"c{i}" for i in range(40)]),
    )  # fmt: skip
    pairs = pd.DataFrame(
        {"chr": "chr1", "start": [0, 0, 100], "end": [50, 50, 150], "gene_name": ["A", "C", "B"],
         GENE: ["E1", "E3", "E2"], "peak_id": ["p1", "p1", "p2"]}
    )  # fmt: skip
    access = sp.csc_matrix((rng.random((2, 40)) < 0.5).astype(float))
    ids = np.array(["E1", None, "E3"], dtype=object)
    table, metrics = kendall.expression_pairs(pairs, counts, access, gene_ids=ids)
    same, same_metrics, matrices = kendall.expression_tests(pairs, counts, access, gene_ids=ids)
    pd.testing.assert_frame_equal(table, same)
    pd.testing.assert_frame_equal(metrics, same_metrics)
    assert table[GENE].tolist() == ["E1", "E3"]
    assert matrices.genes.tolist() == ["E1", "E3"]
    assert matrices.peaks.tolist() == ["p1", "p2"]
    assert matrices.expression.shape == (40, 2)
    assert matrices.accessibility.shape == (40, 2)
    tau = kendall.tau(
        matrices.expression, matrices.accessibility, np.array([0, 1]), np.array([0, 0])
    )
    np.testing.assert_array_equal(tau, table["kendall"])
