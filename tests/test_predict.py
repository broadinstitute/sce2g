from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sce2g import predict, reference
from sce2g.features import GENE

MINI = Path(__file__).parent / "abc" / "data" / "mini"


@pytest.mark.parametrize(
    "classes",
    [
        pd.DataFrame({"gene_name": ["A"], "gene_is_ubiquitous_uniform": [True]}),
        pd.DataFrame({"gene_id": ["ENSG1", "ENSG1"], "gene_is_ubiquitous_uniform": [True, False]}),
    ],
)
def test_gene_classes_need_one_row_per_gene_id(classes):
    with pytest.raises(ValueError, match="one row per gene_id"):
        predict.cluster(
            "unused.tsv.gz",
            genes=pd.DataFrame(),
            tss=pd.DataFrame(),
            gene_classes=classes,
            chrom_sizes={"chr1": 1000},
        )


def test_split_summits_refuse_rank_qnorm():
    from sce2g import elements

    with pytest.raises(ValueError, match="split_summits needs"):
        elements.abc(None, name="c", genes=None, tss=None, chrom_sizes={}, split_summits=True)
    with pytest.raises(ValueError, match="split_summits needs"):  # before reading any file
        predict.cluster("missing.tsv.gz", models=["missing"], split_summits=True)


def test_cluster_abc_options(tmp_path):
    from sce2g.abc import _intervals, io
    from sce2g.store import Store

    sizes_file = reference.data_dir() / "hg38" / "chrom_sizes.tsv"
    if not sizes_file.exists():
        pytest.skip(f"reference file {sizes_file} not found")
    inputs = {
        "fragments": MINI / "inputs" / "fragments.tsv.gz",
        "models": ["scATAC_powerlaw_v3"],
        "peaks": io.read_narrowpeak(MINI / "legacy" / "mini_atac" / "macs2_peaks.narrowPeak.gz"),
        "genes": io.read_genes(MINI / "inputs" / "genes.bed"),
        "tss": io.read_bed(MINI / "inputs" / "tss.bed"),
        "chrom_sizes": io.read_chrom_sizes(sizes_file),
    }
    base = predict.cluster(**inputs)
    options = {
        "split_summits": True,
        "qnorm_method": "quantile",
        "accessibility_measure": "density",
    }
    split = predict.cluster(**inputs, store=tmp_path / "c", **options)
    pd.testing.assert_frame_equal(_intervals.merge(split.abc.regions), base.abc.regions)
    assert len(split.abc.regions) > len(base.abc.regions)
    elements = split.abc.enhancers
    assert elements["element_atac_reads"].sum() <= base.abc.enhancers["element_atac_reads"].sum()
    assert (elements["element_atac_density"] > 0).mean() > 0.9
    assert Store(tmp_path / "c").provenance["source"]["abc"] == options
    assert len(split.predictions["scATAC_powerlaw_v3"]) > len(
        base.predictions["scATAC_powerlaw_v3"]
    )


@pytest.mark.parametrize(
    ("options", "message"),
    [({"kendall_null": "cis"}, "kendall_null must be"), ({"specificity": True}, "needs a kendall")],
)
def test_kendall_null_options_are_checked(options, message):
    with pytest.raises(ValueError, match=message):
        predict.cluster(
            "unused.tsv.gz", genes=pd.DataFrame(), tss=pd.DataFrame(),
            gene_classes=pd.DataFrame({GENE: []}), chrom_sizes={"chr1": 1000}, **options,
        )  # fmt: skip


def toy_cluster(monkeypatch, features):
    """Arguments of ``predict.cluster`` for two chromosomes of 8 peaks and 2 genes, ABC mocked."""
    from sce2g import elements, model, rna

    rng = np.random.default_rng(0)
    chroms = np.array(["chr1", "chr2"], dtype=object)
    peaks = pd.DataFrame(
        {"chr": np.repeat(chroms, 8), "start": np.tile(np.arange(8) * 2_000_000 + 100_000, 2)}
    )
    peaks["end"] = peaks["start"] + 1000
    genes = pd.DataFrame(
        {"chr": np.repeat(chroms, 2), "start": [40_000, 14_000_000] * 2,
         "end": [60_000, 16_000_000] * 2, "gene_name": list("ABCD"),
         GENE: ["E1", "E2", "E3", "E4"], "gene_tss": [50_000, 15_000_000] * 2}
    )  # fmt: skip
    pred = peaks.merge(genes[["chr", "gene_name", GENE, "gene_tss"]], on="chr")
    pred = pred.assign(
        element_id=pred["chr"] + ":" + pred["start"].astype(str), element_class="intergenic",
        gene_is_expressed=True, abc_score=rng.random(len(pred)) + 0.01,
        distance=(pred["start"] + 500 - pred["gene_tss"]).abs(), is_self_promoter=False,
        is_self_genic=False,
    )  # fmt: skip
    abc = elements.ABC(peaks, peaks, pred[["chr", "start", "end", "element_id"]], genes, pred)
    monkeypatch.setattr(elements, "abc", lambda *args, **kwargs: abc)
    n_cells = 60
    cell, peak = np.nonzero(rng.random((n_cells, len(peaks))) < 0.4)
    barcodes = np.array([f"c{i}" for i in range(n_cells)], dtype=object)
    starts = peaks["start"].to_numpy()[peak] + 100
    fragments = elements.Fragments(
        "toy", (peaks["chr"].to_numpy()[peak] == "chr2").astype(np.int32), chroms, starts,
        starts + 50, cell.astype(np.int32), barcodes,
    )  # fmt: skip
    counts = rna.Counts(
        sp.csc_matrix(1.0 + rng.poisson(2.0, (4, n_cells))), np.array(list("ABCD"), dtype=object),
        barcodes, np.array(["E1", "E2", "E3", "E4"], dtype=object),
    )  # fmt: skip
    table = pd.DataFrame(
        {"feature": features, "input": features, "second_input": np.nan, "aggregate": "max",
         "fill": 0}
    )  # fmt: skip
    reference = pd.DataFrame({"quantile": [0.0, 1.0], "reference_score": [0.0, 1.0]})
    toy = model.Model("toy", table, np.full(len(features), 0.5), 0.0, 0.01, 0.5, 0.0, {}, reference)
    return {
        "fragments": fragments, "rna_counts": counts, "models": [toy], "genes": genes,
        "tss": genes[["chr", "start", "end"]], "gene_classes": genes[[GENE]],
        "chrom_sizes": {"chr1": 30_000_000, "chr2": 30_000_000},
    }  # fmt: skip


def test_cluster_without_kendall_null_adds_nothing(monkeypatch):
    result = predict.cluster(**toy_cluster(monkeypatch, ["kendall", "arc_e2g_score"]))
    assert not result.genes.columns.str.startswith("kendall_null").any()
    assert result.specificity is None
    assert np.isfinite(result.kendall["kendall"]).all()


def test_cluster_adds_the_kendall_background(monkeypatch, tmp_path):
    from sce2g import background

    nulls = partial(background.nulls, gene_tests=4, peak_tests=2, far=5_000_000)
    monkeypatch.setattr(background, "nulls", nulls)
    result = predict.cluster(
        **toy_cluster(monkeypatch, ["kendall_z_trans", "arc_z_far_cis"]),
        kendall_null="both", specificity=True, store=tmp_path,
    )  # fmt: skip
    stored = pd.read_parquet(tmp_path / "genes.parquet")
    for null in background.NULLS:
        for stat in ("mean", "sd", "rate", "cutoff"):
            assert np.isfinite(stored[f"kendall_null_{stat}_{null}"]).all()
            assert f"kendall_null_{stat}_{null}" in result.genes
    assert set(result.specificity) == {"distance", "peaks"}
    assert set(result.specificity["distance"]["null"]) == set(background.NULLS)
    scored = result.predictions["toy"]
    assert scored["kendall_z_trans"].std() > 0
    assert (scored["arc_z_far_cis"] > 0).all()


def test_kendall_null_without_kendall_correlations_is_ignored(monkeypatch):
    args = toy_cluster(monkeypatch, ["abc_score"])
    for rna_counts in (args.pop("rna_counts"), None):
        with pytest.warns(UserWarning, match="kendall_null is ignored"):
            result = predict.cluster(
                **args, rna_counts=rna_counts, kendall_null="both", specificity=True
            )
        assert result.specificity is None
        assert not result.genes.columns.str.startswith("kendall_null").any()
