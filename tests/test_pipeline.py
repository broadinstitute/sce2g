import numpy as np
import pandas as pd
import pytest

from sce2g import io, qc


def test_read_samples_resolves_paths_and_models(tmp_path):
    (tmp_path / "my_model").mkdir()
    table = tmp_path / "samples.tsv"
    table.write_text(
        "sample\trna\tfragments\thic\tmodels\n"
        "a\trna.h5ad\tfrags.tsv.gz\t\tmultiome_powerlaw_v3,my_model\n"
        "b\t\tfrags_b.tsv.gz\thttps://example.org/b.hic\tscATAC_powerlaw_v3\n"
    )
    a, b = io.read_samples(table)
    assert a.rna == tmp_path / "rna.h5ad"
    assert a.hic is None
    assert a.models == ["multiome_powerlaw_v3", str(tmp_path / "my_model")]
    assert b.rna is None
    assert b.hic == "https://example.org/b.hic"
    assert b.models == ["scATAC_powerlaw_v3"]
    table.write_text("sample\tatac_frag_file\na\tf.tsv.gz\n")
    with pytest.raises(ValueError, match="unknown columns"):
        io.read_samples(table)


def test_convert_legacy_config(tmp_path, monkeypatch):
    from sce2g import legacy, model, pipeline

    monkeypatch.setattr(model, "available", lambda: ["multiome_powerlaw_v3", "scATAC_powerlaw_v3"])
    old = tmp_path / "legacy"
    old.mkdir()
    (old / "clusters.tsv").write_text(
        "cluster\trna_matrix_file\tatac_frag_file\tHiC_file\tHiC_type\tmodel_dir\n"
        "a\trna.h5ad\tfrags.tsv.gz\t\t\tmodels/multiome_powerlaw_v3\n"
    )
    (old / "config.yaml").write_text(
        "cell_clusters: clusters.tsv\nresults_dir: out\nmax_cell_count: 100\n"
        "final_score_col: E2G.Score.qnorm\ngenes: missing.bed\nIGV_dir: igv\n"
    )
    config = pipeline.load_config(
        legacy.convert_config(old / "config.yaml", tmp_path / "new" / "config.yaml")
    )
    assert config.results_dir == old / "out"
    assert (config.max_cells, config.score_column, config.genes) == (100, "e2g_score_qnorm", None)
    (spec,) = config.clusters
    assert (spec.fragments, spec.rna) == (old / "frags.tsv.gz", old / "rna.h5ad")
    assert spec.models == ["multiome_powerlaw_v3"]
    (old / "clusters.tsv").write_text(
        "cluster\tatac_frag_file\tHiC_file\tHiC_type\na\tf.tsv.gz\tc.bedpe\tbedpe\n"
    )
    with pytest.raises(ValueError, match="HiC_type 'bedpe'"):
        legacy.convert_config(old / "config.yaml", tmp_path / "new" / "config.yaml")


def test_write_table_chunks_round_trip(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "x": rng.random(1001),
            "name": [f"g{i}" for i in range(1001)],
            "flag": rng.random(1001) > 0.5,
        }
    )
    df.loc[3, "x"] = np.nan
    path = tmp_path / "t.tsv.gz"
    chunks = io._csv_chunks
    monkeypatch.setattr(io, "_csv_chunks", lambda table, threads: chunks(table, threads, rows=100))
    io.write_table(df, path, threads=3)
    back = pd.read_csv(path, sep="\t", float_precision="round_trip")
    pd.testing.assert_frame_equal(back, df)


def test_stats_leave_out_promoters():
    pred = pd.DataFrame({"gene_id": ["A", "A", "B", "C"], "e2g_score_qnorm": [0.5, 0.2, 0, 0.9]})
    hits = pd.DataFrame(
        {
            "chr": "chr1",
            "start": [0, 0, 100],
            "end": [50, 50, 300],
            "gene_id": ["A", "C", "C"],
            "element_class": ["genic", "genic", "promoter"],
            "distance": [10.0, 30.0, 5.0],
        }
    )
    row = qc.stats(pred, hits).iloc[0]
    assert row["n_distal_elements"] == 1
    assert row["n_distal_links"] == 2
    assert row["mean_genes_per_distal_element"] == 2
    assert row["mean_distal_distance"] == 20
    assert row["n_genes_active_promoter"] == 3
    assert row["n_genes_not_expressed"] == 1


def test_round_significant():
    values = np.array([0.0, 1.23456e-7, -98765.4, 0.0012345, np.nan, np.inf])
    out = io.round_significant(values, 3)
    np.testing.assert_array_equal(out[[0, 4, 5]], values[[0, 4, 5]])
    np.testing.assert_allclose(out[[1, 2, 3]], [1.23e-7, -98800.0, 0.00123], rtol=1e-12)


def test_parquet_rounds_floats(tmp_path):
    df = pd.DataFrame({"x": [1.23456, 2e-9], "name": ["a", "b"]})
    io.write_table(df, tmp_path / "t.parquet", significant=3)
    back = pd.read_parquet(tmp_path / "t.parquet")
    np.testing.assert_allclose(back["x"], [1.23, 2e-9])
    assert back["name"].tolist() == ["a", "b"]


def test_groups_use_all_fragments_for_abc_and_rna_cells_for_kendall(monkeypatch):
    import anndata as ad
    import scipy.sparse as sp

    from sce2g import elements, predict, rna

    frags = elements.Fragments(
        "f", np.zeros(5, np.int32), np.array(["chr1"], dtype=object), np.arange(0, 50, 10),
        np.arange(5, 55, 10), np.array([0, 1, 2, 3, 0], np.int32),
        np.array(["a", "b", "c", "d"], dtype=object),
    )  # fmt: skip
    adata = ad.AnnData(
        sp.csr_matrix(np.ones((2, 3))), obs=pd.DataFrame({"g": ["T", "T"]}, index=["a", "b"])
    )
    seen = {}

    def fake_cluster(fragments, *, rna_counts=None, name, **kwargs):
        cells = [] if rna_counts is None else sorted(rna_counts.cells)
        seen[name] = (fragments.barcodes[fragments.barcode_codes].tolist(), cells)
        return name

    monkeypatch.setattr(predict, "cluster", fake_cluster)
    atac = pd.Series({"a": "T", "b": "T", "c": "T", "d": "B"})
    out = dict(
        predict.groups(frags, "g", rna=adata, fragment_groups=atac, chrom_sizes={"chr1": 100})
    )
    assert set(out) == {"T", "B"}
    assert seen["T"] == (["a", "b", "c", "a"], ["a", "b"])
    assert seen["B"] == (["d"], [])
    counts = rna.Counts(
        sp.csc_matrix(np.ones((2, 3))), np.array(["g1", "g2"]), np.array(["a", "b", "d"])
    )
    groups = pd.Series({"a": "T", "b": "T", "c": "T", "d": "B"})
    dict(predict.groups(frags, groups, rna=counts, chrom_sizes={"chr1": 100}))
    assert seen["T"] == (["a", "b", "c", "a"], ["a", "b"])
    assert seen["B"] == (["d"], ["d"])
    with pytest.warns(UserWarning, match="2 barcodes"):
        list(predict.groups(frags, "g", rna=adata, chrom_sizes={"chr1": 100}))


def test_models_must_share_predictor_params():
    from dataclasses import replace

    from sce2g import model, predict

    toy = model.Model("a", pd.DataFrame(), np.zeros(0), 0.0, 0.01, 0.5, 0.0, {}, pd.DataFrame())
    far = replace(toy, params={"anchor": "far"})
    mid = replace(toy, name="b", params={"anchor": "midpoint"})
    assert predict.model_params([far, toy]) == {"anchor": "far"}
    with pytest.raises(ValueError, match="different predictor parameters"):
        predict.model_params([far, mid])


def test_read_table_columns(tmp_path):
    df = pd.DataFrame({"a": [1, 2], "b": [0.5, 1.5], "c": ["x", "y"]})
    for name in ("t.parquet", "t.tsv.gz"):
        io.write_table(df, tmp_path / name)
        pd.testing.assert_frame_equal(io.read_table(tmp_path / name, ["a", "b"]), df[["a", "b"]])


def test_run_cluster_thresholds_on_score_column(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from sce2g import model, pipeline, predict

    seen = {}
    monkeypatch.setattr(model.Model, "load", lambda m: SimpleNamespace(name=m))
    monkeypatch.setattr(predict, "cluster", lambda *a, **kw: seen.update(kw))
    monkeypatch.setattr(pipeline, "write", lambda *a: None)
    spec = io.ClusterSpec("a", tmp_path / "f.tsv.gz", rna=tmp_path / "rna.h5ad")
    config = pipeline.Config([spec], results_dir=tmp_path, score_column="e2g_score_cv_qnorm")
    pipeline.run_cluster(config, spec)
    assert seen["score_column"] == "e2g_score_cv_qnorm"


def test_config_models_and_score_column(tmp_path):
    from sce2g import pipeline

    (tmp_path / "models" / "mine").mkdir(parents=True)
    (tmp_path / "samples.tsv").write_text("sample\tfragments\na\tf.tsv.gz\n")
    config = tmp_path / "config.yaml"
    config.write_text("samples: samples.tsv\nmodels: scATAC_powerlaw_v3,models/mine\n")
    assert pipeline.load_config(config).models == [
        "scATAC_powerlaw_v3", str(tmp_path / "models" / "mine")
    ]  # fmt: skip
    config.write_text("samples: samples.tsv\nscore_column: E2G.Score.qnorm\n")
    with pytest.raises(ValueError, match="score_column must be one of"):
        pipeline.load_config(config)


def test_samples_without_rna_skip_rna_models(tmp_path, monkeypatch):
    from sce2g import pipeline, predict

    calls = []
    monkeypatch.setattr(predict, "cluster", lambda *a, **kw: calls.append(kw["models"]))
    monkeypatch.setattr(pipeline, "write", lambda *a: None)
    spec = io.ClusterSpec("a", tmp_path / "f.tsv.gz")
    config = pipeline.Config([spec], results_dir=tmp_path)
    pipeline.run_cluster(config, spec)
    assert [m.name for m in calls[0]] == ["scATAC_powerlaw_v3"]
    (tmp_path / "a" / "scores").mkdir(parents=True)
    (tmp_path / "a" / "scores" / "scATAC_powerlaw_v3.parquet").touch()
    pipeline.run_cluster(config, spec)
    assert len(calls) == 1


def test_config_abc_options_reach_cluster(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from sce2g import model, pipeline, predict

    (tmp_path / "samples.tsv").write_text("sample\tfragments\trna\na\tf.tsv.gz\trna.h5ad\n")
    config = tmp_path / "config.yaml"
    config.write_text(
        "samples: samples.tsv\n"
        "abc:\n  split_summits: true\n  qnorm_method: quantile\n  accessibility_measure: density\n"
    )
    loaded = pipeline.load_config(config)
    seen = {}
    monkeypatch.setattr(model.Model, "load", lambda m: SimpleNamespace(name=m))
    monkeypatch.setattr(predict, "cluster", lambda *a, **kw: seen.update(kw))
    monkeypatch.setattr(pipeline, "write", lambda *a: None)
    pipeline.run_cluster(loaded, loaded.clusters[0])
    assert seen["split_summits"] is True
    assert (seen["qnorm_method"], seen["accessibility_measure"]) == ("quantile", "density")
    defaults = pipeline.Config([])
    assert (defaults.split_summits, defaults.qnorm_method) == (False, "rank")
    for text, message in (
        ("abc:\n  split: true\n", "unknown keys"),
        ("abc:\n  split_summits: true\n", "split_summits needs"),
        ("abc:\n  qnorm_method: none\n", "qnorm_method must be one of"),
    ):
        config.write_text("samples: samples.tsv\n" + text)
        with pytest.raises(ValueError, match=message):
            pipeline.load_config(config)
    config.write_text("samples: samples.tsv\nabc:\n  split_summits: true\n  qnorm_method: null\n")
    assert pipeline.load_config(config).qnorm_method is None


def test_config_kendall_null_and_specificity(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from sce2g import model, pipeline, predict

    (tmp_path / "samples.tsv").write_text("sample\tfragments\trna\na\tf.tsv.gz\tr.h5ad\n")
    config = tmp_path / "config.yaml"
    config.write_text("samples: samples.tsv\n")
    default = pipeline.load_config(config)
    assert (default.kendall_null, default.specificity) == (None, False)
    config.write_text("samples: samples.tsv\nkendall_null: both\nspecificity: true\n")
    loaded = pipeline.load_config(config)
    seen = {}
    monkeypatch.setattr(model.Model, "load", lambda m: SimpleNamespace(name=m))
    monkeypatch.setattr(predict, "cluster", lambda *a, **kw: seen.update(kw))
    monkeypatch.setattr(pipeline, "write", lambda *a: None)
    pipeline.run_cluster(loaded, loaded.clusters[0])
    assert (seen["kendall_null"], seen["specificity"]) == ("both", True)
    config.write_text("samples: samples.tsv\nkendall_null: cis\n")
    with pytest.raises(ValueError, match="kendall_null must be"):
        pipeline.load_config(config)
    config.write_text("samples: samples.tsv\nspecificity: true\n")
    with pytest.raises(ValueError, match="specificity needs kendall_null"):
        pipeline.load_config(config)


def test_specificity_tables_are_written_and_removed(tmp_path):
    from sce2g import outputs

    tables = {
        "distance": pd.DataFrame({"null": ["trans"], "bin": ["0-10k"], "cis_rate": [0.5]}),
        "peaks": pd.DataFrame({"null": ["trans"], "peak_id": ["p"], "is_broad": [True]}),
    }
    outputs.write_specificity(tables, tmp_path)
    distance = pd.read_csv(tmp_path / "specificity" / "distance.tsv.gz", sep="\t")
    pd.testing.assert_frame_equal(distance, tables["distance"])
    peaks = pd.read_parquet(tmp_path / "specificity" / "peaks.parquet")
    pd.testing.assert_frame_equal(peaks, tables["peaks"])
    outputs.write_specificity(None, tmp_path)
    assert list((tmp_path / "specificity").iterdir()) == []
