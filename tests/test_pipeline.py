import numpy as np
import pandas as pd

from sce2g import io, qc


def test_read_clusters_resolves_paths_and_models(tmp_path):
    (tmp_path / "my_model").mkdir()
    table = tmp_path / "clusters.tsv"
    table.write_text(
        "cluster\trna_matrix_file\tatac_frag_file\tHiC_file\tmodel_dir\n"
        "a\trna.h5ad\tfrags.tsv.gz\t\tmodels/multiome_powerlaw_v3,my_model\n"
        "b\t\tfrags_b.tsv.gz\t\tmodels/scATAC_powerlaw_v3\n"
    )
    a, b = io.read_clusters(table)
    assert a.rna == tmp_path / "rna.h5ad"
    assert a.hic is None
    assert a.models == ["multiome_powerlaw_v3", str(tmp_path / "my_model")]
    assert b.rna is None
    assert b.models == ["scATAC_powerlaw_v3"]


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
    pred = pd.DataFrame({"TargetGene": ["A", "A", "B", "C"], "E2G.Score.qnorm": [0.5, 0.2, 0, 0.9]})
    hits = pd.DataFrame(
        {
            "chr": "chr1",
            "start": [0, 0, 100],
            "end": [50, 50, 300],
            "TargetGene": ["A", "C", "C"],
            "class": ["genic", "genic", "promoter"],
            "distance": [10.0, 30.0, 5.0],
        }
    )
    row = qc.stats(pred, hits).iloc[0]
    assert row["n_enh_elements"] == 1
    assert row["n_enh_gene_links"] == 2
    assert row["mean_genes_per_enh"] == 2
    assert row["mean_dist_to_tss"] == 20
    assert row["n_genes_active_promoter"] == 3
    assert row["n_genes_not_expressed"] == 1
