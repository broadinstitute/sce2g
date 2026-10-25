import gzip

import numpy as np
import pandas as pd

from sce2g import _intervals, kendall, rna
from sce2g.abc import _intervals as abc_intervals
from sce2g.predictors import num_candidate_enh_gene


def random_pairs(n, seed):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "chr": rng.choice(["chr1", "chr2"], n),
            "TargetGeneEnsembl_ID": rng.choice([f"ENSG{i}" for i in range(50)], n),
            "start": rng.integers(0, 100_000, n),
        }
    )
    df["end"] = df["start"] + rng.integers(0, 3000, n)
    return df


def test_overlap_by_gene_matches_string_keys():
    a, b = random_pairs(5000, 0), random_pairs(2000, 1)
    b.loc[0, "end"] = b.loc[0, "start"] + 10_000_000
    ia, ib = _intervals.overlap_by_gene(a, b)
    ja, jb = abc_intervals.overlap_pairs(
        a.assign(chr=a["chr"] + ":" + a["TargetGeneEnsembl_ID"]),
        b.assign(chr=b["chr"] + ":" + b["TargetGeneEnsembl_ID"]),
    )
    assert set(zip(ia, ib, strict=True)) == set(zip(ja, jb, strict=True))


def test_num_candidate_enh_gene_counts_outward_from_tss():
    pred = pd.DataFrame(
        {
            "TargetGeneEnsembl_ID": ["E1", "E1", "E1", "E1", "E2", "E2"],
            "start": [100, 300, 900, 1500, 100, 5000],
            "end": [200, 400, 1100, 1600, 200, 5100],
            "TargetGeneTSS": [1000, 1000, 1000, 1000, 3000, 3000],
        }
    )
    assert num_candidate_enh_gene.rank(pred).tolist() == [2, 1, 0, 1, 1, 1]


def test_kendall_pairs_dedup_and_order():
    peaks = pd.DataFrame({"chr": "chr1", "start": [100, 100, 1000], "end": [200, 200, 10000]})
    pred = pd.DataFrame(
        {
            "chr": "chr1",
            "start": [150, 160, 1500],
            "end": [250, 260, 1600],
            "TargetGene": ["B", "B2", "A"],
            "TargetGeneEnsembl_ID": ["E2", "E2", "E1"],
        }
    )
    out = kendall.pairs(peaks, pred)
    assert out["PairName"].tolist() == ["chr1-100-200_E2", "chr1-1000-10000_E1"]
    assert out["TargetGene"].tolist() == ["B", "A"]
    assert out["PeakName"].tolist() == ["chr1-100-200", "chr1-1000-10000"]
    assert out["TargetGeneEnsembl_ID"].tolist() == ["E2", "E1"]


def test_kendall_threads_default_to_available_cpus(monkeypatch):
    import os

    import scipy.sparse as sp

    from sce2g.abc import _cpus

    table = pd.DataFrame({"TargetGeneEnsembl_ID": ["E1"], "PeakName": ["p"]})
    x = sp.csc_matrix(np.array([[0.0, 0, 1, 1]]))
    for threads, expected in ((None, str(_cpus.available())), (3, "3")):
        monkeypatch.setenv("RAYON_NUM_THREADS", "1")
        tau = kendall.correlations(table, x, ["E1"], x, ["p"], threads=threads)
        assert os.environ["RAYON_NUM_THREADS"] == expected
        np.testing.assert_allclose(tau, [1.0])


def test_gtf_gene_names(tmp_path):
    gtf = tmp_path / "genes.gtf.gz"
    lines = [
        "#header",
        'chr1\tX\tgene\t1\t10\t.\t+\t.\tgene_id "ENSG01.5"; gene_type "x"; gene_name "A";',
        'chr1\tX\ttranscript\t1\t10\t.\t+\t.\tgene_id "ENSG01.5"; gene_name "A";',
        'chr1\tX\tgene\t20\t30\t.\t+\t.\tgene_id "ENSG02.1_PAR_Y"; gene_name "B";',
    ]
    with gzip.open(gtf, "wt") as f:
        f.write("\n".join(lines) + "\n")
    names = rna.gene_names(gtf)
    assert names.to_dict("list") == {
        "gene_ref_name": ["A", "B"],
        "Ensembl_ID": ["ENSG01", "ENSG02.1_PAR_Y"],
    }
