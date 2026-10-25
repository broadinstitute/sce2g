import numpy as np
import pandas as pd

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
