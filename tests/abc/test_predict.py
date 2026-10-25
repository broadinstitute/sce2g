import numpy as np
import pandas as pd

from abcmodel import predict


def _tables(chroms):
    rng = np.random.default_rng(0)
    enh = pd.DataFrame(
        {
            "chr": np.repeat(chroms, 30),
            "start": np.tile(np.arange(30) * 100_000, len(chroms)),
            "class": "intergenic",
            "activity_base": rng.random(30 * len(chroms)),
            "normalized_dhs": rng.random(30 * len(chroms)),
        }
    ).assign(end=lambda d: d["start"] + 500, name=lambda d: d["chr"] + d["start"].astype(str))
    genes = pd.DataFrame(
        {
            "chr": np.repeat(chroms, 5),
            "symbol": [f"g{i}" for i in range(5 * len(chroms))],
            "Ensembl_ID": [f"ENSG{i}" for i in range(5 * len(chroms))],
            "tss": np.tile(np.arange(5) * 600_000, len(chroms)),
            "Expression": np.nan,
            "PromoterActivityQuantile": 0.5,
            "DHS.RPKM.quantile.TSS1Kb": 0.5,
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
