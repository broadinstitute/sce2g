"""Training against legacy ENCODE_rE2G outputs (``validation/training/run_legacy.sh``)."""

import pickle
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from sce2g import features, train
from sce2g import legacy as column_names
from sce2g.abc import io
from tests.golden import exact, legacy

pytestmark = pytest.mark.golden

GOLD = legacy.WORK / "golden" / "training"
CRISPR = legacy.LEGACY / "resources/EPCrisprBenchmark_ensemble_data_GRCh38.intGENCODEv43.tsv.gz"
TABLE = legacy.LEGACY / "models/multiome_powerlaw_v3/feature_table.tsv"
if not GOLD.exists():
    pytest.skip("legacy training outputs not available", allow_module_level=True)


def test_crispr_overlap_identical():
    cluster = legacy.chr22_clusters()["cluster1"]
    feats = pd.read_csv(
        cluster.file("genomewide_features.tsv.gz"), sep="\t", float_precision="round_trip"
    )
    with (
        mock.patch.object(features, "_overlap_by_gene", legacy.legacy_overlap_by_gene),
        mock.patch.object(features, "aggregate_hits", legacy.legacy_aggregate_hits),
    ):
        merged, missing = train.crispr_overlap(
            column_names.rename(feats),
            train.read_crispr(CRISPR),
            column_names.feature_table(pd.read_csv(TABLE, sep="\t")),
            io.read_genes(legacy.TSS),
        )
    gold = GOLD / "cluster1_multiome"
    keys = ["dataset", "name", "measuredGeneSymbol"]
    assert exact.compare(merged, gold / "crispr_features.tsv.gz", keys, names="crispr")[1:] == []
    assert exact.compare(missing, gold / "crispr_missing.tsv.gz", keys, names="crispr")[1:] == []
    processed = train.for_training(merged, io.read_genes(legacy.TSS))
    keys = ["dataset", "name", "gene_name"]
    report = exact.compare(processed, gold / "for_training.tsv.gz", keys, names="crispr")
    assert report[1:] == []


def test_fit_matches_legacy_lbfgs():
    gold = GOLD / "synthetic"
    data = pd.read_csv(gold / "for_training.tsv", sep="\t", float_precision="round_trip")
    data = column_names.rename(data, "crispr")
    fit = train.fit(data, column_names.feature_table(pd.read_csv(TABLE, sep="\t")))
    old = pd.read_csv(gold / "model/model_coefficients.tsv", sep="\t")
    np.testing.assert_allclose(fit.coef, old["coefficient"], atol=1e-3)
    for chrom, (coef, _) in fit.cv.items():
        with open(gold / f"model/model_test_{chrom}.pkl", "rb") as f:
            m = pickle.load(f)
        np.testing.assert_allclose(coef, m.coef_[0], atol=1e-2)
    pred = pd.read_csv(gold / "model/training_predictions.tsv", sep="\t")
    np.testing.assert_allclose(fit.predictions["e2g_score"], pred["E2G.Score"], atol=1e-3)
