import numpy as np
import pandas as pd

from sce2g.abc import qc


def test_prediction_metrics_without_pairs():
    pred = pd.DataFrame(columns=["chr", "start", "end", "TargetGeneEnsembl_ID", "distance"])
    metrics, tables = qc.prediction_metrics(pred, ["chr1"])
    assert metrics["NumEnhancers"] == 0
    assert np.isnan(metrics["EG10th"])
    assert np.isnan(metrics["MedianEGDist"])
    assert tables["EnhancerPerGene"].empty
