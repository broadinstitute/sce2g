import numpy as np
import pandas as pd

from sce2g.abc import qc


def test_link_metrics_without_pairs():
    links = pd.DataFrame(columns=["chr", "start", "end", "gene_id", "distance"])
    metrics = qc.link_metrics(links, ["chr1"])
    assert metrics["n_links"] == 0
    assert np.isnan(metrics["distance_10th_percentile"])
    assert np.isnan(metrics["median_distance"])
