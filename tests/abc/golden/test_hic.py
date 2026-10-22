import numpy as np
import pandas as pd
import pytest

from abcmodel import contact
from tests.golden import legacy

PRED = legacy.LEGACY / "tests" / "test_data" / "test_pred_df.tsv"
pytestmark = [
    pytest.mark.golden,
    pytest.mark.network,
    pytest.mark.slow,
    pytest.mark.skipif(not PRED.exists(), reason="legacy test data not available"),
]


def test_hic_streaming_matches_juicebox_values():
    pred = pd.read_csv(PRED, sep="\t")
    hic = contact.HiC(legacy.HIC_URL, resolution=5000)
    enh_bin = np.floor(pred["enh_midpoint"] / 5000).astype(np.int64)
    tss_bin = np.floor(pred["TargetGeneTSS"] / 5000).astype(np.int64)
    values = hic.contacts("chr22", np.minimum(enh_bin, tss_bin), np.maximum(enh_bin, tss_bin))
    np.testing.assert_allclose(values, pred["hic_contact"], atol=1e-9, rtol=0)
