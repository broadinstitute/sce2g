import importlib.util

import numpy as np
import pandas as pd
import pytest

from sce2g.abc import contact
from tests.abc.golden import legacy

PRED = legacy.LEGACY / "tests" / "test_data" / "test_pred_df.tsv"
pytestmark = [
    pytest.mark.golden,
    pytest.mark.slow,
    pytest.mark.skipif(not PRED.exists(), reason="legacy test data not available"),
]
HICSTRAW = importlib.util.find_spec("hicstraw") is not None
SOURCES = [
    pytest.param(
        legacy.HIC_URL,
        "hicstraw",
        marks=[
            pytest.mark.network,
            pytest.mark.skipif(not HICSTRAW, reason="hic-straw not installed"),
        ],
        id="hicstraw-url",
    ),
    pytest.param(
        str(legacy.HIC_LOCAL),
        "hictkpy",
        marks=pytest.mark.skipif(not legacy.HIC_LOCAL.exists(), reason="local .hic not available"),
        id="hictkpy-local",
    ),
]


@pytest.mark.parametrize(("path", "backend"), SOURCES)
def test_hic_matches_juicebox_values(path, backend):
    pred = pd.read_csv(PRED, sep="\t")
    hic = contact.HiC(path, resolution=5000, backend=backend)
    enh_bin = np.floor(pred["enh_midpoint"] / 5000).astype(np.int64)
    tss_bin = np.floor(pred["TargetGeneTSS"] / 5000).astype(np.int64)
    values = hic.contacts("chr22", np.minimum(enh_bin, tss_bin), np.maximum(enh_bin, tss_bin))
    np.testing.assert_allclose(values, pred["hic_contact"], atol=1e-9, rtol=0)
