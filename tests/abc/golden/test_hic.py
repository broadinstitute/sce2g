import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sce2g.abc import contact
from tests.abc.golden import legacy

PRED = legacy.LEGACY / "tests" / "test_data" / "test_pred_df.tsv"
CACHE_HIC = Path(__file__).parents[3] / "validation" / "hic" / "cache_hic.py"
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


def _pred_bins():
    pred = pd.read_csv(PRED, sep="\t")
    enh_bin = np.floor(pred["enh_midpoint"] / 5000).astype(np.int64)
    tss_bin = np.floor(pred["TargetGeneTSS"] / 5000).astype(np.int64)
    return pred, np.minimum(enh_bin, tss_bin), np.maximum(enh_bin, tss_bin)


@pytest.mark.parametrize(("path", "backend"), SOURCES)
def test_hic_matches_juicebox_values(path, backend):
    pred, bin1, bin2 = _pred_bins()
    hic = contact.HiC(path, resolution=5000, backend=backend)
    values = hic.contacts("chr22", bin1, bin2)
    np.testing.assert_allclose(values, pred["hic_contact"], atol=1e-9, rtol=0)


@pytest.mark.skipif(not legacy.HIC_LOCAL.exists(), reason="local .hic not available")
def test_table_cache_matches_hic(tmp_path):
    subprocess.run([sys.executable, CACHE_HIC, legacy.HIC_LOCAL, tmp_path, "chr22"], check=True)
    cache = contact.HiC(tmp_path)
    hic = contact.HiC(str(legacy.HIC_LOCAL), backend="hictkpy", cache=True)
    pd.testing.assert_frame_equal(
        cache.matrix("chr22", 5_000_000), hic.matrix("chr22", 5_000_000), check_exact=True
    )
    _, bin1, bin2 = _pred_bins()
    values = cache.contacts("chr22", bin1, bin2)
    assert np.isfinite(values).all()
    np.testing.assert_array_equal(values, hic.contacts("chr22", bin1, bin2))
    fits = [contact.fit_powerlaw(h, ["chr22"]) for h in (cache, hic)]
    assert (fits[0].gamma, fits[0].scale) == (fits[1].gamma, fits[1].scale)
