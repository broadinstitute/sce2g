from collections import defaultdict

import numpy as np
import pytest

from abcmodel import contact
from tests import legacy_reference as legacy


def test_powerlaw_matches_legacy():
    d = np.random.default_rng(0).uniform(0, 5e6, 1000)
    np.testing.assert_array_equal(
        contact.powerlaw(d, 1.02, 5.96), legacy.get_powerlaw_at_distance(d, 1.02, 5.96)
    )


def test_powerlaw_requires_positive_parameters():
    with pytest.raises(ValueError, match="positive"):
        contact.powerlaw(np.array([1.0]), -1, 1)


def _records(rng, res, n_bins, n):
    x = rng.integers(0, n_bins, n)
    y = np.minimum(x + rng.integers(0, 6, n), n_bins - 1)
    keys = np.unique(x * n_bins + y)
    x, y = keys // n_bins, keys % n_bins
    return x * res, y * res, rng.random(len(x)).astype(np.float32).astype(np.float64)


def test_row_sums_match_legacy():
    rng = np.random.default_rng(1)
    res, chunk = 5000, 10
    x, y, v = _records(rng, res, 40, 200)
    bin_sums = defaultdict(float)
    rows = contact._RowSums(50)
    for start in range(0, 40 * res, chunk * res):
        end = start + chunk * res - res
        sel = ((x >= start) & (x <= end)) | ((y >= start) & (y <= end))
        recs = list(zip(x[sel], y[sel], v[sel], strict=True))
        legacy.add_records_to_bin_sums(recs, bin_sums, start, end)
        xs, ys, vs = x[sel], y[sel], v[sel]
        rows.add(xs // res, ys // res, np.where((xs < start) | (ys > end), vs / 2, vs))
    assert rows.mean() == np.mean(list(bin_sums.values()))


@pytest.mark.parametrize("res", [5000, 1000])
def test_fill_diagonal_matches_legacy(res):
    rng = np.random.default_rng(2)
    x, y, v = _records(rng, res, 60, 300)
    df = legacy.create_df_from_records(list(zip(x, y, v, strict=True)), res)
    keys = contact._bin_key(x // res, y // res)
    order = np.argsort(keys)
    filled = contact._fill_diagonal(keys[order], v[order], res, 100.0)
    expected = df["counts"].to_numpy()[order]
    np.testing.assert_array_equal(filled, expected)


class FakeHiC:
    resolution = 5000

    def matrix(self, chrom, max_distance):
        import pandas as pd

        b1, b2 = np.meshgrid(np.arange(2000), np.arange(2000), indexing="ij")
        keep = (b2 >= b1) & ((b2 - b1) * 5000 <= max_distance)
        d = np.maximum((b2 - b1) * 5000, 1)
        return pd.DataFrame(
            {"bin1": b1[keep], "bin2": b2[keep], "contact": (np.exp(2.0) * d**-1.1)[keep]}
        )


def test_fit_powerlaw_recovers_exponent():
    fit = contact.fit_powerlaw(FakeHiC(), ["chr1"], max_distance=500_000)
    assert fit.gamma == pytest.approx(1.1, rel=0.05)


def test_backend_selection():
    assert contact.HiC("https://example.org/x.hic").backend == "hicstraw"
    assert contact.HiC("/data/x.hic").backend == "hictkpy"
    assert contact.HiC("/data/x.hic", backend="hicstraw").backend == "hicstraw"
    with pytest.raises(ValueError, match="backend"):
        contact.HiC("/data/x.hic", backend="cooler")
