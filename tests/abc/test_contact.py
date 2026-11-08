import contextlib
import importlib.util
import json
import urllib.request
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sce2g.abc import contact
from tests.abc import legacy_reference as legacy

CACHE_HIC = Path(__file__).parents[2] / "validation" / "hic" / "cache_hic.py"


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


def _stub_chunks(hic, blocks):
    calls = []

    def chunks(chrom, rows):
        calls.append(chrom)
        rows.resize(10)
        for keys, values in blocks:
            rows.add(keys >> 32, keys & 0xFFFFFFFF, values)
            yield keys, values

    hic._chunks = chunks
    return calls


def test_contacts_without_pixels():
    hic = contact.HiC("/data/x.hic")
    empty = np.array([], np.int64), np.array([])
    _stub_chunks(hic, [empty])
    assert np.isnan(hic.contacts("chr1", np.array([1, 2]), np.array([3, 4]))).all()


@pytest.mark.parametrize("cache", [False, True])
def test_contacts_cache(cache):
    hic = contact.HiC("/data/x.hic", cache=cache)
    keys = contact._bin_key(np.array([1, 1]), np.array([1, 3]))
    calls = _stub_chunks(hic, [(keys, np.array([2.0, 4.0]))])
    for _ in range(2):
        out = hic.contacts("chr1", np.array([1, 1, 2]), np.array([3, 1, 2]))
        np.testing.assert_array_equal(out, [4 / 5, 2 / 5, np.nan])
    assert len(calls) == (1 if cache else 2)


def test_table_cache_round_trip(tmp_path):
    source = contact.HiC("/data/x.hic")
    keys = contact._bin_key(np.array([1, 1, 1, 2]), np.array([1, 3, 8, 2]))
    _stub_chunks(source, [(keys, np.array([2.0, 4.0, 3.0, 1.0]))])
    manifest = {
        "source": source.path, "resolution": 5000, "normalization": "SCALE",
        "tss_hic_contribution": 100.0, "max_distance": 15_000,
        "chromosomes": {"chr1": 50_000, "chr2": 50_000},
    }  # fmt: skip
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    table = source.matrix("chr1", 15_000).astype({"bin1": "int32", "bin2": "int32"})
    table.to_parquet(tmp_path / "chr1.parquet")

    cache = contact.HiC(tmp_path)
    assert cache.backend == "table"
    assert cache.chromosomes() == manifest["chromosomes"]
    pd.testing.assert_frame_equal(cache.matrix("chr1", 15_000), source.matrix("chr1", 15_000))
    bin1, bin2 = np.array([1, 1, 2, 2, 1]), np.array([1, 3, 2, 4, 4])  # (1, 4) at the limit
    expected = source.contacts("chr1", bin1, bin2)
    np.testing.assert_array_equal(cache.contacts("chr1", bin1, bin2), expected)
    assert np.isnan(cache.contacts("chr3", bin1, bin2)).all()
    with pytest.raises(FileNotFoundError):
        cache.contacts("chr2", bin1, bin2)
    far = np.array([1, 1]), np.array([3, 8])  # (1, 8) 35 kb apart, beyond the cache
    assert np.isfinite(source.contacts("chr1", *far)).all()
    with pytest.raises(ValueError, match="within 15000"):
        cache.contacts("chr1", *far)
    with pytest.raises(ValueError, match="within 15000"):
        cache.matrix("chr1")
    with pytest.raises(ValueError, match="resolution 5000, not 10000"):
        contact.HiC(tmp_path, resolution=10_000)


def _cache_script():
    spec = importlib.util.spec_from_file_location("cache_hic", CACHE_HIC)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cache_script_names_tables_as_the_file(tmp_path, monkeypatch):
    keys = contact._bin_key(np.array([0, 0, 1]), np.array([0, 1, 1]))
    values = np.array([3.0, 2.0, 4.0])

    def chunks(self, chrom, rows):
        rows.resize(10)
        rows.add(keys >> 32, keys & 0xFFFFFFFF, values)
        yield keys, values

    monkeypatch.setattr(contact.HiC, "_chunks", chunks)
    monkeypatch.setattr(contact.HiC, "chromosomes", lambda self: {"chr22": 50_000, "All": 1})
    source, out = tmp_path / "x.hic", tmp_path / "cache"
    source.write_bytes(b"hic")
    _cache_script().main(str(source), out, "22", "chrZ")
    assert sorted(p.name for p in out.iterdir()) == ["chr22.json", "chr22.parquet", "manifest.json"]
    manifest = json.loads((out / "manifest.json").read_text())
    assert (manifest["size"], manifest["chromosomes"]) == (3, {"chr22": 50_000})
    bin1, bin2 = np.array([0, 0, 1]), np.array([0, 1, 1])
    np.testing.assert_array_equal(
        contact.HiC(out).contacts("chr22", bin1, bin2),
        contact.HiC(source).contacts("chr22", bin1, bin2),
    )


def test_cache_script_records_the_etag_of_a_url(monkeypatch):
    methods = []

    def urlopen(request, timeout):
        methods.append(request.get_method())
        headers = {"ETag": '"e1-2"', "Content-Length": "7"}
        return contextlib.nullcontext(SimpleNamespace(headers=headers))

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    version = _cache_script().source_version("https://example.org/x.hic")
    assert version == {"etag": '"e1-2"', "size": 7}
    assert methods == ["HEAD"]


@pytest.mark.parametrize("backend", ["hictkpy", "hicstraw"])
def test_contacts_missing_chromosome(tmp_path, backend):
    hictkpy = pytest.importorskip("hictkpy")
    pytest.importorskip(backend)
    path = str(tmp_path / "x.hic")
    writer = hictkpy.hic.FileWriter(path, {"chr1": 100_000}, 5000)
    writer.add_pixels(
        pd.DataFrame({"bin1_id": [0, 0, 1], "bin2_id": [0, 1, 1], "count": [3.0, 2.0, 4.0]})
    )
    writer.finalize()
    hic = contact.HiC(path, backend=backend)
    assert np.isnan(hic.contacts("chr2", np.array([0]), np.array([1]))).all()
