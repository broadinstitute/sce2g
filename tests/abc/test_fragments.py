import gzip

import numpy as np
import pandas as pd
import pytest

from abcmodel import signal


@pytest.fixture
def fragments(tmp_path):
    rng = np.random.default_rng(0)
    n = 3000
    start = np.sort(rng.integers(0, 50_000, n))
    end = start + rng.integers(1, 600, n)
    barcode = rng.choice(["AAA", "CCC", "GGG", "TTT"], n)
    path = tmp_path / "fragments.tsv.gz"
    with gzip.open(path, "wt") as f:
        f.write("# id=test\n")
        for s, e, b in zip(start, end, barcode, strict=True):
            f.write(f"chr1\t{s}\t{e}\t{b}\t1\n")
    return path, pd.DataFrame({"start": start, "end": end, "barcode": barcode})


REGIONS = pd.DataFrame(
    {"chr": "chr1", "start": np.arange(0, 50_000, 700), "end": np.arange(0, 50_000, 700) + 500}
)
GROUPS = pd.Series({"AAA": "c1", "CCC": "c1", "GGG": "c2"})


def _hits(starts, ends, a, b):
    zero = starts == ends
    starts, ends = np.where(zero, starts - 1, starts), np.where(zero, ends + 1, ends)
    return ((starts < b) & (ends > a)).sum()


def brute(frags, flavor):
    s, e = frags["start"].to_numpy(), frags["end"].to_numpy()
    out = []
    for a, b in zip(REGIONS["start"], REGIONS["end"], strict=True):
        if flavor == "abc":
            mid = (s + e) // 2
            out.append(_hits(s, mid, a, b) + _hits(mid + 1, e, a, b))
        elif flavor == "fragment":
            out.append(((s < b) & (e > a)).sum())
        elif flavor == "insertion":
            out.append(((s >= a) & (s < b)).sum() + ((e - 1 >= a) & (e - 1 < b)).sum())
        else:
            out.append((((s >= a) & (s < b)) | ((e - 1 >= a) & (e - 1 < b))).sum())
    return np.array(out)


@pytest.mark.parametrize("flavor", signal.FLAVORS)
def test_flavors_match_brute_force(fragments, flavor):
    path, frags = fragments
    counts = signal.count_fragments(path, REGIONS, groups=GROUPS, flavor=flavor)
    assert list(counts.columns) == ["c1", "c2"]
    for group, barcodes in (("c1", ["AAA", "CCC"]), ("c2", ["GGG"])):
        sub = frags[frags["barcode"].isin(barcodes)]
        np.testing.assert_array_equal(counts[group].to_numpy(), brute(sub, flavor))
        per_fragment = 2 if flavor in ("abc", "insertion") else 1
        assert counts.attrs["total"][group] == per_fragment * len(sub)


def test_without_groups(fragments):
    path, frags = fragments
    counts = signal.count_fragments(path, REGIONS, flavor="fragment")
    np.testing.assert_array_equal(counts["all"].to_numpy(), brute(frags, "fragment"))


def test_unknown_flavor(fragments):
    with pytest.raises(ValueError, match="flavor"):
        signal.read_fragments(fragments[0], flavor="reads")
