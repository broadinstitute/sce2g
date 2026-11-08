import gzip

import numpy as np
import pandas as pd
import pytest

from sce2g.abc import signal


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


def read_midpoints(frags, flavor):
    s, e = frags["start"].to_numpy(), frags["end"].to_numpy()
    if flavor == "abc":
        mid = (s + e) // 2
        s, e = np.r_[s, mid + 1], np.r_[mid, e]
    elif flavor == "insertion":
        s, e = np.r_[s, e - 1], np.r_[s + 1, e]
    zero = s == e
    s, e = np.where(zero, s - 1, s), np.where(zero, e + 1, e)
    return s + (e - s) // 2


@pytest.mark.parametrize("flavor", ["abc", "fragment", "insertion"])
def test_midpoint_counts_match_brute_force(fragments, flavor):
    _, frags = fragments
    codes = np.zeros(len(frags), dtype=np.int32)
    chroms = np.array(["chr1"], dtype=object)
    loaded = signal.Fragments(
        "f", codes, chroms, frags["start"].to_numpy(), frags["end"].to_numpy()
    )
    reads = signal._source("f", loaded, flavor, midpoints=True)
    cuts = REGIONS["start"].to_numpy()[:, None] + np.array([0, 100, 300, 500])
    pieces = pd.DataFrame(
        {"chr": "chr1", "start": cuts[:, :-1].ravel(), "end": cuts[:, 1:].ravel()}
    )
    counts = reads.count_midpoints(pieces)
    mids = read_midpoints(frags, flavor)
    bounds = zip(pieces["start"], pieces["end"], strict=True)
    np.testing.assert_array_equal(counts, [((mids >= a) & (mids < b)).sum() for a, b in bounds])
    parents = counts.reshape(-1, 3).sum(axis=1)  # each read counts once among the pieces
    np.testing.assert_array_equal(parents, reads.count_midpoints(REGIONS))
    assert (parents <= brute(frags, flavor)).all()


def test_midpoints_need_reads(fragments):
    path, _ = fragments
    frags = signal.Fragments.read(path, barcodes=False)
    with pytest.raises(ValueError, match="without midpoints"):
        signal._source("f", frags, "abc").count_midpoints(REGIONS)
    with pytest.raises(ValueError, match="no read midpoints"):
        signal._source("f", frags, "paired-insertion", midpoints=True)


def test_without_groups(fragments):
    path, frags = fragments
    counts = signal.count_fragments(path, REGIONS, flavor="fragment")
    np.testing.assert_array_equal(counts["all"].to_numpy(), brute(frags, "fragment"))


def test_unknown_flavor(fragments):
    with pytest.raises(ValueError, match="flavor"):
        signal.read_fragments(fragments[0], flavor="reads")


def test_nan_groups_are_ignored(fragments):
    path, frags = fragments
    groups = pd.Series({"AAA": "c1", "CCC": np.nan, "GGG": None, "TTT": "c1"})
    counts = signal.count_fragments(path, REGIONS, groups=groups, flavor="fragment")
    assert list(counts.columns) == ["c1"]
    sub = frags[frags["barcode"].isin(["AAA", "TTT"])]
    np.testing.assert_array_equal(counts["c1"].to_numpy(), brute(sub, "fragment"))


def test_categorical_groups(fragments):
    path, _ = fragments
    groups = GROUPS.astype("category")
    expected = signal.count_fragments(path, REGIONS, groups=GROUPS)
    pd.testing.assert_frame_equal(signal.count_fragments(path, REGIONS, groups=groups), expected)


def test_read_codes_across_chunks(tmp_path, monkeypatch):
    import pyarrow.csv as pacsv

    rng = np.random.default_rng(1)
    n = 2000
    table = pd.DataFrame(
        {
            "chr": np.where(np.arange(n) < n // 2, "chr2", rng.choice(["chr1", "chrX"], n)),
            "start": rng.integers(0, 10_000, n),
            "barcode": rng.choice(["AAA", "CCC", "GGG"], n),
        }
    )
    table.insert(2, "end", table["start"] + 50)
    path = tmp_path / "fragments.tsv"
    table.to_csv(path, sep="\t", header=False, index=False)
    options = pacsv.ReadOptions
    monkeypatch.setattr(pacsv, "ReadOptions", lambda **kw: options(**kw | {"block_size": 4096}))
    frags = signal.Fragments.read(path)
    assert frags.starts.dtype == np.int32
    assert list(frags.chroms) == list(pd.unique(table["chr"]))
    assert (frags.chroms[frags.chrom_codes] == table["chr"]).all()
    assert (frags.barcodes[frags.barcode_codes] == table["barcode"]).all()
    np.testing.assert_array_equal(frags.ends, table["end"])


def test_positions_beyond_int32(tmp_path):
    path = tmp_path / "fragments.tsv"
    path.write_text("chr1\t3000000000\t3000000100\tAAA\t1\n")
    frags = signal.Fragments.read(path, barcodes=False)
    assert frags.starts.dtype == np.int64
    assert frags.barcodes is None
    assert frags.starts[0] == 3_000_000_000


def test_abc_reads_near_int32_limit(tmp_path):
    path = tmp_path / "fragments.tsv"
    path.write_text("chr1\t2000000000\t2000000101\tAAA\t1\n")
    reads = signal.read_fragments(path)["all"]
    assert reads.starts["chr1"].dtype == np.int32
    assert reads.starts["chr1"].tolist() == [2_000_000_000, 2_000_000_051]
    assert reads.ends["chr1"].tolist() == [2_000_000_050, 2_000_000_101]


@pytest.mark.parametrize("flavor", signal.FLAVORS)
def test_unsorted_file_and_fragments_input(tmp_path, fragments, flavor):
    _, frags = fragments
    frags = frags.assign(chr=np.where(np.arange(len(frags)) % 3 == 0, "chr2", "chr1"))
    shuffled = frags.sample(frac=1, random_state=0)
    unsorted = tmp_path / "unsorted_fragments.tsv"
    shuffled[["chr", "start", "end", "barcode"]].to_csv(
        unsorted, sep="\t", header=False, index=False
    )
    regions = pd.concat([REGIONS, REGIONS.assign(chr="chr2")], ignore_index=True)
    counts = signal.count_fragments(unsorted, regions, groups=GROUPS, flavor=flavor)
    loaded = signal.Fragments.read(unsorted)
    same = signal.count_fragments(loaded, regions, groups=GROUPS, flavor=flavor)
    pd.testing.assert_frame_equal(counts, same)
    for group, barcodes in (("c1", ["AAA", "CCC"]), ("c2", ["GGG"])):
        sub = frags[frags["barcode"].isin(barcodes)]
        for chrom, rows in ((c, regions["chr"] == c) for c in ("chr1", "chr2")):
            expected = brute(sub[sub["chr"] == chrom], flavor)
            np.testing.assert_array_equal(counts.loc[rows, group].to_numpy(), expected)


def test_load_all_reads_each_file_once(monkeypatch):
    calls = []
    monkeypatch.setattr(signal, "load", lambda p: calls.append(p) or p)
    cache = {"b.bam": "cached"}
    out = signal.load_all({"DHS": ["a.bam", "b.bam"], "H3K27ac": ["a.bam"]}, cache)
    assert calls == ["a.bam"]
    assert out == {"DHS": ["a.bam", "cached"], "H3K27ac": ["a.bam"]}
