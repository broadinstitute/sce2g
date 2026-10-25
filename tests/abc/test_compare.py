import pandas as pd

from tests.abc.golden import legacy
from tests.abc.golden.compare import compare, read_text


def test_harness_detects_changes(mini):
    sample = legacy.mini_samples()["mini_dhs"]
    old = read_text(sample.golden_file("expressed")).to_pandas()
    keys = ["chr", "start", "end", "TargetGene", "TargetGeneTSS"]
    assert compare("same", old.sample(frac=1, random_state=0), old, keys).ok
    changed = old.copy()
    changed.loc[3, "ABC.Score"] = "0.123457"
    report = compare("changed", changed, old, keys)
    assert not report.ok
    assert report.mismatches == {"ABC.Score": 1}
    assert not compare("missing", old.drop(columns="distance"), old, keys).ok
    assert not compare("rows", old.iloc[1:], old, keys).ok


def test_symbol_sets_ignore_order():
    old = pd.DataFrame({"chr": ["chr1"], "start": ["1"], "end": ["2"], "genicSymbol": ["A,B"]})
    new = old.assign(genicSymbol=["B,A"])
    assert compare("sets", new, old, ["chr", "start", "end"], sets=["genicSymbol"]).ok
