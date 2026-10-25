import json

import numpy as np
import pandas as pd
import pytest

from sce2g import features, outputs, predictors
from sce2g.features import GENE
from sce2g.predictors import n_tss_between
from sce2g.store import Store
from tests.test_predictors import toy_inputs

TABLE = pd.DataFrame(
    {
        "feature": ["n_tss_between", "abc_score", "gene_is_ubiquitous_uniform"],
        "input": ["n_tss_between", "abc_score", "gene_is_ubiquitous_uniform"],
        "second_input": [np.nan] * 3,
        "aggregate": ["max", "sum", "max"],
        "fill": [0, 0, 0],
    }
)


def test_features_are_computed_once_and_cached(tmp_path, monkeypatch):
    store = Store.create(tmp_path / "s", toy_inputs(), {"cluster": "toy"})
    first = store.features(["n_tss_between", "abc_score"])
    calls = []
    monkeypatch.setattr(n_tss_between, "compute", lambda *a, **k: calls.append(1))
    again = Store(tmp_path / "s").features(["n_tss_between", "abc_score"])
    assert calls == []
    pd.testing.assert_frame_equal(first, again)
    prov = json.loads((tmp_path / "s" / "provenance.json").read_text())
    assert prov["source"] == {"cluster": "toy"}
    assert prov["features"]["n_tss_between"]["params"] == {"anchor": "midpoint"}


def test_changed_params_or_version_recompute(tmp_path, monkeypatch):
    store = Store.create(tmp_path / "s", toy_inputs(), {})
    store.features(["n_tss_between"])
    far = store.features(["n_tss_between"], {"anchor": "far"})
    assert store.provenance["features"]["n_tss_between"]["params"] == {"anchor": "far"}
    assert far["n_tss_between"].tolist() == [2, 2, 1]
    monkeypatch.setattr(n_tss_between, "VERSION", n_tss_between.VERSION + 1)
    store.features(["n_tss_between"], {"anchor": "far"})
    assert store.provenance["features"]["n_tss_between"]["version"] == n_tss_between.VERSION


def test_table_matches_in_memory_features(tmp_path):
    inputs = toy_inputs()
    from_store = Store.create(tmp_path / "s", inputs, {}).table(TABLE)
    pd.testing.assert_frame_equal(from_store, features.table(inputs, TABLE))


def test_inputs_round_trip(tmp_path):
    Store.create(tmp_path / "s", toy_inputs(), {})
    loaded = Store(tmp_path / "s").inputs()
    pd.testing.assert_frame_equal(loaded.pairs, outputs.pairs(toy_inputs().pairs))
    pd.testing.assert_frame_equal(loaded.genes, toy_inputs().genes)
    assert loaded.chrom_sizes == {"chr1": 100_000}
    assert loaded.arc is None


@pytest.mark.parametrize(
    ("table", "expected"),
    [
        (pd.DataFrame({GENE: ["ENSG1", "ENSG9"], "score": [7.0, 1.0]}), [7.0, 7.0, 7.0]),
        (
            pd.DataFrame(
                {
                    "chr": "chr1",
                    "start": [0, 900, 950],
                    "end": [200, 1000, 1100],
                    "score": [1.0, 2.0, 4.0],
                }
            ),
            [1.0, 4.0, 0.0],  # half-open: 900-1000 only touches the second element
        ),
        (
            pd.DataFrame(
                {"chr": "chr1", "start": [5100], "end": [5200], GENE: ["ENSG1"], "score": [9.0]}
            ),
            [0.0, 0.0, 9.0],
        ),
    ],
    ids=["gene", "element", "pair"],
)
def test_add_features_by_key(tmp_path, table, expected):
    store = Store.create(tmp_path / "s", toy_inputs(), {})
    source = tmp_path / "scores.tsv"
    table.to_csv(source, sep="\t", index=False)
    assert store.add_features(table, "mine", fill=0.0, source=source) == ["score"]
    assert store.features(["score"])["score"].tolist() == expected
    entry = store.provenance["added"]["mine"]
    assert entry["sha256"]
    assert entry["columns"] == ["score"]


def test_unknown_column_is_explained(tmp_path):
    store = Store.create(tmp_path / "s", toy_inputs(), {})
    with pytest.raises(ValueError, match="no predictor or added table"):
        store.features(["nope"])


def test_registry_is_unchanged_by_store():
    assert "n_tss_between" in predictors.REGISTRY


def test_duplicate_gene_ids_are_rejected_and_tables_can_be_removed(tmp_path):
    store = Store.create(tmp_path / "s", toy_inputs(), {})
    with pytest.raises(ValueError, match="one row per gene"):
        store.add_features(pd.DataFrame({GENE: ["ENSG1", "ENSG1"], "x": [1.0, 2.0]}), "dup")
    store.add_features(pd.DataFrame({GENE: ["ENSG1"], "x": [1.0]}), "once")
    with pytest.warns(UserWarning, match="replacing"):
        store.add_features(pd.DataFrame({GENE: ["ENSG1"], "x": [2.0]}), "once")
    store.remove_features("once")
    assert "once" not in store.provenance["added"]
    with pytest.raises(ValueError, match="no predictor or added table"):
        store.features(["x"])
