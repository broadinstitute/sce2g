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
    assert prov["features"]["n_tss_between"]["params"] == {"anchor": "far"}


def test_changed_params_or_version_recompute(tmp_path, monkeypatch):
    store = Store.create(tmp_path / "s", toy_inputs(), {})
    store.features(["n_tss_between"])
    mid = store.features(["n_tss_between"], {"anchor": "midpoint"})
    assert store.provenance["features"]["n_tss_between"]["params"] == {"anchor": "midpoint"}
    assert mid["n_tss_between"].tolist() == [2, 2, 1]
    monkeypatch.setattr(n_tss_between, "VERSION", n_tss_between.VERSION + 1)
    store.features(["n_tss_between"], {"anchor": "midpoint"})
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
    assert loaded.kendall is None


def test_rna_columns_survive_a_version_change(tmp_path, monkeypatch):
    from sce2g.predictors import arc_e2g
    from tests.test_predictors import toy_rna_inputs

    store = Store.create(tmp_path / "s", toy_rna_inputs(), {})
    first = store.features(["kendall", "arc_e2g_score", "rna_tpm"])
    monkeypatch.setattr(arc_e2g, "VERSION", arc_e2g.VERSION + 1)
    again = Store(tmp_path / "s").features(["kendall", "arc_e2g_score", "rna_tpm"])
    pd.testing.assert_frame_equal(first, again)
    assert (tmp_path / "s" / "kendall.parquet").exists()


def test_a_change_of_a_used_predictor_recomputes(tmp_path, monkeypatch):
    from sce2g.predictors import arc_e2g, kendall
    from tests.test_predictors import toy_rna_inputs

    store = Store.create(tmp_path / "s", toy_rna_inputs(), {})
    store.features(["arc_e2g_score"])
    assert store.provenance["features"]["arc_e2g"]["uses"]["kendall"]["version"] == kendall.VERSION
    calls = []
    monkeypatch.setattr(arc_e2g, "compute", lambda inputs: calls.append(1) or pd.DataFrame())
    store.features(["arc_e2g_score"])
    assert calls == []
    monkeypatch.setattr(kendall, "VERSION", kendall.VERSION + 1)
    store.features(["arc_e2g_score"])
    assert calls == [1]


def test_recreating_a_store_removes_added_tables(tmp_path):
    store = Store.create(tmp_path / "s", toy_inputs(), {})
    store.features(["n_tss_between"])
    store.add_features(pd.DataFrame({GENE: ["ENSG1"], "x": [1.0]}), "mine")
    with pytest.warns(UserWarning, match="removing the added tables"):
        store = Store.create(tmp_path / "s", toy_inputs(), {})
    assert list((tmp_path / "s" / "features").iterdir()) == []
    assert "added" not in store.provenance


def test_recorded_params_do_not_replace_the_defaults(tmp_path):
    store = Store.create(tmp_path / "s", toy_inputs(), {})
    near = store.features(["n_tss_between"], {"anchor": "near"})
    again = Store(tmp_path / "s").features(["n_tss_between"])
    assert near["n_tss_between"].tolist() == [2, 1, 1]
    assert again["n_tss_between"].tolist() == [2, 2, 1]
    assert store.provenance["features"]["n_tss_between"]["params"] == {"anchor": "far"}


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


def _add_table(root, i):
    from tests.test_predictors import toy_inputs

    pairs = toy_inputs().pairs
    table = pairs[["chr", "start", "end", GENE]].assign(**{f"score_{i}": float(i)})
    Store(root).add_features(table, f"table_{i}", aggregate="max")


@pytest.mark.filterwarnings("ignore:replacing the added table")
def test_concurrent_add_features_keep_every_table(tmp_path):
    import multiprocessing

    root = tmp_path / "s"
    Store.create(root, toy_inputs(), {})
    n = 8
    with multiprocessing.get_context("fork").Pool(n) as pool:
        pool.starmap(_add_table, [(root, i) for i in range(n)] * 3)
    store = Store(root)
    assert sorted(store.provenance["added"]) == sorted(f"table_{i}" for i in range(n))
    out = store.features([f"score_{i}" for i in range(n)])
    for i in range(n):
        assert out[f"score_{i}"].tolist() == [float(i)] * 3
    assert not list(root.rglob("*.tmp"))
