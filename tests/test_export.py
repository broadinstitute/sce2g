import numpy as np
import pandas as pd
import pytest

from sce2g import export, model, outputs
from sce2g.store import Store
from tests.test_predictors import toy_inputs


def toy_model():
    table = pd.DataFrame(
        {
            "feature": ["n_tss_between", "abc_score"],
            "input": ["n_tss_between", "abc_score"],
            "second_input": np.nan,
            "aggregate": ["max", "sum"],
            "fill": [0, 0],
            "label": ["a", "b"],
        }
    )
    ref = pd.DataFrame({"quantile": [0.0, 1.0], "reference_score": [0.0, 1.0]})
    return model.Model("toy", table, np.array([0.5, 1.0]), -1.0, 0.01, 0.5, 0, {}, ref)


@pytest.fixture
def results(tmp_path):
    inputs = toy_inputs()
    inputs.elements = inputs.elements.assign(element_class="genic")
    inputs.genes = pd.DataFrame(
        {"chr": "chr1", "start": [2000], "end": [4000], "gene_name": "G", "strand": "+",
         "gene_id": "ENSG1"}
    )  # fmt: skip
    Store.create(tmp_path, inputs, {})
    return tmp_path


def test_predictions_match_scoring_the_store(results):
    m = toy_model()
    got = export.table(results, "predictions", model=m)
    want = model.predict(Store(results).table(m.feature_table), m)
    pd.testing.assert_frame_equal(got, want)
    assert {"e2g_score", "e2g_score_qnorm"} <= set(got.columns)


def test_bed_tables(results):
    assert export.table(results, "elements-bed").columns.tolist() == [
        "chr", "start", "end", "element_id"
    ]  # fmt: skip
    genes = export.table(results, "genes-bed")
    assert genes.columns.tolist() == ["chr", "start", "end", "gene_name", "score", "strand"]


def test_missing_arguments_and_unknown_tables(results):
    with pytest.raises(ValueError, match="needs a model"):
        export.table(results, "predictions")
    with pytest.raises(ValueError, match="needs a threshold"):
        export.table(results, "gene-stats")
    with pytest.raises(ValueError, match="unknown table"):
        export.table(results, "everything")


def test_bed_peaks_are_written_as_narrowpeak(tmp_path):
    peaks = pd.DataFrame({"chr": ["chr1"], "start": [100], "end": [600], "summit": [250]})
    outputs.write_peaks(peaks, tmp_path)
    back = pd.read_csv(tmp_path / "peaks.narrowPeak.gz", sep="\t", header=None)
    assert back.iloc[0].tolist() == ["chr1", 100, 600, ".", 0, ".", -1, -1, -1, 250]
