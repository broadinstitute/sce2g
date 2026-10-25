import numpy as np
import pandas as pd
import pytest

from sce2g import predictors
from sce2g.features import GENE


def toy_inputs():
    pairs = pd.DataFrame(
        {
            "chr": "chr1",
            "start": [100, 1000, 5000],
            "end": [600, 1500, 5500],
            "name": ["e1", "e2", "e3"],
            "TargetGene": "G",
            GENE: "ENSG1",
            "TargetGeneTSS": 3000,
            "distance": [2650.0, 1750.0, 2250.0],
            "activity_base": [1.0, 2.0, 3.0],
            "ABC.Score": [0.2, 0.3, 0.5],
            "ABC.Score.Numerator": [1.0, 1.5, 2.5],
            "normalized_atac_prom": 4.0,
        }
    )
    tss = pd.DataFrame({"chr": ["chr1", "chr1"], "start": [2750, 1200], "end": [3250, 1300]})
    classes = pd.DataFrame({GENE: ["ENSG1"], "is_ubiquitous_uniform": [True]})
    return predictors.Inputs(
        pairs, elements=pairs[["chr", "start", "end", "name"]], tss=tss,
        chrom_sizes={"chr1": 100_000}, gene_classes=classes,
    )  # fmt: skip


@pytest.mark.parametrize("module", predictors.MODULES, ids=lambda m: m.__name__.split(".")[-1])
def test_predictor_contract(module):
    assert module.COLUMNS
    assert set(module.AGGREGATE) == set(module.COLUMNS)
    assert set(module.FILL) == set(module.COLUMNS)
    assert set(module.AGGREGATE.values()) <= {"max", "mean", "sum", "min"}
    assert isinstance(module.VERSION, int)
    assert set(module.NEEDS) <= {"pairs", "elements", "tss", "chrom_sizes", "gene_classes", "arc"}
    out = module.compute(toy_inputs(), **module.PARAMS)
    assert len(out) == 3
    assert set(out.columns) <= set(module.COLUMNS)


def test_registry_columns_are_unique():
    columns = [c for m in predictors.MODULES for c in m.COLUMNS]
    assert len(columns) == len(set(columns))


def test_compute_selects_columns_and_params():
    inputs = toy_inputs()
    out = predictors.compute(inputs, ["numTSSEnhGene", "ABC.Denominator", "is_ubiquitous_uniform"])
    assert list(out.columns) == ["numTSSEnhGene", "ABC.Denominator", "is_ubiquitous_uniform"]
    np.testing.assert_allclose(out["ABC.Denominator"], [0.2, 0.2, 0.2])  # legacy: score / numerator
    far = predictors.compute(inputs, ["numTSSEnhGene"], {"anchor": "far"})
    assert far["numTSSEnhGene"].tolist() == [2, 2, 1]
    assert out["numTSSEnhGene"].tolist() == [2, 2, 1]


def test_unknown_column_is_explained():
    with pytest.raises(ValueError, match="no predictor computes"):
        predictors.compute(toy_inputs(), ["not_a_feature"])


def test_rna_predictors_without_rna_return_nothing():
    out = predictors.compute(toy_inputs(), ["Kendall", "RnaPseudobulkTPM"])
    assert list(out.columns) == []


def test_template_follows_the_contract():
    from sce2g.predictors import _template

    test_predictor_contract(_template)
    assert _template not in predictors.MODULES
