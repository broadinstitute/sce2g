import numpy as np
import pandas as pd
import pytest

from sce2g import export, model, outputs
from sce2g.store import Store
from tests.test_predictors import toy_inputs, toy_rna_inputs


def toy_model(tpm_threshold=0.0):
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
    return model.Model("toy", table, np.array([0.5, 1.0]), -1.0, 0.01, 0.5, tpm_threshold, {}, ref)


@pytest.fixture
def results(tmp_path):
    inputs = toy_inputs()
    inputs.pairs = inputs.pairs.assign(
        element_class="genic", gene_is_expressed=True, is_self_promoter=False
    )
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
    want = model.predict(Store(results).table(m.scoring_table), m)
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


def test_predictions_apply_the_tpm_threshold(tmp_path):
    inputs = toy_rna_inputs()
    inputs.genes["rna_tpm"] = 0.5
    Store.create(tmp_path, inputs, {})
    got = export.table(tmp_path, "predictions", model=toy_model(tpm_threshold=1.0))
    assert (got["e2g_score"] > 0).all()
    assert (got["e2g_score_qnorm"] == 0).all()


def test_gene_stats_and_variant_overlap(results):
    stats = export.table(results, "gene-stats", threshold=0.3)
    assert stats[["gene_id", "n_elements", "n_distal_links"]].values.tolist() == [["ENSG1", 3, 1]]
    shrunk = export.table(results, "variant-overlap")
    assert ((shrunk["end"] - shrunk["start"]) == 200).all()


def test_cli_export_and_convert_config(results, tmp_path):
    from click.testing import CliRunner

    from sce2g import cli

    out = tmp_path / "elements.bed.gz"
    result = CliRunner().invoke(cli.main, ["export", str(results), "elements-bed", "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert len(pd.read_csv(out, sep="\t", header=None)) == 3
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    (legacy_dir / "biosamples.tsv").write_text("biosample\tDHS\nK562\tdhs.bam\n")
    (legacy_dir / "config.yaml").write_text("biosamplesTable: biosamples.tsv\n")
    new = tmp_path / "new" / "config.yaml"
    result = CliRunner().invoke(
        cli.main, ["convert-config", str(legacy_dir / "config.yaml"), "-o", str(new)]
    )
    assert result.exit_code == 0, result.output
    samples = pd.read_csv(new.parent / "samples.tsv", sep="\t")
    assert samples.to_dict("records") == [{"sample": "K562", "dhs": str(legacy_dir / "dhs.bam")}]
