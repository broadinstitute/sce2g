import gzip

import pandas as pd
import pytest
from click.testing import CliRunner

from abcmodel.cli import main


@pytest.mark.parametrize(
    "command",
    [
        [],
        ["run"],
        ["call-peaks"],
        ["candidates"],
        ["quantify"],
        ["predict"],
        ["filter"],
        ["fit-powerlaw"],
    ],
)
def test_help(command):
    result = CliRunner().invoke(main, [*command, "--help"])
    assert result.exit_code == 0, result.output


def test_candidates_matches_legacy(tmp_path, mini):
    legacy = mini.parent / "legacy" / "mini_dhs"
    peaks = tmp_path / "peaks.narrowPeak"
    peaks.write_bytes(gzip.decompress((legacy / "macs2_peaks.narrowPeak.gz").read_bytes()))
    out = tmp_path / "candidates.bed"
    result = CliRunner().invoke(
        main,
        [
            "candidates",
            "--peaks",
            str(peaks),
            "--signal",
            str(mini / "dhs.bam"),
            "--include",
            str(mini / "tss.bed"),
            "-o",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    expected = gzip.decompress((legacy / "candidateRegions.bed.gz").read_bytes()).decode()
    assert sorted(out.read_text().splitlines()) == sorted(expected.splitlines())


@pytest.mark.slow
def test_step_commands_chain(tmp_path, mini):
    run = CliRunner().invoke
    assert (
        run(main, ["call-peaks", str(mini / "dhs.bam"), "-o", str(tmp_path / "peaks")]).exit_code
        == 0
    )
    cand = tmp_path / "candidates.bed"
    result = run(
        main,
        [
            "candidates",
            "--peaks",
            str(tmp_path / "peaks" / "macs2_peaks.narrowPeak"),
            "--signal",
            str(mini / "dhs.bam"),
            "--include",
            str(mini / "tss.bed"),
            "-o",
            str(cand),
        ],
    )
    assert result.exit_code == 0, result.output
    result = run(
        main,
        [
            "quantify",
            "--regions",
            str(cand),
            "--dhs",
            str(mini / "dhs.bam"),
            "--h3k27ac",
            str(mini / "h3k27ac.bam"),
            "--genes",
            str(mini / "genes.bed"),
            "-o",
            str(tmp_path / "nb"),
        ],
    )
    assert result.exit_code == 0, result.output
    result = run(
        main,
        [
            "predict",
            "--enhancers",
            str(tmp_path / "nb" / "EnhancerList.txt"),
            "--genes",
            str(tmp_path / "nb" / "GeneList.txt"),
            "--accessibility",
            "DHS",
            "-o",
            str(tmp_path / "pred"),
        ],
    )
    assert result.exit_code == 0, result.output
    for name, expressed in [
        ("EnhancerPredictionsAllPutative.tsv.gz", True),
        ("EnhancerPredictionsAllPutativeNonExpressedGenes.tsv.gz", False),
    ]:
        pred = pd.read_csv(tmp_path / "pred" / name, sep="\t")
        assert (pred["TargetGeneIsExpressed"] == expressed).all()
    parquet = tmp_path / "pred.parquet"
    pd.read_csv(tmp_path / "pred" / "EnhancerPredictionsAllPutative.tsv.gz", sep="\t").to_parquet(
        parquet
    )
    out = tmp_path / "hits.tsv"
    result = run(
        main,
        [
            "filter",
            str(parquet),
            "--threshold",
            "0.017",
            "-o",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert len(out.read_text().splitlines()) > 10


def test_quantify_without_reference_directory(tmp_path, mini, ref, monkeypatch):
    legacy = mini.parent / "legacy" / "mini_dhs"
    cand = tmp_path / "candidates.bed"
    cand.write_bytes(gzip.decompress((legacy / "candidateRegions.bed.gz").read_bytes()))
    ubiquitous = tmp_path / "ubiquitous.txt"
    ubiquitous.write_text("gene\nNOT_A_GENE\n")
    options = [
        *("--regions", cand, "--dhs", mini / "dhs.bam", "--genes", mini / "genes.bed"),
        *("--chrom-sizes", ref.chrom_sizes, "--qnorm", ref.qnorm),
        *("--ubiquitous-genes", ubiquitous, "-o", tmp_path / "out"),
    ]
    monkeypatch.setenv("ABCMODEL_DATA", str(tmp_path / "empty"))
    result = CliRunner().invoke(main, ["quantify", *map(str, options)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / "GeneList.txt").exists()
