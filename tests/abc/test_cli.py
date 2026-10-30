import gzip

import pandas as pd
import pytest
from click.testing import CliRunner

from sce2g.abc.cli import main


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
            "--elements",
            str(tmp_path / "nb" / "elements.parquet"),
            "--genes",
            str(tmp_path / "nb" / "genes.parquet"),
            "--accessibility",
            "DHS",
            "-o",
            str(tmp_path / "pred"),
        ],
    )
    assert result.exit_code == 0, result.output
    parquet = tmp_path / "pred" / "pairs.parquet"
    assert pd.read_parquet(parquet)["gene_is_expressed"].any()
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
    monkeypatch.setenv("SCE2G_DATA", str(tmp_path / "empty"))
    result = CliRunner().invoke(main, ["quantify", *map(str, options)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / "genes.parquet").exists()


def test_candidates_split_summits(tmp_path, mini):
    from sce2g.abc import _intervals, io

    legacy = mini.parent / "legacy" / "mini_dhs"
    peaks = tmp_path / "peaks.narrowPeak"
    peaks.write_bytes(gzip.decompress((legacy / "macs2_peaks.narrowPeak.gz").read_bytes()))
    out = tmp_path / "split.bed"
    options = [
        *("--peaks", peaks, "--signal", mini / "dhs.bam", "--include", mini / "tss.bed"),
        *("--split-summits", "-o", out),
    ]
    result = CliRunner().invoke(main, ["candidates", *map(str, options)])
    assert result.exit_code == 0, result.output
    split = io.read_bed(out, ["chr", "start", "end"])
    whole = io.read_bed(legacy / "candidateRegions.bed.gz", ["chr", "start", "end"])
    assert len(split) > len(whole)
    pd.testing.assert_frame_equal(_intervals.merge(split), whole, check_dtype=False)
    options = [
        *("--regions", out, "--dhs", mini / "dhs.bam", "--genes", mini / "genes.bed"),
        *("-o", tmp_path / "quantified"),
    ]
    result = CliRunner().invoke(main, ["quantify", *map(str, options)])
    assert "qnorm_method='quantile'" in str(result.exception)  # book-ended: no rank qnorm
    options += ["--qnorm-method", "quantile"]
    result = CliRunner().invoke(main, ["quantify", *map(str, options)])
    assert result.exit_code == 0, result.output


def test_quantify_qnorm_method(tmp_path, mini, ref):
    from sce2g.abc import activity

    legacy = mini.parent / "legacy" / "mini_dhs"
    cand = tmp_path / "candidates.bed"
    cand.write_bytes(gzip.decompress((legacy / "candidateRegions.bed.gz").read_bytes()))
    for method in ("rank", "quantile"):
        options = [
            *("--regions", cand, "--dhs", mini / "dhs.bam", "--genes", mini / "genes.bed"),
            *("--qnorm-method", method, "-o", tmp_path / method),
        ]
        result = CliRunner().invoke(main, ["quantify", *map(str, options)])
        assert result.exit_code == 0, result.output
    rank = pd.read_parquet(tmp_path / "rank" / "elements.parquet")
    quantile = pd.read_parquet(tmp_path / "quantile" / "elements.parquet")
    expected = activity.normalize(rank, ref.qnorm, method="quantile")["element_dhs_normalized"]
    pd.testing.assert_series_equal(quantile["element_dhs_normalized"], expected)
    assert not quantile["element_dhs_normalized"].equals(rank["element_dhs_normalized"])
