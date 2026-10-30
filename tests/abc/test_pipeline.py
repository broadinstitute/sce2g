import gzip
from unittest import mock

import pandas as pd
import pytest

from sce2g.abc import activity, io, pipeline, score
from sce2g.store import Store
from tests.abc.golden import legacy as golden
from tests.abc.golden.compare import read_text

HEADER = "sample\tdhs\tatac\th3k27ac\thic\thic_resolution\ttss\tgenes\n"


def table(tmp_path, *rows):
    path = tmp_path / "biosamples.tsv"
    path.write_text(HEADER + "".join("\t".join(r) + "\n" for r in rows))
    return path


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (("s", "a.bam", "b.tagAlign.gz", "", "", "", "", ""), "exactly one"),
        (("s", "a.bam", "", "", "x.hic", "10000", "", ""), "5 kb"),
    ],
)
def test_biosample_validation(tmp_path, row, message):
    with pytest.raises(ValueError, match=message):
        pipeline.read_biosamples(table(tmp_path, row))


def test_sample_table_paths_and_unknown_columns(tmp_path):
    samples = pipeline.read_biosamples(
        table(tmp_path, ("s", "a.bam,b.bam", "", "k.bam", "", "", "", ""))
    )
    assert samples[0].signal == {
        "DHS": [str(tmp_path / "a.bam"), str(tmp_path / "b.bam")],
        "H3K27ac": [str(tmp_path / "k.bam")],
    }
    (tmp_path / "bad.tsv").write_text("sample\tDHS\ns\ta.bam\n")
    with pytest.raises(ValueError, match="unknown columns"):
        pipeline.read_biosamples(tmp_path / "bad.tsv")


def test_threshold_selection(tmp_path, ref):
    samples = pipeline.read_biosamples(
        table(
            tmp_path,
            ("dhs", "a.bam", "", "k.bam", "", "", "", ""),
            ("hic", "a.bam", "", "", "x.hic", "5000", "", ""),
        )
    )
    config = pipeline.Config(biosamples=samples)
    assert config.threshold_for(samples[0]) == 0.017
    assert config.threshold_for(samples[1]) == 0.024
    config.threshold = 0.0
    assert config.threshold_for(samples[0]) == 0.0


def test_load_config(tmp_path, ref):
    table(tmp_path, ("s", "a.bam", "", "", "", "", "", ""))
    path = tmp_path / "config.yaml"
    path.write_text(
        "samples: biosamples.tsv\nresults_dir: out\npeaks:\n  n_strongest: 1000\n"
        "contact:\n  scale_hic_using_powerlaw: false\nactivity:\n  qnorm_method: quantile\n"
    )
    config = pipeline.load_config(path)
    assert config.n_strongest_peaks == 1000
    assert config.qnorm_method == "quantile"
    assert config.scale_hic_using_powerlaw is False
    assert config.results_dir == str(tmp_path / "out")
    assert config.chrom_sizes.endswith("chrom_sizes.tsv")
    path.write_text("samples: biosamples.tsv\npeaks:\n  nStrongestPeaks: 1000\n")
    with pytest.raises(ValueError, match=r"peaks\.nStrongestPeaks"):
        pipeline.load_config(path)
    for value in ("median", "null"):
        path.write_text(f"samples: biosamples.tsv\nactivity:\n  qnorm_method: {value}\n")
        with pytest.raises(ValueError, match=r"activity\.qnorm_method must be one of"):
            pipeline.load_config(path)


def test_convert_legacy_config(tmp_path, ref):
    from sce2g import legacy

    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    (legacy_dir / "samples.tsv").write_text(
        "biosample\tDHS\tH3K27ac\tdefault_accessibility_feature\tHiC_file\tHiC_type\n"
        "x\ta.bam\tk.bam\tDHS\t\t\n"
    )
    (legacy_dir / "config.yaml").write_text(
        "biosamplesTable: samples.tsv\nresults_dir: out\n"
        "ref:\n  regions_blocklist: excluded.bed\n"
        "params_candidate:\n  nStrongestPeaks: 1000\n"
        "params_predict:\n  flags: ''\n"
        "params_filter_predictions:\n  score_column: ABC.Score\n  threshold: 0.03\n"
    )
    out = legacy.convert_config(legacy_dir / "config.yaml", tmp_path / "new" / "config.yaml")
    config = pipeline.load_config(out)
    assert config.exclusion_list == str(legacy_dir / "excluded.bed")
    assert config.n_strongest_peaks == 1000
    assert config.scale_hic_using_powerlaw is False
    assert (config.score_column, config.threshold) == ("abc_score", 0.03)
    assert config.results_dir == str(legacy_dir / "out")
    assert config.biosamples[0].signal["H3K27ac"] == [str(legacy_dir / "k.bam")]


def _legacy_peaks_config(tmp_path, mini, **kwargs):
    legacy = mini.parent / "legacy" / "mini_dhs"
    peaks = tmp_path / "legacy.narrowPeak"
    peaks.write_bytes(gzip.decompress((legacy / "macs2_peaks.narrowPeak.gz").read_bytes()))
    path = tmp_path / "biosamples.tsv"
    row = {
        "sample": "mini_dhs",
        "dhs": mini / "dhs.bam",
        "h3k27ac": mini / "h3k27ac.bam",
        "tss": mini / "tss.bed",
        "genes": mini / "genes.bed",
        "peaks": peaks,
    }
    pd.DataFrame([row]).to_csv(path, sep="\t", index=False)
    return pipeline.Config(
        biosamples=pipeline.read_biosamples(path), results_dir=str(tmp_path / "results"), **kwargs
    )


def test_qnorm_method_reaches_enhancers(tmp_path, mini, monkeypatch):
    config = _legacy_peaks_config(tmp_path, mini, qnorm_method="quantile")
    run = pipeline.Run(config, config.biosamples[0])
    seen = {}

    def enhancers(*args, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(activity, "enhancers", enhancers)
    run.root.mkdir(parents=True)
    run.step_peaks()
    with pytest.raises(RuntimeError, match="stop"):
        run.step_elements()
    assert seen["qnorm_method"] == "quantile"


def test_run_mini_from_legacy_peaks(tmp_path, mini):
    legacy = mini.parent / "legacy" / "mini_dhs"
    config = _legacy_peaks_config(tmp_path, mini)
    run = pipeline.Run(config, config.biosamples[0])
    with (  # legacy scores for elements without reads, compared below
        mock.patch.object(activity, "_zero_without_signal", golden.legacy_zero_without_signal),
        mock.patch.object(score, "scores", golden.legacy_scores),
    ):
        run.run()
    for name in ("peaks.narrowPeak.gz", "elements.parquet", "genes.parquet", "tss.parquet",
                 "links/abc.tsv.gz", "links/abc.bedpe.gz", "qc.tsv.gz", "provenance.json"):  # fmt: skip
        assert run.file(name).exists()
    store = Store(run.root)  # the results folder is a feature store
    assert store.features(["n_tss_between"])["n_tss_between"].notna().all()
    assert store.provenance["threshold"] == run.threshold
    new = pd.read_parquet(run.file("pairs.parquet"))
    new = new[new["gene_is_expressed"]]
    old = read_text(legacy / "EnhancerPredictionsAllPutative.tsv.gz").to_pandas()
    keys = ["chr", "start", "end", "gene_name"]
    old = old.rename(columns={"TargetGene": "gene_name", "ABC.Score": "abc_score"})
    merged = new.merge(old[[*keys, "abc_score"]].astype({"start": int, "end": int}), on=keys)
    assert len(merged) == len(old)
    assert (merged["abc_score_x"].map("{:.6f}".format) == merged["abc_score_y"]).all()


def test_bed_peaks(tmp_path, mini):
    legacy = mini.parent / "legacy" / "mini_dhs" / "macs2_peaks.narrowPeak.gz"
    peaks = tmp_path / "peaks.bed"
    io.write_bed(io.read_narrowpeak(legacy)[io.BED3], peaks)
    path = tmp_path / "biosamples.tsv"
    row = {
        "sample": "bed",
        "dhs": mini / "dhs.bam",
        "tss": mini / "tss.bed",
        "genes": mini / "genes.bed",
        "peaks": peaks,
    }
    pd.DataFrame([row]).to_csv(path, sep="\t", index=False)
    config = pipeline.Config(
        biosamples=pipeline.read_biosamples(path), results_dir=str(tmp_path / "results")
    )
    run = pipeline.Run(config, config.biosamples[0])
    run.run(["peaks", "elements"])
    assert len(run.table("elements")) > 0


def test_steps_resume_from_files(tmp_path, mini):
    config = _legacy_peaks_config(tmp_path, mini)
    first = pipeline.Run(config, config.biosamples[0])
    first.run(["peaks", "elements", "pairs", "links"])
    expected = pd.read_csv(first.file("links/abc.tsv.gz"), sep="\t")
    first.file("links/abc.tsv.gz").unlink()
    provenance = first.file("provenance.json").read_text()
    second = pipeline.Run(config, config.biosamples[0])
    second.run(["links"])
    pd.testing.assert_frame_equal(pd.read_csv(second.file("links/abc.tsv.gz"), sep="\t"), expected)
    config.threshold = 0.5
    pipeline.Run(config, config.biosamples[0]).run(["links"])  # nothing to do
    assert first.file("provenance.json").read_text() == provenance
    with pytest.raises(ValueError, match="unknown steps"):
        pipeline.Run(config, config.biosamples[0]).run(["predictions"])


@pytest.mark.slow
def test_run_from_fragments(tmp_path, mini, monkeypatch):
    from sce2g.abc import signal

    reads = []
    read = signal.Fragments.read
    monkeypatch.setattr(signal.Fragments, "read", lambda *a, **k: reads.append(a) or read(*a, **k))
    path = tmp_path / "biosamples.tsv"
    row = {
        "sample": "frag",
        "atac": mini / "fragments.tsv.gz",
        "tss": mini / "tss.bed",
        "genes": mini / "genes.bed",
    }
    pd.DataFrame([row]).to_csv(path, sep="\t", index=False)
    config = pipeline.Config(
        biosamples=pipeline.read_biosamples(path), results_dir=str(tmp_path / "results")
    )
    run = pipeline.Run(config, config.biosamples[0])
    run.run()
    assert len(run.table("links")) > 0
    assert len(reads) == 1


def test_unused_reference_files_are_not_required(tmp_path, monkeypatch):
    monkeypatch.setenv("SCE2G_DATA", str(tmp_path))
    given = {k: k for k in ("chrom_sizes", "exclusion_list", "genes", "tss", "ubiquitous_genes")}
    config = pipeline.Config(biosamples=[], use_qnorm=False, threshold=0.02, **given)
    assert config.qnorm is None
    assert config.thresholds is None
    with pytest.raises(FileNotFoundError, match="qnorm"):
        pipeline.Config(biosamples=[], threshold=0.02, **given)
    with pytest.raises(FileNotFoundError, match="abc_thresholds"):
        pipeline.Config(biosamples=[], use_qnorm=False, **given)


def test_cli_runs_every_step_by_default(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from sce2g.abc import cli

    seen = {}
    monkeypatch.setattr(
        pipeline, "load_config", lambda path: pipeline.Config.__new__(pipeline.Config)
    )
    monkeypatch.setattr(
        pipeline, "run", lambda config, names, steps, force: seen.update(steps=steps)
    )
    config = tmp_path / "config.yaml"
    config.touch()
    assert CliRunner().invoke(cli.main, ["run", "-c", str(config)]).exit_code == 0
    assert list(seen["steps"]) == list(pipeline.STEPS)
    result = CliRunner().invoke(cli.main, ["run", "-c", str(config), "--steps", "pairs,links"])
    assert result.exit_code == 0
    assert seen["steps"] == ["pairs", "links"]
    result = CliRunner().invoke(cli.main, ["run", "-c", str(config), "--steps", "filter"])
    assert "unknown steps: filter" in result.output


def test_gene_types_and_biosample_names(tmp_path, mini, monkeypatch):
    (tmp_path / "samples.tsv").write_text(f"sample\tdhs\na\t{mini / 'dhs.bam'}\n")
    (tmp_path / "config.yaml").write_text(
        "samples: samples.tsv\nreference: {gencode: 44, gene_types: protein_coding}\n"
        "links: {threshold: 0.02}\n"
    )
    config = pipeline.load_config(tmp_path / "config.yaml")
    assert config.gene_types == ("protein_coding",)
    ran = []
    monkeypatch.setattr(pipeline.Run, "run", lambda self, steps: ran.append(self.sample.name))
    with pytest.raises(KeyError, match="typo"):
        pipeline.run(config, ["a", "typo"])
    assert ran == []
