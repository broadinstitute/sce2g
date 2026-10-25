import gzip

import pandas as pd
import pytest

from sce2g.abc import io, pipeline
from tests.abc.golden.compare import read_text

HEADER = "biosample\tDHS\tATAC\tH3K27ac\tdefault_accessibility_feature\tHiC_file\tHiC_type\tHiC_resolution\talt_TSS\talt_genes\n"


def table(tmp_path, *rows):
    path = tmp_path / "biosamples.tsv"
    path.write_text(HEADER + "".join("\t".join(r) + "\n" for r in rows))
    return path


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (("s", "a.bam", "b.tagAlign.gz", "", "DHS", "", "", "", "", ""), "exactly one"),
        (("s", "a.bam", "", "", "ATAC", "", "", "", "", ""), "does not match"),
        (("s", "a.bam", "", "", "DHS", "x/", "juicebox", "5000", "", ""), "only HiC_type"),
        (("s", "a.bam", "", "", "DHS", "x.hic", "hic", "10000", "", ""), "5 kb"),
    ],
)
def test_biosample_validation(tmp_path, row, message):
    with pytest.raises(ValueError, match=message):
        pipeline.read_biosamples(table(tmp_path, row))


def test_threshold_selection(tmp_path, ref):
    samples = pipeline.read_biosamples(
        table(
            tmp_path,
            ("dhs", "a.bam", "", "k.bam", "DHS", "", "", "", "", ""),
            ("hic", "a.bam", "", "", "DHS", "x.hic", "hic", "5000", "", ""),
        )
    )
    config = pipeline.Config(biosamples=samples)
    assert config.threshold_for(samples[0]) == 0.017
    assert config.threshold_for(samples[1]) == 0.024
    config.threshold = 0.0
    assert config.threshold_for(samples[0]) == 0.0
    assert config.prediction_label(0.017) == "threshold0.017_self_promoter"


def test_load_legacy_config(tmp_path, ref):
    samples = table(tmp_path, ("s", "a.bam", "", "", "DHS", "", "", "", "", ""))
    path = tmp_path / "config.yaml"
    path.write_text(
        f"biosamplesTable: {samples}\nresults_dir: out\nparams_candidate:\n  nStrongestPeaks: 1000\n"
        "params_predict:\n  flags: ''\n"
    )
    config = pipeline.load_config(path)
    assert config.n_strongest_peaks == 1000
    assert config.scale_hic_using_powerlaw is False
    assert config.chrom_sizes.endswith("chrom_sizes.tsv")


def _legacy_peaks_config(tmp_path, mini, **kwargs):
    legacy = mini.parent / "legacy" / "mini_dhs"
    peaks = tmp_path / "legacy.narrowPeak"
    peaks.write_bytes(gzip.decompress((legacy / "macs2_peaks.narrowPeak.gz").read_bytes()))
    path = tmp_path / "biosamples.tsv"
    row = {
        "biosample": "mini_dhs",
        "DHS": mini / "dhs.bam",
        "H3K27ac": mini / "h3k27ac.bam",
        "default_accessibility_feature": "DHS",
        "alt_TSS": mini / "tss.bed",
        "alt_genes": mini / "genes.bed",
        "peaks": peaks,
    }
    pd.DataFrame([row]).to_csv(path, sep="\t", index=False)
    return pipeline.Config(
        biosamples=pipeline.read_biosamples(path), results_dir=str(tmp_path / "results"), **kwargs
    )


def test_run_mini_from_legacy_peaks(tmp_path, mini):
    legacy = mini.parent / "legacy" / "mini_dhs"
    config = _legacy_peaks_config(tmp_path, mini)
    run = pipeline.Run(config, config.biosamples[0])
    run.run()
    for out in (
        run.candidates_file,
        run.predictions("EnhancerPredictionsFull_threshold0.017_self_promoter.tsv"),
        run.metrics("QCSummary_threshold0.017_self_promoter.tsv"),
    ):
        assert out.exists()
    new = pd.read_csv(run.predictions("EnhancerPredictionsAllPutative.tsv.gz"), sep="\t")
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
        "biosample": "bed",
        "DHS": mini / "dhs.bam",
        "default_accessibility_feature": "DHS",
        "alt_TSS": mini / "tss.bed",
        "alt_genes": mini / "genes.bed",
        "peaks": peaks,
    }
    pd.DataFrame([row]).to_csv(path, sep="\t", index=False)
    config = pipeline.Config(
        biosamples=pipeline.read_biosamples(path), results_dir=str(tmp_path / "results")
    )
    run = pipeline.Run(config, config.biosamples[0])
    run.run(["peaks", "candidates"])
    assert len(io.read_bed(run.candidates_file)) > 0


def test_filter_reads_parquet(tmp_path, mini):
    config = _legacy_peaks_config(tmp_path, mini, parquet=True)
    first = pipeline.Run(config, config.biosamples[0])
    first.run(["peaks", "candidates", "neighborhoods", "predictions", "filter"])
    expected = first.predictions(f"EnhancerPredictionsFull_{first.label}.tsv").read_text()
    for path in first.root.glob("Predictions/*"):
        if path.suffix != ".parquet":
            path.unlink()
    second = pipeline.Run(config, config.biosamples[0])
    second.run(["filter"])
    assert second.predictions(f"EnhancerPredictionsFull_{second.label}.tsv").read_text() == expected


@pytest.mark.slow
def test_run_from_fragments(tmp_path, mini, monkeypatch):
    from sce2g.abc import signal

    reads = []
    read = signal.Fragments.read
    monkeypatch.setattr(signal.Fragments, "read", lambda *a, **k: reads.append(a) or read(*a, **k))
    path = tmp_path / "biosamples.tsv"
    row = {
        "biosample": "frag",
        "ATAC": mini / "fragments.tsv.gz",
        "default_accessibility_feature": "ATAC",
        "alt_TSS": mini / "tss.bed",
        "alt_genes": mini / "genes.bed",
    }
    pd.DataFrame([row]).to_csv(path, sep="\t", index=False)
    config = pipeline.Config(
        biosamples=pipeline.read_biosamples(path), results_dir=str(tmp_path / "results")
    )
    run = pipeline.Run(config, config.biosamples[0])
    run.run()
    full = pd.read_csv(
        run.predictions("EnhancerPredictionsFull_threshold0.013_self_promoter.tsv"), sep="\t"
    )
    assert len(full) > 0
    assert len(reads) == 1


def test_legacy_blocklist_key(tmp_path, ref):
    from sce2g.abc import pipeline

    excluded = tmp_path / "excluded.bed"
    excluded.write_text("chr1\t0\t10\n")
    (tmp_path / "samples.tsv").write_text("biosample\tDHS\nx\ta.bam\n")
    for key in ("regions_blocklist", "regions_exclusion_list"):
        (tmp_path / "config.yaml").write_text(
            f'biosamplesTable: "{tmp_path}/samples.tsv"\nref:\n  {key}: "{excluded}"\n'
        )
        assert pipeline.load_config(tmp_path / "config.yaml").exclusion_list == str(excluded)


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
