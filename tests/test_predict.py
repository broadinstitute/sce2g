from pathlib import Path

import pandas as pd
import pytest

from sce2g import predict, reference

MINI = Path(__file__).parent / "abc" / "data" / "mini"


@pytest.mark.parametrize(
    "classes",
    [
        pd.DataFrame({"gene_name": ["A"], "gene_is_ubiquitous_uniform": [True]}),
        pd.DataFrame({"gene_id": ["ENSG1", "ENSG1"], "gene_is_ubiquitous_uniform": [True, False]}),
    ],
)
def test_gene_classes_need_one_row_per_gene_id(classes):
    with pytest.raises(ValueError, match="one row per gene_id"):
        predict.cluster(
            "unused.tsv.gz",
            genes=pd.DataFrame(),
            tss=pd.DataFrame(),
            gene_classes=classes,
            chrom_sizes={"chr1": 1000},
        )


def test_split_summits_refuse_rank_qnorm():
    from sce2g import elements

    with pytest.raises(ValueError, match="split_summits needs"):
        elements.abc(None, name="c", genes=None, tss=None, chrom_sizes={}, split_summits=True)
    with pytest.raises(ValueError, match="split_summits needs"):  # before reading any file
        predict.cluster("missing.tsv.gz", models=["missing"], split_summits=True)


def test_cluster_abc_options(tmp_path):
    from sce2g.abc import _intervals, io
    from sce2g.store import Store

    sizes_file = reference.data_dir() / "hg38" / "chrom_sizes.tsv"
    if not sizes_file.exists():
        pytest.skip(f"reference file {sizes_file} not found")
    inputs = {
        "fragments": MINI / "inputs" / "fragments.tsv.gz",
        "models": ["scATAC_powerlaw_v3"],
        "peaks": io.read_narrowpeak(MINI / "legacy" / "mini_atac" / "macs2_peaks.narrowPeak.gz"),
        "genes": io.read_genes(MINI / "inputs" / "genes.bed"),
        "tss": io.read_bed(MINI / "inputs" / "tss.bed"),
        "chrom_sizes": io.read_chrom_sizes(sizes_file),
    }
    base = predict.cluster(**inputs)
    options = {
        "split_summits": True,
        "qnorm_method": "quantile",
        "accessibility_measure": "density",
    }
    split = predict.cluster(**inputs, store=tmp_path / "c", **options)
    pd.testing.assert_frame_equal(_intervals.merge(split.abc.regions), base.abc.regions)
    assert len(split.abc.regions) > len(base.abc.regions)
    elements = split.abc.enhancers
    assert elements["element_atac_reads"].sum() <= base.abc.enhancers["element_atac_reads"].sum()
    assert (elements["element_atac_density"] > 0).mean() > 0.9
    assert Store(tmp_path / "c").provenance["source"]["abc"] == options
    assert len(split.predictions["scATAC_powerlaw_v3"]) > len(
        base.predictions["scATAC_powerlaw_v3"]
    )
