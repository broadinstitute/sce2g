"""Per-cluster runs from the legacy config and cluster table, with the legacy results layout."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from abcmodel import io as abc_io

from sce2g import io, model, predict, qc

log = logging.getLogger(__name__)


@dataclass
class Config:
    """Run settings; ``None`` reference paths use the packaged files."""

    clusters: list[io.ClusterSpec]
    results_dir: Path = Path("results")
    igv_dir: Path | None = None
    rna_filtered: bool = True
    max_cells: int = 20_000
    threads: int | None = None
    gtf: Path | None = None
    genes: Path | None = None
    tss: Path | None = None
    score_column: str = "E2G.Score.qnorm"
    models: Sequence[str] = field(default_factory=lambda: list(predict.DEFAULT_MODELS))


def load_config(path: io.PathLike, root: io.PathLike | None = None) -> Config:
    """Read a legacy scE2G ``config.yaml``; relative paths are taken from ``root``.

    ``root`` defaults to the config file's folder. Reference files that do not exist fall back to
    the packaged ones.
    """
    import yaml

    root = Path(root) if root is not None else Path(path).parent
    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    def file(key: str) -> Path | None:
        value = raw.get(key)
        if not value:
            return None
        resolved = root / value
        if not resolved.exists():
            log.warning("%s %s not found; using the packaged file", key, resolved)
            return None
        return resolved

    return Config(
        clusters=io.read_clusters(root / raw["cell_clusters"], root),
        results_dir=root / raw.get("results_dir", "results"),
        igv_dir=root / raw["IGV_dir"]
        if raw.get("make_IGV_tracks") and raw.get("IGV_dir")
        else None,
        rna_filtered=bool(raw.get("RNA_matrix_filtered", True)),
        max_cells=int(raw.get("max_cell_count", 20_000)),
        threads=raw.get("threads"),
        gtf=file("gene_annotations"),
        genes=file("genes"),
        tss=file("gene_TSS500"),
        score_column=raw.get("final_score_col", "E2G.Score.qnorm"),
    )


def run(
    config: Config, clusters: Sequence[str] | None = None, *, force: bool = False
) -> list[Path]:
    """Run the selected clusters (default: all); returns their result folders."""
    selected = [c for c in config.clusters if clusters is None or c.name in clusters]
    missing = set(clusters or ()) - {c.name for c in selected}
    if missing:
        raise KeyError(f"clusters not in the cluster table: {', '.join(sorted(missing))}")
    return [run_cluster(config, spec, force=force) for spec in selected]


def run_cluster(config: Config, spec: io.ClusterSpec, *, force: bool = False) -> Path:
    """Predictions and summaries of one cluster under ``results_dir/<cluster>``."""
    root = config.results_dir / spec.name
    models = [model.Model.load(m) for m in (spec.models or config.models)]
    done = [root / m.name / "scE2G_predictions.tsv.gz" for m in models]
    if not force and all(p.exists() for p in done):
        log.info("%s: outputs exist, skipping", spec.name)
        return root
    hic = None
    if spec.hic is not None:
        from abcmodel import contact

        hic = contact.HiC(str(spec.hic), resolution=spec.hic_resolution or 5000)
    log.info("%s: predicting", spec.name)
    start = time.perf_counter()
    result = predict.cluster(
        spec.fragments,
        rna_counts=spec.rna,
        name=spec.name,
        models=models,
        genes=abc_io.read_genes(spec.genes or config.genes)
        if (spec.genes or config.genes)
        else None,
        tss=abc_io.read_bed(spec.tss or config.tss) if (spec.tss or config.tss) else None,
        gtf=config.gtf,
        max_cells=config.max_cells,
        rna_cells_only=config.rna_filtered,
        hic=hic,
        threads=config.threads,
    )
    log.info("%s: predicted in %.1f s", spec.name, time.perf_counter() - start)
    start = time.perf_counter()
    write(result, root, config, spec.name, models)
    log.info("%s: written in %.1f s", spec.name, time.perf_counter() - start)
    return root


def write(
    result: predict.Result, root: Path, config: Config, name: str, models: Sequence[model.Model]
) -> None:
    """Write a cluster's results in the legacy layout."""
    threads = config.threads
    abc = result.abc
    (root / "Peaks").mkdir(parents=True, exist_ok=True)
    abc_io.write_bed(abc.peaks, root / "Peaks" / "macs2_peaks.narrowPeak.sorted")
    abc_io.write_bed(
        abc.regions, root / "Peaks" / "macs2_peaks.narrowPeak.sorted.candidateRegions.bed"
    )
    (root / "Neighborhoods").mkdir(exist_ok=True)
    abc_io.write_table(abc.enhancers, root / "Neighborhoods" / "EnhancerList.txt", threads=threads)
    abc_io.write_table(abc.genes, root / "Neighborhoods" / "GeneList.txt", threads=threads)
    expressed = abc.pred["TargetGeneIsExpressed"].astype(bool).to_numpy()
    (root / "Predictions").mkdir(exist_ok=True)
    abc_io.write_tables(
        abc.pred,
        {
            root / "Predictions" / "EnhancerPredictionsAllPutative.tsv.gz": expressed,
            root
            / "Predictions"
            / "EnhancerPredictionsAllPutativeNonExpressedGenes.tsv.gz": ~expressed,
        },
        na_rep="NaN",
        threads=threads,
    )
    (root / "fragment_count.txt").write_text(f"{result.fragment_count}\n")
    expression = None
    if result.kendall is not None:
        (root / "cell_count.txt").write_text(f"{len(result.cells)}\n")
        (root / "umi_count.txt").write_text(f"{result.umi_count}\n")
        io.write_table(result.kendall, root / "Kendall" / "Pairs.Kendall.tsv.gz", threads=threads)
        expression = qc.expression_metrics(result.gene_expression)
        io.write_table(
            expression, root / "Kendall" / "gene_expression_metrics.tsv.gz", threads=threads
        )
        io.write_table(
            result.arc, root / "ARC" / "EnhancerPredictionsAllPutative_ARC.tsv.gz", threads=threads
        )
    io.write_table(result.features, root / "genomewide_features.tsv.gz", threads=threads)
    for m in models:
        if m.name not in result.predictions:
            continue
        model_name, pred = m.name, result.predictions[m.name]
        out = root / model_name
        label = f"scE2G_predictions_threshold{m.score_threshold!r}"
        hits = result.thresholded[model_name]
        io.write_table(pred, out / "scE2G_predictions.tsv.gz", threads=threads)
        io.write_table(hits, out / f"{label}.tsv.gz", threads=threads)
        stats = qc.stats(
            pred, hits, score_column=config.score_column, cluster=name, model_name=model_name,
            fragment_count=result.fragment_count, cell_count=len(result.cells),
            umi_count=result.umi_count,
        )  # fmt: skip
        io.write_table(stats, out / f"{label}_stats.tsv")
        genes = qc.gene_list(
            abc.genes, pred, name, expression=expression, tpm_threshold=m.tpm_threshold
        )
        io.write_table(genes, out / "scE2G_gene_list.tsv.gz", threads=threads)
        io.write_table(qc.element_list(abc.enhancers, pred), out / "scE2G_element_list.tsv.gz")
        if config.igv_dir is not None:
            bedpe = model.to_bedpe(hits, config.score_column)
            path = config.igv_dir / name / model_name / f"{label}.bedpe"
            path.parent.mkdir(parents=True, exist_ok=True)
            abc_io.write_bed(bedpe, path)
