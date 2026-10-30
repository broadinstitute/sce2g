"""Per-cluster runs from a config file and sample table."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from sce2g import background, features, io, model, outputs, predict, qc
from sce2g.abc import activity, regions
from sce2g.abc import io as abc_io
from sce2g.features import GENE
from sce2g.store import Store

log = logging.getLogger(__name__)
SIGNIFICANT = 3


@dataclass
class Config:
    """Run settings; ``None`` reference paths use the reference directory."""

    clusters: list[io.ClusterSpec]
    results_dir: Path = Path("results")
    rna_filtered: bool = True
    max_cells: int = 20_000
    threads: int | None = None
    gtf: Path | None = None
    genes: Path | None = None
    tss: Path | None = None
    score_column: str = "e2g_score_qnorm"
    models: Sequence[str] = field(default_factory=lambda: list(predict.DEFAULT_MODELS))
    split_summits: bool = False
    qnorm_method: str | None = "rank"
    accessibility_measure: str = "reads"
    kendall_null: str | None = None
    specificity: bool = False


KEYS = {"samples", "results_dir", "threads", "models", "max_cells", "rna_filtered",
        "score_column", "kendall_null", "specificity", "reference", "abc"}  # fmt: skip
REFERENCE_KEYS = {"genes", "tss", "gtf"}
ABC_KEYS = {"split_summits", "qnorm_method", "accessibility_measure"}
SCORE_COLUMNS = ("e2g_score", "e2g_score_qnorm", "e2g_score_cv", "e2g_score_cv_qnorm")


def load_config(path: io.PathLike) -> Config:
    """Read a ``config.yaml``; relative paths are taken from its folder.

    Keys: ``samples`` (the sample table, see :func:`sce2g.io.read_samples`), and optionally
    ``results_dir``, ``threads``, ``models`` (for samples without their own), ``max_cells``,
    ``rna_filtered``, ``score_column``, ``kendall_null`` and ``specificity`` (see
    :func:`sce2g.predict.cluster`), ``reference`` (``genes``, ``tss``, ``gtf``) and ``abc``
    (``split_summits``, ``qnorm_method``, ``accessibility_measure``; see
    :func:`sce2g.elements.abc`). Legacy scE2G configs are converted with
    ``sce2g convert-config``.
    """
    import yaml

    root = Path(path).parent
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    ref = raw.get("reference") or {}
    abc = raw.get("abc") or {}
    for keys, known in ((raw, KEYS), (ref, REFERENCE_KEYS), (abc, ABC_KEYS)):
        unknown = set(keys) - known
        if unknown:
            raise ValueError(f"{path}: unknown keys {sorted(unknown)}")

    def file(value) -> Path | None:
        return root / value if value else None

    score_column = raw.get("score_column", "e2g_score_qnorm")
    if score_column not in SCORE_COLUMNS:
        raise ValueError(f"{path}: score_column must be one of {', '.join(SCORE_COLUMNS)}")
    split, method = bool(abc.get("split_summits", False)), abc.get("qnorm_method", "rank")
    measure = abc.get("accessibility_measure", "reads")
    if method not in (*activity.QNORM_METHODS, None) or measure not in activity.MEASURES:
        raise ValueError(
            f"{path}: abc.qnorm_method must be one of {activity.QNORM_METHODS} or null, "
            f"abc.accessibility_measure one of {activity.MEASURES}"
        )
    regions.check_split(split, method)
    kendall_null = raw.get("kendall_null")
    if kendall_null not in (None, *background.NULLS, "both"):
        raise ValueError(f"{path}: kendall_null must be {', '.join(background.NULLS)} or both")
    specificity = bool(raw.get("specificity", False))
    if specificity and kendall_null is None:
        raise ValueError(f"{path}: specificity needs kendall_null")
    return Config(
        clusters=io.read_samples(root / raw["samples"]),
        results_dir=root / raw.get("results_dir", "results"),
        rna_filtered=bool(raw.get("rna_filtered", True)),
        max_cells=int(raw.get("max_cells", 20_000)),
        threads=raw.get("threads"),
        gtf=file(ref.get("gtf")),
        genes=file(ref.get("genes")),
        tss=file(ref.get("tss")),
        score_column=score_column,
        models=io.model_list(raw.get("models", predict.DEFAULT_MODELS), root),
        split_summits=split,
        qnorm_method=method,
        accessibility_measure=measure,
        kendall_null=kendall_null,
        specificity=specificity,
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
    if spec.rna is None:
        models = [m for m in models if not features.uses_rna(m.scoring_table)]
        if not models:
            raise ValueError(f"{spec.name}: all models need RNA counts")
    done = [root / "scores" / f"{m.name}.parquet" for m in models]
    if not force and all(p.exists() for p in done):
        log.info("%s: outputs exist, skipping", spec.name)
        return root
    hic = None
    if spec.hic is not None:
        from sce2g.abc import contact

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
        score_column=config.score_column,
        kendall_null=config.kendall_null,
        specificity=config.specificity,
        store=root,
        threads=config.threads,
        split_summits=config.split_summits,
        qnorm_method=config.qnorm_method,
        accessibility_measure=config.accessibility_measure,
    )
    log.info("%s: predicted in %.1f s", spec.name, time.perf_counter() - start)
    start = time.perf_counter()
    write(result, root, config, spec.name, models)
    log.info("%s: written in %.1f s", spec.name, time.perf_counter() - start)
    return root


def write(
    result: predict.Result, root: Path, config: Config, name: str, models: Sequence[model.Model]
) -> None:
    """Write what the feature store does not hold (see :mod:`sce2g.outputs`)."""
    threads = config.threads
    outputs.write_peaks(result.abc.peaks, root)
    models = [m for m in models if m.name in result.predictions]
    stats = []
    for m in models:
        pred, hits = result.predictions[m.name], result.thresholded[m.name]
        scores = [c for c in pred if c.startswith(model.SCORE)]
        io.write_table(
            pred[["element_id", GENE, *scores]], root / "scores" / f"{m.name}.parquet",
            significant=SIGNIFICANT,
        )  # fmt: skip
        outputs.write_links(hits, config.score_column, root / "links" / m.name, threads=threads)
        row = qc.stats(
            pred, hits, score_column=config.score_column, cluster=name, model_name=m.name,
            fragment_count=result.fragment_count, cell_count=len(result.cells),
            umi_count=result.umi_count,
        )  # fmt: skip
        stats.append(row)
    io.write_table(pd.concat(stats, ignore_index=True), root / "qc.tsv.gz")
    outputs.write_specificity(result.specificity, root)
    store = Store(root)
    provenance = store.provenance
    provenance["models"] = {
        m.name: {"score_threshold": m.score_threshold, "tpm_threshold": m.tpm_threshold}
        for m in models
    }
    provenance["score_column"] = config.score_column
    store._write_provenance(provenance)
