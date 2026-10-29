"""Command-line interface."""

from __future__ import annotations

import logging

import click

import sce2g


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(sce2g.__version__, prog_name="sce2g")
@click.option("-v", "--verbose", is_flag=True, help="Debug logging.")
def main(verbose: bool) -> None:
    """Enhancer-gene predictions from single-cell data."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@main.command()
@click.option("-c", "--config", "config_file", required=True, type=click.Path(exists=True))
@click.option("-k", "--cluster", multiple=True, help="Sample(s) to run (default: all).")
@click.option("--force", is_flag=True, help="Recompute existing outputs.")
@click.option("--threads", type=int)
def run(config_file, cluster, force, threads) -> None:
    """Run all samples (cell clusters) of a config file."""
    from sce2g import pipeline

    config = pipeline.load_config(config_file)
    if threads:
        config.threads = threads
    pipeline.run(config, list(cluster) or None, force=force)


@main.command()
@click.option("-f", "--fragments", required=True, type=click.Path(exists=True))
@click.option(
    "-r",
    "--rna",
    type=click.Path(exists=True),
    help="RNA counts (h5ad, 10x h5 or directory, csv or csv.gz).",
)
@click.option("-n", "--name", required=True, help="Cluster name.")
@click.option("-o", "--outdir", required=True, type=click.Path())
@click.option(
    "-m",
    "--model",
    "models",
    multiple=True,
    help="Model names (`sce2g models`) or model directories.",
)
@click.option("--max-cells", default=20_000, show_default=True)
@click.option("--threads", type=int)
def predict(fragments, rna, name, outdir, models, max_cells, threads) -> None:
    """Predict one cluster from its fragments (and RNA counts)."""
    from pathlib import Path

    from sce2g import io, pipeline
    from sce2g import predict as _predict

    spec = io.ClusterSpec(name, Path(fragments), Path(rna) if rna else None, models=list(models))
    config = pipeline.Config(
        [spec], results_dir=Path(outdir), max_cells=max_cells, threads=threads,
        models=list(models) or list(_predict.DEFAULT_MODELS),
    )  # fmt: skip
    pipeline.run_cluster(config, spec, force=True)


@main.command("models")
def models_() -> None:
    """List the models of the reference directory."""
    from sce2g import model

    for name in model.available():
        click.echo(name)


@main.command()
@click.option(
    "-f",
    "--features",
    "feature_files",
    multiple=True,
    required=True,
    type=click.Path(exists=True),
    help="Results folder of a cluster, or a feature table (.parquet, .tsv.gz); repeat for several.",
)
@click.option("-t", "--feature-table", required=True, type=click.Path(exists=True))
@click.option(
    "--crispr", required=True, type=click.Path(exists=True), help="EPCrisprBenchmark table."
)
@click.option("-n", "--name", required=True, help="Model name.")
@click.option("-o", "--outdir", required=True, type=click.Path())
@click.option(
    "--qnorm-reference",
    type=click.Path(exists=True),
    help="Reference score distribution (default: the CRISPR pairs' full-model scores).",
)
@click.option("--tpm-threshold", default=0.0, show_default=True)
def train(
    feature_files, feature_table, crispr, name, outdir, qnorm_reference, tpm_threshold
) -> None:
    """Train a model on CRISPR-tested pairs and write it with its CV predictions and metrics."""
    from pathlib import Path

    import numpy as np
    import pandas as pd

    from sce2g import features, io, predictors, reference
    from sce2g import train as _train
    from sce2g.abc import io as abc_io
    from sce2g.features import GENE
    from sce2g.store import Store

    table = pd.read_csv(feature_table, sep="\t")
    tss = abc_io.read_genes(reference.load().tss)
    columns = list(dict.fromkeys(["chr", "start", "end", GENE, *table["feature"]]))
    params = predictors.defaults(features.input_columns(table))
    tables = [
        Store(p).table(table, params)[columns] if Path(p).is_dir() else io.read_table(p, columns)
        for p in feature_files
    ]
    crispr_pairs = _train.read_crispr(crispr)
    pairs = []
    for feats in tables:
        merged, _ = _train.crispr_overlap(feats, crispr_pairs, table, tss)
        pairs.append(_train.for_training(merged, tss))
    fit = _train.fit(pd.concat(pairs, ignore_index=True), table)
    if qnorm_reference:
        ref = pd.read_csv(qnorm_reference, sep="\t")
    else:
        ref = _train.qnorm_reference(np.concatenate([fit.scores(f) for f in tables]))
    m = fit.model(name, qnorm_reference=ref, tpm_threshold=tpm_threshold, params=params)
    out = Path(outdir)
    _train.save(m, out / name)
    io.write_table(fit.predictions, out / name / "training_predictions.tsv.gz")
    io.write_table(fit.metrics, out / name / "performance_metrics.tsv")


def _add_abc() -> None:
    from sce2g.abc.cli import main as abc

    main.add_command(abc, "abc")


_add_abc()


@main.command("evaluate")
@click.option(
    "-s",
    "--store",
    "stores",
    multiple=True,
    required=True,
    type=click.Path(exists=True),
    help="Results folder of a cluster (repeat for several).",
)
@click.option(
    "--crispr", required=True, type=click.Path(exists=True), help="CRISPR benchmark table."
)
@click.option(
    "--set",
    "sets",
    multiple=True,
    required=True,
    help="NAME=feature,feature,...; the first set is the baseline.",
)
@click.option("--bootstrap", default=1000, show_default=True)
@click.option(
    "-o", "--out", type=click.Path(), help="Write the table here (TSV); default: print it."
)
def evaluate_(stores, crispr, sets, bootstrap, out) -> None:
    """Compare feature sets on CRISPR-tested pairs (held-out AUPRC, precision at 70% recall)."""
    from sce2g import evaluate, reference, train
    from sce2g.abc import io as abc_io
    from sce2g.store import Store

    feature_sets = {}
    for spec in sets:
        name, _, cols = spec.partition("=")
        feature_sets[name] = [c for c in cols.split(",") if c]
    tss = abc_io.read_genes(reference.load().tss)
    table = evaluate.from_stores(
        [Store(s) for s in stores], train.read_crispr(crispr), tss, feature_sets, n_boot=bootstrap
    )
    if out:
        table.to_csv(out, sep="\t", index=False)
    else:
        click.echo(table.drop(columns="coefficients").to_string(index=False))


@main.command("export")
@click.argument("results", type=click.Path(exists=True, file_okay=False))
@click.argument("table")
@click.option("-m", "--model", help="Model, for predictions and features.")
@click.option("--threshold", type=float, help="Score threshold, for gene-stats.")
@click.option("--score-column", help="Score column (default: abc_score).")
@click.option("-o", "--out", required=True, type=click.Path(), help=".parquet, .tsv.gz or .bed.gz")
def export_(results, table, model, threshold, score_column, out) -> None:
    """Write a table derived from a results folder.

    TABLE is predictions, features, gene-stats, variant-overlap, elements-bed or genes-bed.
    """
    from sce2g import export, io
    from sce2g.abc import io as abc_io

    df = export.table(results, table, model=model, threshold=threshold, score_column=score_column)
    if table.endswith("-bed"):
        abc_io.write_bed(df, out)
    else:
        io.write_table(df, out)


@main.command("convert-config")
@click.argument("legacy_config", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--root",
    type=click.Path(exists=True, file_okay=False),
    help="Base of the legacy relative paths (default: the legacy config's folder).",
)
@click.option("-o", "--out", required=True, type=click.Path(), help="New config.yaml.")
def convert_config(legacy_config, root, out) -> None:
    """Convert a legacy scE2G or ABC config and its sample table.

    Writes the new config and, next to it, ``samples.tsv``; paths become absolute.
    """
    from sce2g import legacy

    legacy.convert_config(legacy_config, out, root=root)
