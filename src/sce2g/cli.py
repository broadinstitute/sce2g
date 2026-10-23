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
@click.option(
    "--root",
    type=click.Path(exists=True),
    help="Base of relative paths (default: the config's folder).",
)
@click.option("-k", "--cluster", multiple=True, help="Cluster(s) to run (default: all).")
@click.option("--force", is_flag=True, help="Recompute existing outputs.")
@click.option("--threads", type=int)
def run(config_file, root, cluster, force, threads) -> None:
    """Run all clusters of a legacy scE2G config and cluster table."""
    from sce2g import pipeline

    config = pipeline.load_config(config_file, root)
    if threads:
        config.threads = threads
    pipeline.run(config, list(cluster) or None, force=force)


@main.command()
@click.option("-f", "--fragments", required=True, type=click.Path(exists=True))
@click.option(
    "-r",
    "--rna",
    type=click.Path(exists=True),
    help="RNA counts (h5ad, 10x h5 or directory, csv.gz).",
)
@click.option("-n", "--name", required=True, help="Cluster name.")
@click.option("-o", "--outdir", required=True, type=click.Path())
@click.option(
    "-m", "--model", "models", multiple=True, help="Packaged model names or model directories."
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
    """List the packaged models."""
    from sce2g import model

    for name in model.available():
        click.echo(name)
