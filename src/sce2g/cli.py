"""Command-line interface."""

import click

import sce2g


@click.group()
@click.version_option(sce2g.__version__)
def main() -> None:
    """Enhancer-gene predictions from single-cell data."""
