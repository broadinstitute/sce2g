"""Command-line interface."""

from __future__ import annotations

import logging
from pathlib import Path

import click

from abcmodel import __version__

STEP_NAMES = ("peaks", "candidates", "neighborhoods", "predictions", "filter", "qc")


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="abc-model")
@click.option("-v", "--verbose", is_flag=True, help="Debug logging.")
def main(verbose: bool) -> None:
    """Activity-by-Contact enhancer-gene predictions."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@main.command()
@click.option("-c", "--config", "config_file", required=True, type=click.Path(exists=True))
@click.option("-b", "--biosample", multiple=True, help="Biosample(s) to run (default: all).")
@click.option("--steps", default=",".join(STEP_NAMES), show_default=True)
@click.option("--force", is_flag=True, help="Recompute existing outputs.")
@click.option("--threads", type=int, help="CPU budget for peak calling.")
def run(config_file, biosample, steps, force, threads) -> None:
    """Run the full pipeline from a config file and biosample table."""
    from abcmodel import pipeline

    config = pipeline.load_config(config_file)
    if threads:
        config.threads = threads
    selected = [s for s in steps.split(",") if s]
    unknown = set(selected) - set(STEP_NAMES)
    if unknown:
        raise click.BadParameter(
            f"unknown steps: {', '.join(sorted(unknown))}", param_hint="--steps"
        )
    pipeline.run(config, list(biosample) or None, steps=selected, force=force)


@main.command("call-peaks")
@click.argument("files", nargs=-1, required=True, type=click.Path(exists=True))
@click.option("-o", "--outdir", required=True, type=click.Path())
@click.option("--pvalue", default=0.1, show_default=True)
@click.option("--genome-size", default="hs", show_default=True)
@click.option("--threads", type=int)
@click.option(
    "--executable",
    default="macs3",
    show_default=True,
    help="macs3 (in-process) or a program such as macs2.",
)
def call_peaks(files, outdir, pvalue, genome_size, threads, executable) -> None:
    """Call accessibility peaks with MACS3 using the ABC settings."""
    from abcmodel import peaks

    peaks.call(
        files,
        outdir,
        pvalue=pvalue,
        genome_size=genome_size,
        threads=threads,
        executable=executable,
    )


@main.command()
@click.option(
    "--peaks",
    "peak_file",
    required=True,
    type=click.Path(exists=True),
    help="narrowPeak with summits.",
)
@click.option(
    "--signal",
    multiple=True,
    required=True,
    type=click.Path(exists=True),
    help="Accessibility file(s).",
)
@click.option(
    "--genome", default="hg38", show_default=True, help="Genome of the default reference files."
)
@click.option("--chrom-sizes", type=click.Path(exists=True))
@click.option("--exclusion-list", type=click.Path(exists=True))
@click.option(
    "--include",
    type=click.Path(exists=True),
    help="Regions always kept (default: gene TSS ± 250 bp).",
)
@click.option("--n-strongest", default=150_000, show_default=True)
@click.option("--extend", default=250, show_default=True)
@click.option("-o", "--out", required=True, type=click.Path())
def candidates(
    peak_file, signal, genome, chrom_sizes, exclusion_list, include, n_strongest, extend, out
) -> None:
    """Make candidate elements from peak summits."""
    from abcmodel import io, reference, regions

    ref = reference.load(genome)
    table = regions.candidates(
        io.read_peaks(peak_file),
        signal,
        io.read_chrom_sizes(chrom_sizes or ref.chrom_sizes),
        exclusion_list=exclusion_list or ref.exclusion_list,
        include=include or ref.tss,
        n_strongest=n_strongest,
        extend=extend,
    )
    io.write_bed(table, out)


@main.command()
@click.option("--regions", "region_file", required=True, type=click.Path(exists=True))
@click.option("--dhs", multiple=True, type=click.Path(exists=True))
@click.option("--atac", multiple=True, type=click.Path(exists=True))
@click.option("--h3k27ac", multiple=True, type=click.Path(exists=True))
@click.option("--expression", multiple=True, type=click.Path(exists=True))
@click.option("--genome", default="hg38", show_default=True)
@click.option("--genes", "gene_file", type=click.Path(exists=True))
@click.option("--chrom-sizes", type=click.Path(exists=True))
@click.option("--qnorm", type=click.Path(exists=True), help="Quantile-normalization reference.")
@click.option("--no-qnorm", is_flag=True)
@click.option("--ubiquitous-genes", type=click.Path(exists=True))
@click.option("-o", "--outdir", required=True, type=click.Path())
def quantify(
    region_file,
    dhs,
    atac,
    h3k27ac,
    expression,
    genome,
    gene_file,
    chrom_sizes,
    qnorm,
    no_qnorm,
    ubiquitous_genes,
    outdir,
) -> None:
    """Measure activity of elements and promoters (EnhancerList.txt, GeneList.txt)."""
    from abcmodel import activity, io, reference

    if bool(dhs) == bool(atac):
        raise click.UsageError("give either --dhs or --atac")
    ref = reference.load(genome)
    sizes = io.read_chrom_sizes(chrom_sizes or ref.chrom_sizes)
    accessibility = "DHS" if dhs else "ATAC"
    signals = activity.load_signals({accessibility: list(dhs or atac), "H3K27ac": list(h3k27ac)})
    genes = activity.prepare_genes(io.read_genes(gene_file or ref.genes), sizes)
    gene_table = activity.genes(
        genes,
        signals,
        sizes,
        accessibility=accessibility,
        expression=activity.read_expression_tables(expression) or None,
        ubiquitous=io.read_gene_list(ubiquitous_genes or ref.ubiquitous_genes),
    )
    enh = activity.enhancers(
        io.read_bed(region_file, ["chr", "start", "end"]),
        signals,
        genes,
        sizes,
        accessibility=accessibility,
        qnorm=None if no_qnorm else (qnorm or ref.qnorm),
    )
    Path(outdir).mkdir(parents=True, exist_ok=True)
    io.write_table(enh, Path(outdir) / "EnhancerList.txt")
    io.write_table(gene_table, Path(outdir) / "GeneList.txt")


@main.command()
@click.option("--enhancers", required=True, type=click.Path(exists=True), help="EnhancerList.txt")
@click.option("--genes", required=True, type=click.Path(exists=True), help="GeneList.txt")
@click.option("--accessibility", required=True, type=click.Choice(["DHS", "ATAC"]))
@click.option("--hic", help=".hic file or URL; without it contact is the powerlaw.")
@click.option("--hic-resolution", default=5000, show_default=True)
@click.option("--gamma", type=float, help="Powerlaw exponent of the sample.")
@click.option("--scale", type=float, help="Powerlaw scale of the sample.")
@click.option("--cell-type")
@click.option("--include-chry", is_flag=True, help="Also score chrY.")
@click.option("-o", "--outdir", required=True, type=click.Path())
def predict(
    enhancers,
    genes,
    accessibility,
    hic,
    hic_resolution,
    gamma,
    scale,
    cell_type,
    include_chry,
    outdir,
) -> None:
    """Score all element-gene pairs within 5 Mb."""
    import pandas as pd

    from abcmodel import contact, io
    from abcmodel import predict as _predict

    pred = _predict.run(
        pd.read_csv(enhancers, sep="\t"),
        pd.read_csv(genes, sep="\t"),
        accessibility=accessibility,
        hic=contact.HiC(hic, resolution=hic_resolution) if hic else None,
        gamma=gamma or contact.DEFAULT_GAMMA,
        scale=scale or contact.DEFAULT_SCALE,
        cell_type=cell_type,
        include_chry=include_chry,
    )
    Path(outdir).mkdir(parents=True, exist_ok=True)
    expressed = pred["TargetGeneIsExpressed"].to_numpy(bool)
    outputs = {
        Path(outdir) / "EnhancerPredictionsAllPutative.tsv.gz": expressed,
        Path(outdir) / "EnhancerPredictionsAllPutativeNonExpressedGenes.tsv.gz": ~expressed,
    }
    io.write_tables(pred, outputs, na_rep="NaN")


@main.command("filter")
@click.argument("predictions", nargs=-1, required=True, type=click.Path(exists=True))
@click.option("--threshold", required=True, type=float)
@click.option("--score-column", default="ABC.Score", show_default=True)
@click.option("--no-self-promoters", is_flag=True)
@click.option("-o", "--out", required=True, type=click.Path())
def filter_(predictions, threshold, score_column, no_self_promoters, out) -> None:
    """Keep pairs scoring above a threshold."""
    import pandas as pd

    from abcmodel import io, score

    tables = [
        pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p, sep="\t")
        for p in predictions
    ]
    pred = pd.concat(tables, ignore_index=True)
    kept = score.filter_predictions(
        pred, threshold, score_column=score_column, include_self_promoter=not no_self_promoters
    )
    io.write_table(kept, out)


@main.command("fit-powerlaw")
@click.option("--hic", required=True, help=".hic file or URL.")
@click.option("--resolution", default=5000, show_default=True)
@click.option(
    "--chromosomes",
    default="chr22",
    show_default=True,
    help="Comma-separated, or 'all' for chr1-22,X.",
)
@click.option("--min-distance", default=5000, show_default=True)
@click.option("--max-distance", default=1_000_000, show_default=True)
def fit_powerlaw(hic, resolution, chromosomes, min_distance, max_distance) -> None:
    """Fit the contact-distance powerlaw of a Hi-C dataset."""
    from abcmodel import contact

    chroms = (
        [f"chr{i}" for i in range(1, 23)] + ["chrX"]
        if chromosomes == "all"
        else chromosomes.split(",")
    )
    fit = contact.fit_powerlaw(
        contact.HiC(hic, resolution=resolution),
        chroms,
        min_distance=min_distance,
        max_distance=max_distance,
    )
    click.echo(f"gamma\t{fit.gamma}\nscale\t{fit.scale}")
