"""Command-line interface."""

from __future__ import annotations

from pathlib import Path

import click


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
def main() -> None:
    """Activity-by-Contact (ABC) enhancer-gene predictions."""


@main.command()
@click.option("-c", "--config", "config_file", required=True, type=click.Path(exists=True))
@click.option("-b", "--biosample", multiple=True, help="Biosample(s) to run (default: all).")
@click.option(
    "--steps", help="Comma-separated steps: peaks, elements, pairs, links, qc (default: all)."
)
@click.option("--force", is_flag=True, help="Recompute existing outputs.")
@click.option("--threads", type=int, help="CPU budget for peak calling.")
def run(config_file, biosample, steps, force, threads) -> None:
    """Run the full pipeline from a config file and biosample table."""
    from sce2g.abc import pipeline

    config = pipeline.load_config(config_file)
    if threads:
        config.threads = threads
    selected = [s for s in (steps or "").split(",") if s] or pipeline.STEPS
    unknown = set(selected) - set(pipeline.STEPS)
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
    from sce2g.abc import peaks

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
@click.option(
    "--split-summits",
    is_flag=True,
    help="Cut merged elements halfway between their summits. quantify then needs --qnorm-method "
    "quantile or --no-qnorm, and counts a read that crosses a cut in both pieces.",
)
@click.option("-o", "--out", required=True, type=click.Path())
def candidates(
    peak_file,
    signal,
    genome,
    chrom_sizes,
    exclusion_list,
    include,
    n_strongest,
    extend,
    split_summits,
    out,
) -> None:
    """Make candidate elements from peak summits."""
    from sce2g import reference
    from sce2g.abc import io, regions

    ref = reference.load(genome)
    table = regions.candidates(
        io.read_peaks(peak_file),
        signal,
        io.read_chrom_sizes(chrom_sizes or ref.chrom_sizes),
        exclusion_list=exclusion_list or ref.exclusion_list,
        include=include or ref.tss,
        n_strongest=n_strongest,
        extend=extend,
        split_summits=split_summits,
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
@click.option(
    "--qnorm-method",
    type=click.Choice(["rank", "quantile"]),
    default="rank",
    show_default=True,
    help="Match elements to the reference by rank or by quantile within their class.",
)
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
    qnorm_method,
    ubiquitous_genes,
    outdir,
) -> None:
    """Measure activity of elements and promoters (elements.parquet, genes.parquet)."""
    from sce2g import reference
    from sce2g.abc import activity, io, regions

    if bool(dhs) == bool(atac):
        raise click.UsageError("give either --dhs or --atac")
    table = io.read_bed(region_file, ["chr", "start", "end"])
    regions.check_split(regions.book_ended(table), None if no_qnorm else qnorm_method)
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
        table,
        signals,
        genes,
        sizes,
        accessibility=accessibility,
        qnorm=None if no_qnorm else (qnorm or ref.qnorm),
        qnorm_method=qnorm_method,
    )
    Path(outdir).mkdir(parents=True, exist_ok=True)
    enh.to_parquet(Path(outdir) / "elements.parquet", compression="zstd")
    gene_table.to_parquet(Path(outdir) / "genes.parquet", compression="zstd")


@main.command()
@click.option("--elements", required=True, type=click.Path(exists=True), help="elements.parquet")
@click.option("--genes", required=True, type=click.Path(exists=True), help="genes.parquet")
@click.option("--accessibility", required=True, type=click.Choice(["DHS", "ATAC"]))
@click.option(
    "--hic", help=".hic file, URL or cache directory; without it contact is the powerlaw."
)
@click.option("--hic-resolution", default=5000, show_default=True)
@click.option("--gamma", type=float, help="Powerlaw exponent of the sample.")
@click.option("--scale", type=float, help="Powerlaw scale of the sample.")
@click.option("--include-chry", is_flag=True, help="Also score chrY.")
@click.option("-o", "--outdir", required=True, type=click.Path())
def predict(
    elements,
    genes,
    accessibility,
    hic,
    hic_resolution,
    gamma,
    scale,
    include_chry,
    outdir,
) -> None:
    """Score all element-gene pairs within 5 Mb."""
    import pandas as pd

    from sce2g import outputs
    from sce2g.abc import contact
    from sce2g.abc import predict as _predict

    pred = _predict.run(
        pd.read_parquet(elements),
        pd.read_parquet(genes),
        accessibility=accessibility,
        hic=contact.HiC(hic, resolution=hic_resolution) if hic else None,
        gamma=gamma or contact.DEFAULT_GAMMA,
        scale=scale or contact.DEFAULT_SCALE,
        include_chry=include_chry,
    )
    Path(outdir).mkdir(parents=True, exist_ok=True)
    outputs.pairs(pred).to_parquet(Path(outdir) / "pairs.parquet", compression="zstd")


@main.command("filter")
@click.argument("predictions", nargs=-1, required=True, type=click.Path(exists=True))
@click.option("--threshold", required=True, type=float)
@click.option("--score-column", default="abc_score", show_default=True)
@click.option("--no-self-promoters", is_flag=True)
@click.option("-o", "--out", required=True, type=click.Path())
def filter_(predictions, threshold, score_column, no_self_promoters, out) -> None:
    """Keep pairs scoring above a threshold."""
    import pandas as pd

    from sce2g.abc import io, score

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
@click.option("--hic", required=True, help=".hic file, URL or cache directory.")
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
    from sce2g.abc import contact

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
