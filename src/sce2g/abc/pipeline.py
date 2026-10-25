"""End-to-end runs from a config file.

The config and biosample table use the legacy ABC format (``config.yaml`` and
``config_biosamples.tsv``), and outputs keep the legacy layout and file names.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import sce2g
from sce2g import reference
from sce2g.abc import activity, contact, io, peaks, predict, qc, regions, score
from sce2g.abc import signal as _signal

log = logging.getLogger(__name__)

STEPS = ("peaks", "candidates", "neighborhoods", "predictions", "filter", "qc")
DEFAULT_THRESHOLD = 0.02


@dataclass
class Biosample:
    """One row of the biosample table."""

    name: str
    accessibility: str
    signal: dict[str, list[str]]
    hic_file: str | None = None
    hic_type: str | None = None
    hic_resolution: int = 5000
    tss: str | None = None
    genes: str | None = None
    expression: list[str] = field(default_factory=list)
    peaks: str | None = None

    @property
    def has_h3k27ac(self) -> bool:
        """Whether H3K27ac files are given."""
        return bool(self.signal.get("H3K27ac"))


@dataclass
class Config:
    """Run settings; ``None`` reference paths use the reference directory of ``genome``."""

    biosamples: list[Biosample]
    results_dir: str = "results"
    genome: str = "hg38"
    chrom_sizes: str | None = None
    exclusion_list: str | None = None
    genes: str | None = None
    tss: str | None = None
    gencode: str | None = None
    gene_types: tuple[str, ...] = reference.GENE_TYPES
    annotation: dict | None = None
    ubiquitous_genes: str | None = None
    qnorm: str | None = None
    use_qnorm: bool = True
    thresholds: str | None = None
    macs_pvalue: float = 0.1
    macs_genome_size: str = "hs"
    macs_executable: str = "macs3"
    threads: int | None = None
    peak_extend: int = 250
    n_strongest_peaks: int = 150_000
    gamma: float = contact.DEFAULT_GAMMA
    scale: float = contact.DEFAULT_SCALE
    pseudocount_distance: int = 5000
    scale_hic_using_powerlaw: bool = True
    include_chry: bool = False
    score_column: str = "abc_score"
    threshold: float | None = None
    include_self_promoter: bool = True
    only_expressed_genes: bool = False
    parquet: bool = False

    def __post_init__(self):
        ref = reference.load(self.genome)
        if self.gencode is not None and (self.genes or self.tss):
            raise ValueError("set either gencode or genes and genome_tss, not both")
        self.chrom_sizes = self.chrom_sizes or str(ref.chrom_sizes)
        self.exclusion_list = self.exclusion_list or str(ref.exclusion_list)
        if self.gencode is None:
            self.genes = self.genes or str(ref.genes)
            self.tss = self.tss or str(ref.tss)
        self.ubiquitous_genes = self.ubiquitous_genes or str(ref.ubiquitous_genes)
        if self.use_qnorm:
            self.qnorm = self.qnorm or str(ref.qnorm)
        if self.threshold is None:
            self.thresholds = self.thresholds or str(ref.thresholds)

    def biosample(self, name: str) -> Biosample:
        """Biosample called ``name``."""
        for b in self.biosamples:
            if b.name == name:
                return b
        raise KeyError(f"biosample {name!r} not in the biosample table")

    def threshold_for(self, biosample: Biosample) -> float:
        """Configured threshold, or the recommended one for the biosample's inputs."""
        if self.threshold is not None:
            return float(self.threshold)
        kind = "hic" if biosample.hic_file else "powerlaw"
        try:
            return score.default_threshold(
                biosample.accessibility,
                biosample.has_h3k27ac,
                kind,
                score.thresholds(self.thresholds),
            )
        except ValueError:
            log.warning(
                "no recommended threshold for %s; using %s", biosample.name, DEFAULT_THRESHOLD
            )
            return DEFAULT_THRESHOLD

    def prediction_label(self, threshold: float) -> str:
        """Label of thresholded output files, e.g. ``threshold0.02_self_promoter``."""
        flags = []
        if self.include_self_promoter:
            flags.append("self_promoter")
        if self.only_expressed_genes:
            flags.append("only_expr_genes")
        return f"threshold{threshold!r}" + ("_" + "__".join(flags) if flags else "")


def read_biosamples(path: io.PathLike) -> list[Biosample]:
    """Read and validate a biosample table."""
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if table["biosample"].duplicated().any():
        raise ValueError(f"{path}: biosample names must be unique")
    out = []
    for row in table.to_dict("records"):
        name = row["biosample"]
        dhs, atac = _split(row.get("DHS")), _split(row.get("ATAC"))
        if bool(dhs) == bool(atac):
            raise ValueError(f"{name}: give exactly one of DHS or ATAC")
        accessibility = row.get("default_accessibility_feature") or ("DHS" if dhs else "ATAC")
        if accessibility != ("DHS" if dhs else "ATAC"):
            raise ValueError(
                f"{name}: default_accessibility_feature does not match the files given"
            )
        signal = {accessibility: dhs or atac}
        if _split(row.get("H3K27ac")):
            signal["H3K27ac"] = _split(row.get("H3K27ac"))
        hic_file = row.get("HiC_file") or None
        hic_type = row.get("HiC_type") or None
        resolution = int(row.get("HiC_resolution") or 5000)
        if hic_file:
            if hic_type != "hic":
                raise ValueError(f"{name}: only HiC_type 'hic' (.hic files) is supported")
            if resolution != 5000:
                raise ValueError(f"{name}: only 5 kb Hi-C resolution is supported")
        out.append(
            Biosample(
                name=name,
                accessibility=accessibility,
                signal=signal,
                hic_file=hic_file,
                hic_type=hic_type if hic_file else None,
                hic_resolution=resolution,
                tss=row.get("alt_TSS") or None,
                genes=row.get("alt_genes") or None,
                expression=_split(row.get("expression")),
                peaks=row.get("peaks") or None,
            )
        )
    return out


def load_config(path: io.PathLike) -> Config:
    """Read a legacy-style ``config.yaml``."""
    import yaml

    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    ref = raw.get("ref", {})
    macs = raw.get("params_macs", {})
    cand = raw.get("params_candidate", {})
    neigh = raw.get("params_neighborhoods", {})
    pred = raw.get("params_predict", {})
    filt = raw.get("params_filter_predictions", {})
    flags = pred.get("flags", "--scale_hic_using_powerlaw") or ""
    return Config(
        biosamples=read_biosamples(raw["biosamplesTable"]),
        results_dir=raw.get("results_dir", "results"),
        genome=raw.get("genome", "hg38"),
        chrom_sizes=ref.get("chrom_sizes"),
        exclusion_list=ref.get("regions_exclusion_list") or ref.get("regions_blocklist"),
        genes=ref.get("genes"),
        tss=ref.get("genome_tss"),
        gencode=None if ref.get("gencode") is None else str(ref["gencode"]),
        gene_types=tuple(ref.get("gene_types", reference.GENE_TYPES)),
        ubiquitous_genes=ref.get("ubiquitous_genes"),
        qnorm=ref.get("qnorm"),
        use_qnorm=neigh.get("use_qnorm", True),
        thresholds=ref.get("abc_thresholds"),
        macs_pvalue=macs.get("pval", 0.1),
        macs_genome_size=str(macs.get("genome_size", "hs")),
        macs_executable=macs.get("executable", "macs3"),
        threads=macs.get("threads"),
        peak_extend=cand.get("peakExtendFromSummit", 250),
        n_strongest_peaks=cand.get("nStrongestPeaks", 150_000),
        gamma=pred.get("hic_gamma", contact.DEFAULT_GAMMA),
        scale=pred.get("hic_scale", contact.DEFAULT_SCALE),
        pseudocount_distance=pred.get("hic_pseudocount_distance", 5000),
        scale_hic_using_powerlaw="--scale_hic_using_powerlaw" in flags,
        include_chry=pred.get("include_chrY", "--include_chrY" in flags),
        score_column=filt.get("score_column", "abc_score"),
        threshold=filt.get("threshold"),
        include_self_promoter=filt.get("include_self_promoter", True),
        only_expressed_genes=filt.get("only_expressed_genes", False),
        parquet=raw.get("parquet", False),
    )


class Run:
    """Pipeline steps for one biosample; each step writes its outputs and skips existing ones."""

    def __init__(self, config: Config, biosample: Biosample, *, force: bool = False):
        self.config = config
        self.sample = biosample
        self.force = force
        self.root = Path(config.results_dir) / biosample.name
        self.chrom_sizes = io.read_chrom_sizes(config.chrom_sizes)
        self.threshold = config.threshold_for(biosample)
        self.label = config.prediction_label(self.threshold)
        self._signals = None
        self._loaded: dict[str, _signal.Source] = {}
        self._genes = None
        self.cache: dict[str, pd.DataFrame] = {}

    # paths
    @property
    def peaks_file(self) -> Path:
        """MACS narrowPeak output."""
        return self.root / "Peaks" / "macs2_peaks.narrowPeak"

    @property
    def sorted_peaks_file(self) -> Path:
        """Peaks within the genome, sorted."""
        return self.root / "Peaks" / "macs2_peaks.narrowPeak.sorted"

    @property
    def candidates_file(self) -> Path:
        """Candidate regions."""
        return self.root / "Peaks" / "macs2_peaks.narrowPeak.sorted.candidateRegions.bed"

    def neighborhoods(self, name: str) -> Path:
        """File in the ``Neighborhoods`` directory."""
        return self.root / "Neighborhoods" / name

    def predictions(self, name: str) -> Path:
        """File in the ``Predictions`` directory."""
        return self.root / "Predictions" / name

    def metrics(self, name: str) -> Path:
        """File in the ``Metrics`` directory."""
        return self.root / "Metrics" / name

    # inputs
    @property
    def signals(self):
        """Loaded signal files per assay."""
        if self._signals is None:
            self._signals = activity.load_signals(self.sample.signal, self._loaded)
        return self._signals

    @property
    def genes(self) -> pd.DataFrame:
        """Prepared gene table."""
        if self._genes is None:
            table = io.read_genes(self.sample.genes or self.config.genes)
            self._genes = activity.prepare_genes(table, self.chrom_sizes)
        return self._genes

    def _todo(self, *paths: Path) -> bool:
        return self.force or not all(p.exists() for p in paths)

    # steps
    def run(self, steps: Sequence[str] = STEPS) -> None:
        """Run ``steps`` in pipeline order."""
        self.root.mkdir(parents=True, exist_ok=True)
        if self.config.gencode is not None and self.config.annotation is None:
            prepare_gencode(self.config)
        for step in STEPS:
            if step in steps:
                log.info("%s: %s", self.sample.name, step)
                getattr(self, f"step_{step}")()
        self.write_parameters()

    def step_peaks(self) -> None:
        """Call peaks on the accessibility files."""
        if not self._todo(self.peaks_file, self.sorted_peaks_file):
            return
        self.peaks_file.parent.mkdir(parents=True, exist_ok=True)
        if self.sample.peaks:
            table = io.read_peaks(self.sample.peaks)
            io.write_bed(table, self.peaks_file)
        else:
            accessibility = self.sample.signal[self.sample.accessibility]
            if any(str(f).endswith((".bw", ".bigWig", ".bigwig")) for f in accessibility):
                raise ValueError(
                    f"{self.sample.name}: peaks cannot be called on bigWig files; "
                    "give a narrowPeak file in the 'peaks' column"
                )
            options = {
                "pvalue": self.config.macs_pvalue,
                "genome_size": self.config.macs_genome_size,
                "threads": self.config.threads,
                "executable": self.config.macs_executable,
            }
            if any(_signal.is_fragments(f) for f in accessibility):
                if len(accessibility) > 1:
                    raise ValueError(f"{self.sample.name}: give one fragment file")
                frags = _signal.Fragments.read(accessibility[0], barcodes=False)
                chroms = pd.Categorical.from_codes(frags.chrom_codes, frags.chroms)
                table = peaks.call_fragments(chroms, frags.starts, frags.ends, **options)
                io.write_bed(table, self.peaks_file)
                self._loaded[str(accessibility[0])] = _signal.read_fragments(frags)["all"]
            else:
                table = peaks.call(accessibility, self.peaks_file.parent, **options)
        io.write_bed(regions.prepare_peaks(table, self.chrom_sizes), self.sorted_peaks_file)

    def step_candidates(self) -> None:
        """Make candidate regions."""
        if not self._todo(self.candidates_file):
            return
        table = regions.candidates(
            io.read_peaks(self.sorted_peaks_file),
            self.signals[self.sample.accessibility],
            self.chrom_sizes,
            exclusion_list=self.config.exclusion_list,
            include=self.sample.tss or self.config.tss,
            n_strongest=self.config.n_strongest_peaks,
            extend=self.config.peak_extend,
        )
        io.write_bed(table, self.candidates_file)
        self.cache["candidates"] = table

    def step_neighborhoods(self) -> None:
        """Quantify elements and genes."""
        enh_file, gene_file = (
            self.neighborhoods("EnhancerList.txt"),
            self.neighborhoods("GeneList.txt"),
        )
        if not self._todo(enh_file, gene_file):
            return
        enh_file.parent.mkdir(parents=True, exist_ok=True)
        cand = self.cache.get("candidates")
        if cand is None:
            cand = io.read_bed(self.candidates_file, ["chr", "start", "end"])
        sample = self.sample
        gene_table = activity.genes(
            self.genes,
            self.signals,
            self.chrom_sizes,
            accessibility=sample.accessibility,
            expression=activity.read_expression_tables(sample.expression) or None,
            ubiquitous=io.read_gene_list(self.config.ubiquitous_genes),
        )
        enh = activity.enhancers(
            cand,
            self.signals,
            self.genes,
            self.chrom_sizes,
            accessibility=sample.accessibility,
            qnorm=self.config.qnorm if self.config.use_qnorm else None,
        )
        io.write_table(enh, enh_file)
        io.write_bed(
            enh[["chr", "start", "end", "element_id"]], self.neighborhoods("EnhancerList.bed")
        )
        io.write_table(gene_table, gene_file)
        io.write_bed(
            gene_table[["chr", "start", "end", "gene_name", "strand"]].assign(score=0)[
                ["chr", "start", "end", "gene_name", "score", "strand"]
            ],
            self.neighborhoods("GeneList.bed"),
        )
        windows = activity.tss_windows(gene_table, 500, self.chrom_sizes)
        io.write_bed(windows, self.neighborhoods("GeneList.TSS1kb.bed"))
        self.cache["enhancers"], self.cache["genes"] = enh, gene_table
        self._signals = None  # later steps do not read signals

    def step_predictions(self) -> None:
        """Score all element-gene pairs."""
        expressed_file = self.predictions("EnhancerPredictionsAllPutative.tsv.gz")
        other_file = self.predictions("EnhancerPredictionsAllPutativeNonExpressedGenes.tsv.gz")
        if not self._todo(expressed_file, other_file):
            return
        expressed_file.parent.mkdir(parents=True, exist_ok=True)
        enh = self.cache.get("enhancers")
        if enh is None:
            enh = pd.read_csv(self.neighborhoods("EnhancerList.txt"), sep="\t")
        gene_table = self.cache.get("genes")
        if gene_table is None:
            gene_table = pd.read_csv(self.neighborhoods("GeneList.txt"), sep="\t")
        sample = self.sample
        hic = (
            contact.HiC(sample.hic_file, resolution=sample.hic_resolution)
            if sample.hic_file
            else None
        )
        pred = predict.run(
            enh,
            gene_table,
            accessibility=sample.accessibility,
            hic=hic,
            gamma=self.config.gamma,
            scale=self.config.scale,
            scale_hic_using_powerlaw=self.config.scale_hic_using_powerlaw,
            pseudocount_distance=self.config.pseudocount_distance,
            include_chry=self.config.include_chry,
        )
        is_expressed = pred["gene_is_expressed"].to_numpy(bool)
        io.write_tables(
            pred, {expressed_file: is_expressed, other_file: ~is_expressed}, na_rep="NaN"
        )
        if self.config.parquet:
            pred.to_parquet(self.predictions("EnhancerPredictionsAllPutative.parquet"))
        overlap = score.variant_overlap(
            pred, self.chrom_sizes, score_column=self.config.score_column
        )
        io.write_table(
            overlap,
            self.predictions("EnhancerPredictionsAllPutative.ForVariantOverlap.shrunk150bp.tsv.gz"),
        )
        self.cache["predictions"] = pred

    def step_filter(self) -> None:
        """Threshold the predictions."""
        full = self.predictions(f"EnhancerPredictionsFull_{self.label}.tsv")
        if not self._todo(full):
            return
        pred = self._all_predictions()
        cfg = self.config
        filtered = score.filter_predictions(
            pred,
            self.threshold,
            score_column=cfg.score_column,
            include_self_promoter=cfg.include_self_promoter,
            only_expressed_genes=cfg.only_expressed_genes,
        )
        io.write_table(filtered, full)
        slim = [
            "chr",
            "start",
            "end",
            "element_id",
            "gene_name",
            "gene_tss",
            cfg.score_column,
        ]
        io.write_table(filtered[slim], self.predictions(f"EnhancerPredictions_{self.label}.tsv"))
        bedpe = score.to_bedpe(filtered, cfg.score_column)
        bedpe.to_csv(
            self.predictions(f"EnhancerPredictionsFull_{self.label}.bedpe.gz"),
            sep="\t",
            header=False,
            index=False,
            compression={"method": "gzip", "compresslevel": 2},
        )
        stats = score.gene_stats(pred, self.threshold, cfg.score_column)
        stats.to_csv(
            self.predictions(f"GenePredictionStats_{self.label}.tsv"), sep="\t", index=False
        )
        self.cache["filtered"] = filtered

    def step_qc(self) -> None:
        """Write QC metrics and plots."""
        summary = self.metrics(f"QCSummary_{self.label}.tsv")
        if not self._todo(summary):
            return
        summary.parent.mkdir(parents=True, exist_ok=True)
        filtered = self.cache.get("filtered")
        if filtered is None:
            filtered = pd.read_csv(
                self.predictions(f"EnhancerPredictionsFull_{self.label}.tsv"), sep="\t"
            )
        enh = self.cache.get("enhancers")
        if enh is None:
            enh = pd.read_csv(self.neighborhoods("EnhancerList.txt"), sep="\t")
        gene_table = self.cache.get("genes")
        if gene_table is None:
            gene_table = pd.read_csv(self.neighborhoods("GeneList.txt"), sep="\t")
        chrom_order = list(self.chrom_sizes)
        metrics, tables = qc.prediction_metrics(filtered, chrom_order)
        cand = io.read_bed(self.candidates_file, ["chr", "start", "end"])
        if self.sorted_peaks_file.exists():
            metrics |= qc.region_metrics(io.read_peaks(self.sorted_peaks_file), cand)
        metrics |= qc.count_metrics(enh, gene_table, ["DHS", "H3K27ac", "ATAC"])
        qc.write_summary(metrics, summary)
        for name, table in tables.items():
            suffix = ".txt" if name == "EnhancerGenePairsPerChrom" else ".tsv"
            table.to_csv(self.metrics(f"{name}{suffix}"), sep="\t")
        try:
            from sce2g.abc import pl

            pl.qc_report(
                filtered,
                cand,
                chrom_order,
                self.metrics(f"QCPlots_{self.label}.pdf"),
                gamma=self.config.gamma,
                scale=self.config.scale,
            )
        except ImportError:
            log.warning("matplotlib is not installed; skipping QC plots")

    def _all_predictions(self) -> pd.DataFrame:
        pred = self.cache.get("predictions")
        if pred is not None:
            return pred
        parquet = self.predictions("EnhancerPredictionsAllPutative.parquet")
        if self.config.parquet and parquet.exists():
            return pd.read_parquet(parquet)
        parts = [pd.read_csv(self.predictions("EnhancerPredictionsAllPutative.tsv.gz"), sep="\t")]
        parts.append(
            pd.read_csv(
                self.predictions("EnhancerPredictionsAllPutativeNonExpressedGenes.tsv.gz"), sep="\t"
            )
        )
        return pd.concat(parts, ignore_index=True)

    def write_parameters(self) -> None:
        """Record versions and settings of the run."""
        params = {
            "sce2g": sce2g.__version__,
            "biosample": asdict(self.sample),
            "config": {k: v for k, v in asdict(self.config).items() if k != "biosamples"},
            "threshold": self.threshold,
        }
        with open(self.root / "parameters.json", "w") as f:
            json.dump(params, f, indent=2, default=_json_default)


def prepare_gencode(config: Config) -> None:
    """Write gene and TSS files from ``config.gencode`` and record where they come from.

    ``gencode`` is a release number, or the path or URL of a GENCODE GTF. The files are written
    once into ``<results_dir>/Reference``, named after the GTF and the gene types.
    """
    source = config.gencode
    url = reference.gencode_url(source, config.genome) if source.isdigit() else source
    gtf = reference.fetch(url) if "://" in url else Path(url)
    stem = gtf.name.removesuffix(".gz").removesuffix(".gtf") + "." + "-".join(config.gene_types)
    outdir = Path(config.results_dir) / "Reference"
    genes_file = outdir / f"{stem}.genes.bed.gz"
    tss_file = outdir / f"{stem}.tss500bp.bed.gz"
    info_file = outdir / f"{stem}.json"
    if info_file.exists():
        info = json.loads(info_file.read_text())
    else:
        outdir.mkdir(parents=True, exist_ok=True)
        genes = reference.genes_from_gtf(gtf, config.gene_types)
        io.write_bed(genes, genes_file)
        io.write_bed(reference.tss_regions(genes), tss_file)
        info = {
            "source": url,
            "sha256": _sha256(gtf),
            "gene_types": list(config.gene_types),
            "tss": "Ensembl canonical transcript, else gene record",
            "genes": len(genes),
            "duplicate_names_dropped": genes.attrs["duplicates_dropped"],
            "genes_file": str(genes_file),
            "tss_file": str(tss_file),
        }
        info_file.write_text(json.dumps(info, indent=2))
    config.genes, config.tss, config.annotation = str(genes_file), str(tss_file), info


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def run(
    config: Config,
    biosamples: Sequence[str] | None = None,
    *,
    steps: Sequence[str] = STEPS,
    force: bool = False,
) -> None:
    """Run the pipeline for the given biosamples (default: all)."""
    for name in biosamples or [b.name for b in config.biosamples]:
        Run(config, config.biosample(name), force=force).run(steps)


def _split(value) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    return [v for v in str(value).split(",") if v]


def _json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    return str(obj)
