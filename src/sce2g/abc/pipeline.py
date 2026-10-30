"""End-to-end runs from a config file.

The config and sample table are described in :func:`load_config` and :func:`read_biosamples`;
outputs in :mod:`sce2g.outputs`.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import sce2g
from sce2g import io as sce2g_io
from sce2g import outputs, predictors, reference
from sce2g.abc import activity, contact, io, peaks, predict, qc, regions, score
from sce2g.abc import signal as _signal
from sce2g.store import Store

log = logging.getLogger(__name__)

STEPS = ("peaks", "elements", "pairs", "links", "qc")
DEFAULT_THRESHOLD = 0.02


@dataclass
class Biosample:
    """One row of the biosample table."""

    name: str
    accessibility: str
    signal: dict[str, list[str]]
    hic_file: str | None = None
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
    qnorm_method: str = "rank"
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

    def __post_init__(self):
        ref = reference.load(self.genome)
        if self.gencode is not None and (self.genes or self.tss):
            raise ValueError("set either gencode or genes and tss, not both")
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


SAMPLE_COLUMNS = {"sample", "dhs", "atac", "h3k27ac", "hic", "hic_resolution", "tss", "genes",
                  "expression", "peaks"}  # fmt: skip
SECTIONS = {
    "reference": {"chrom_sizes", "exclusion_list", "genes", "tss", "gencode", "gene_types",
                  "ubiquitous_genes", "qnorm", "abc_thresholds"},
    "peaks": {"pvalue", "genome_size", "executable", "extend", "n_strongest"},
    "activity": {"use_qnorm", "qnorm_method"},
    "contact": {"gamma", "scale", "pseudocount_distance", "scale_hic_using_powerlaw",
                "include_chry"},
    "links": {"score_column", "threshold", "include_self_promoter", "only_expressed_genes"},
}  # fmt: skip


def read_biosamples(path: io.PathLike) -> list[Biosample]:
    """Read and validate a sample table; relative paths are taken from its folder.

    Columns: ``sample``, ``dhs`` or ``atac`` (comma-separated files), and optionally ``h3k27ac``,
    ``hic`` (a ``.hic`` file or URL, or a Hi-C cache directory), ``hic_resolution`` (5000),
    ``tss``, ``genes``, ``expression`` and ``peaks``.
    """
    root = Path(path).parent
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    unknown = set(table.columns) - SAMPLE_COLUMNS
    if unknown:
        raise ValueError(f"{path}: unknown columns {sorted(unknown)}")
    if table["sample"].duplicated().any():
        raise ValueError(f"{path}: sample names must be unique")

    def files(value) -> list[str]:
        return [v if "://" in v else str(root / v) for v in _split(value)]

    def file(value) -> str | None:
        return (files(value) or [None])[0]

    out = []
    for row in table.to_dict("records"):
        name = row["sample"]
        dhs, atac = files(row.get("dhs")), files(row.get("atac"))
        if bool(dhs) == bool(atac):
            raise ValueError(f"{name}: give exactly one of dhs or atac")
        accessibility = "DHS" if dhs else "ATAC"
        signal = {accessibility: dhs or atac}
        if files(row.get("h3k27ac")):
            signal["H3K27ac"] = files(row.get("h3k27ac"))
        resolution = int(row.get("hic_resolution") or 5000)
        if row.get("hic") and resolution != 5000:
            raise ValueError(f"{name}: only 5 kb Hi-C resolution is supported")
        out.append(
            Biosample(
                name=name,
                accessibility=accessibility,
                signal=signal,
                hic_file=file(row.get("hic")),
                hic_resolution=resolution,
                tss=file(row.get("tss")),
                genes=file(row.get("genes")),
                expression=files(row.get("expression")),
                peaks=file(row.get("peaks")),
            )
        )
    return out


def load_config(path: io.PathLike) -> Config:
    """Read a ``config.yaml``; relative paths are taken from its folder.

    Keys: ``samples`` (see :func:`read_biosamples`), ``results_dir``, ``threads`` and the sections
    ``reference``, ``peaks``, ``activity``, ``contact`` and ``links`` (see the pipeline
    documentation). Legacy ABC configs are converted with ``sce2g convert-config``.
    """
    import yaml

    root = Path(path).parent
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    unknown = set(raw) - {"samples", "results_dir", "threads", *SECTIONS}
    for section, keys in SECTIONS.items():
        unknown |= {f"{section}.{k}" for k in set(raw.get(section) or {}) - keys}
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    ref, macs, act, con, links = (raw.get(s) or {} for s in SECTIONS)
    if act.get("qnorm_method", "rank") not in activity.QNORM_METHODS:
        raise ValueError(f"{path}: activity.qnorm_method must be one of {activity.QNORM_METHODS}")

    def file(value) -> str | None:
        return None if value is None else str(root / value)

    gencode = ref.get("gencode")
    if gencode is not None and not str(gencode).isdigit() and "://" not in str(gencode):
        gencode = file(gencode)
    return Config(
        biosamples=read_biosamples(root / raw["samples"]),
        results_dir=str(root / raw.get("results_dir", "results")),
        chrom_sizes=file(ref.get("chrom_sizes")),
        exclusion_list=file(ref.get("exclusion_list")),
        genes=file(ref.get("genes")),
        tss=file(ref.get("tss")),
        gencode=None if gencode is None else str(gencode),
        gene_types=tuple(_split(ref.get("gene_types", reference.GENE_TYPES))),
        ubiquitous_genes=file(ref.get("ubiquitous_genes")),
        qnorm=file(ref.get("qnorm")),
        use_qnorm=act.get("use_qnorm", True),
        qnorm_method=act.get("qnorm_method", "rank"),
        thresholds=file(ref.get("abc_thresholds")),
        macs_pvalue=macs.get("pvalue", 0.1),
        macs_genome_size=str(macs.get("genome_size", "hs")),
        macs_executable=macs.get("executable", "macs3"),
        threads=raw.get("threads"),
        peak_extend=macs.get("extend", 250),
        n_strongest_peaks=macs.get("n_strongest", 150_000),
        gamma=con.get("gamma", contact.DEFAULT_GAMMA),
        scale=con.get("scale", contact.DEFAULT_SCALE),
        pseudocount_distance=con.get("pseudocount_distance", 5000),
        scale_hic_using_powerlaw=con.get("scale_hic_using_powerlaw", True),
        include_chry=con.get("include_chry", False),
        score_column=links.get("score_column", "abc_score"),
        threshold=links.get("threshold"),
        include_self_promoter=links.get("include_self_promoter", True),
        only_expressed_genes=links.get("only_expressed_genes", False),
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
        self._signals = None
        self._loaded: dict[str, _signal.Source] = {}
        self._genes = None
        self.cache: dict[str, pd.DataFrame] = {}
        self.ran = False

    def file(self, name: str) -> Path:
        """Output file ``name`` (see :mod:`sce2g.outputs`)."""
        return self.root / name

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

    def table(self, name: str) -> pd.DataFrame:
        """Output table ``name`` (``peaks``, ``elements``, ``genes``, ``pairs``, ``links``)."""
        if name not in self.cache:
            if name == "peaks":
                self.cache[name] = io.read_peaks(self.file("peaks.narrowPeak.gz"))
            elif name == "links":
                self.cache[name] = pd.read_csv(self.file("links/abc.tsv.gz"), sep="\t")
            else:
                self.cache[name] = pd.read_parquet(self.file(f"{name}.parquet"))
        return self.cache[name]

    def _todo(self, *names: str) -> bool:
        todo = self.force or not all(self.file(n).exists() for n in names)
        self.ran |= todo
        return todo

    # steps
    def run(self, steps: Sequence[str] = STEPS) -> None:
        """Run ``steps`` in pipeline order; provenance is updated when a step ran."""
        unknown = set(steps) - set(STEPS)
        if unknown:
            raise ValueError(f"unknown steps {sorted(unknown)}; steps are {', '.join(STEPS)}")
        self.root.mkdir(parents=True, exist_ok=True)
        if self.config.gencode is not None and self.config.annotation is None:
            prepare_gencode(self.config)
        for step in STEPS:
            if step in steps:
                log.info("%s: %s", self.sample.name, step)
                getattr(self, f"step_{step}")()
        if self.ran:
            self.write_provenance()

    def step_peaks(self) -> None:
        """Call peaks on the accessibility files (or read the given ones)."""
        if not self._todo("peaks.narrowPeak.gz"):
            return
        if self.sample.peaks:
            table = io.read_peaks(self.sample.peaks)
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
                self._loaded[str(accessibility[0])] = _signal.read_fragments(frags)["all"]
            else:
                with tempfile.TemporaryDirectory(dir=self.root) as workdir:
                    table = peaks.call(accessibility, workdir, **options)
        table = regions.prepare_peaks(table, self.chrom_sizes)
        outputs.write_peaks(table, self.root)
        self.cache["peaks"] = table

    def step_elements(self) -> None:
        """Candidate elements and genes, with their signal and activity."""
        if not self._todo("elements.parquet", "genes.parquet"):
            return
        sample = self.sample
        cand = regions.candidates(
            self.table("peaks"),
            self.signals[sample.accessibility],
            self.chrom_sizes,
            exclusion_list=self.config.exclusion_list,
            include=sample.tss or self.config.tss,
            n_strongest=self.config.n_strongest_peaks,
            extend=self.config.peak_extend,
        )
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
            qnorm_method=self.config.qnorm_method,
        )
        enh.to_parquet(self.file("elements.parquet"), compression="zstd")
        gene_table.to_parquet(self.file("genes.parquet"), compression="zstd")
        self.cache["elements"], self.cache["genes"] = enh, gene_table
        self._signals, self._loaded = None, {}  # later steps do not read signals

    def step_pairs(self) -> None:
        """Score all element-gene pairs."""
        if not self._todo("pairs.parquet"):
            return
        sample = self.sample
        hic = (
            contact.HiC(sample.hic_file, resolution=sample.hic_resolution)
            if sample.hic_file
            else None
        )
        pred = predict.run(
            self.table("elements"),
            self.table("genes"),
            accessibility=sample.accessibility,
            hic=hic,
            gamma=self.config.gamma,
            scale=self.config.scale,
            scale_hic_using_powerlaw=self.config.scale_hic_using_powerlaw,
            pseudocount_distance=self.config.pseudocount_distance,
            include_chry=self.config.include_chry,
        )
        inputs = predictors.Inputs(
            pred, elements=self.table("elements"), genes=self.table("genes"),
            tss=io.read_bed(sample.tss or self.config.tss), chrom_sizes=self.chrom_sizes,
        )  # fmt: skip
        Store.create(self.root, inputs, {"biosample": sample.name})
        self.cache["pairs"] = pd.read_parquet(self.file("pairs.parquet"))

    def step_links(self) -> None:
        """Threshold the pairs."""
        if not self._todo("links/abc.tsv.gz"):
            return
        cfg = self.config
        links = score.filter_predictions(
            self.table("pairs"),
            self.threshold,
            score_column=cfg.score_column,
            include_self_promoter=cfg.include_self_promoter,
            only_expressed_genes=cfg.only_expressed_genes,
        )
        outputs.write_links(links, cfg.score_column, self.file("links/abc"), threads=cfg.threads)
        self.cache["links"] = links

    def step_qc(self) -> None:
        """Write QC metrics."""
        if not self._todo("qc.tsv.gz"):
            return
        assays = ["DHS", "H3K27ac", "ATAC"]
        metrics = {"sample": self.sample.name, "threshold": self.threshold}
        metrics |= qc.region_metrics(self.table("peaks"), self.table("elements"))
        metrics |= qc.count_metrics(self.table("elements"), self.table("genes"), assays)
        metrics |= qc.link_metrics(self.table("links"), list(self.chrom_sizes))
        sce2g_io.write_table(pd.DataFrame([metrics]), self.file("qc.tsv.gz"))

    def write_provenance(self) -> None:
        """Record versions and settings of the run in ``provenance.json`` (kept with the store's)."""
        path = self.file("provenance.json")
        params = json.loads(path.read_text()) if path.exists() else {}
        params |= {
            "sce2g": sce2g.__version__,
            "biosample": asdict(self.sample),
            "config": {k: v for k, v in asdict(self.config).items() if k != "biosamples"},
            "threshold": self.threshold,
        }
        path.write_text(json.dumps(params, indent=1, default=_json_default) + "\n")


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
        # parallel runs (job arrays) may build the same files: each writes its own and renames
        outdir.mkdir(parents=True, exist_ok=True)
        genes = reference.genes_from_gtf(gtf, config.gene_types)
        _write_atomic(genes_file, lambda p: io.write_bed(genes, p))
        _write_atomic(tss_file, lambda p: io.write_bed(reference.tss_regions(genes), p))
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
        _write_atomic(info_file, lambda p: p.write_text(json.dumps(info, indent=2)))
    config.genes, config.tss, config.annotation = str(genes_file), str(tss_file), info


def _write_atomic(path: Path, write) -> None:
    tmp = path.with_name(f".{os.getpid()}.{path.name}")
    write(tmp)
    tmp.replace(path)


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
    selected = [
        config.biosample(name) for name in biosamples or [b.name for b in config.biosamples]
    ]
    for biosample in selected:
        Run(config, biosample, force=force).run(steps)


def _split(value) -> list[str]:
    items = (value or "").split(",") if isinstance(value, str) or value is None else value
    return [v for v in items if v]


def _json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    return str(obj)
