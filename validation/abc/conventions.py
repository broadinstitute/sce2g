"""Effect of changing legacy method conventions on genome-wide K562 predictions."""

import json
import os
import sys
from array import array
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pysam

from sce2g import reference
from sce2g.abc import activity, io, predict, score
from sce2g.abc import signal as sig

ROOT = (
    Path(os.environ.get("ABC_WORK", f"/scratch/{os.environ['USER']}/abc-model"))
    / "bench"
    / "genome"
)
DATA = ROOT / "data"
CAND = ROOT / "new" / "K562" / "Peaks" / "macs2_peaks.narrowPeak.sorted.candidateRegions.bed"
THRESHOLD = 0.017
ref = reference.load("hg38")
sizes = io.read_chrom_sizes(ref.chrom_sizes)
cand = io.read_bed(CAND, ["chr", "start", "end"])
files = {"DHS": [DATA / "ENCFF860XAE.sorted.bam"], "H3K27ac": [DATA / "ENCFF790GFL.sorted.bam"]}
genes_raw = io.read_genes(ref.genes)
ubiquitous = io.read_gene_list(ref.ubiquitous_genes)


def filtered_bam(path):
    """Reads without unmapped, secondary, QC-fail, duplicate or supplementary flags."""
    by_start, by_end, total = {}, {}, 0
    with pysam.AlignmentFile(str(path)) as bam:
        for chrom in bam.references:
            s, e = array("q"), array("q")
            for read in bam.fetch(chrom):
                if read.flag & 0xF04:
                    continue
                s.append(read.reference_start)
                e.append(max(read.reference_end, read.reference_start + 1))
            if s:
                by_start[chrom] = np.sort(np.frombuffer(s, np.int64))
                by_end[chrom] = np.sort(np.frombuffer(e, np.int64))
                total += len(s)
    return sig.Reads(Path(path).name, by_start, by_end, float(total))


def run(signals, *, genes=None, include_chry=False):
    genes = activity.prepare_genes(genes_raw, sizes) if genes is None else genes
    gene_table = activity.genes(genes, signals, sizes, accessibility="DHS", ubiquitous=ubiquitous)
    enh = activity.enhancers(cand, signals, genes, sizes, accessibility="DHS", qnorm=ref.qnorm)
    pred = predict.run(enh, gene_table, accessibility="DHS", include_chry=include_chry)
    return pred, gene_table


def summarize(name, pred, base, base_genes, gene_table):
    hits = score.filter_predictions(pred, THRESHOLD)
    key = ["chr", "start", "end", "TargetGene"]
    a = set(map(tuple, hits[key].to_numpy().tolist()))
    b = set(map(tuple, base[key].to_numpy().tolist()))
    merged = base[[*key, "ABC.Score"]].merge(pred[[*key, "ABC.Score"]], on=key, how="left")
    delta = (merged["ABC.Score_y"] - merged["ABC.Score_x"]).abs()
    expressed = gene_table.set_index("name")["PromoterActivityQuantile"].ge(0.3)
    base_expressed = base_genes.set_index("name")["PromoterActivityQuantile"].ge(0.3)
    common = expressed.index.intersection(base_expressed.index)
    out = {
        "variant": name,
        "predictions": len(a),
        "baseline": len(b),
        "shared": len(a & b),
        "jaccard": round(len(a & b) / len(a | b), 4),
        "genes_with_changed_predictions": len({k[3] for k in a ^ b}),
        "median_abs_score_change": float(np.nanmedian(delta)),
        "max_abs_score_change": float(np.nanmax(delta)),
        "expressed_calls_changed": int((expressed[common] != base_expressed[common]).sum()),
        "chrX_prediction_change": len({k for k in a if k[0] == "chrX"})
        - len({k for k in b if k[0] == "chrX"}),
        "chrY_predictions": len({k for k in a if k[0] == "chrY"}),
    }
    print(json.dumps(out), flush=True)
    return out


signals = activity.load_signals({k: [str(p) for p in v] for k, v in files.items()})
base_pred, base_genes = run(signals)
base = score.filter_predictions(base_pred, THRESHOLD)
results = [summarize("baseline", base_pred, base, base_genes, base_genes)]

genes = activity.prepare_genes(genes_raw, sizes)
genes["tss"] = genes["start"].where(genes["strand"] != "-", genes["end"] - 1)
pred, gt = run(signals, genes=genes)
results.append(summarize("minus-strand TSS at end - 1", pred, base, base_genes, gt))

with mock.patch.object(sig, "count", lambda s, r, double_sex_chromosomes=True: s.count(r)):
    pred, gt = run(signals)
results.append(summarize("no chrX/chrY doubling", pred, base, base_genes, gt))

pred, gt = run(signals, include_chry=True)
results.append(summarize("chrY scored", pred, base, base_genes, gt))

original = score.compute


def exclude_self(pred, terms, prefix="ABC", *, adjust_self_promoters=True):
    out = original(pred, terms, prefix, adjust_self_promoters=False)
    numerator = out[f"{prefix}.Score.Numerator"].where(~out["isSelfPromoter"].astype(bool), 0.0)
    total = numerator.groupby([out["TargetGene"], out["TargetGeneTSS"]]).transform("sum")
    out[f"{prefix}.Score"] = out[f"{prefix}.Score.Numerator"] / total
    if adjust_self_promoters:
        out.loc[out["isSelfPromoter"].to_numpy(bool), f"{prefix}.Score"] = 1.0
    return out


with (
    mock.patch.object(score, "compute", exclude_self),
    mock.patch("sce2g.abc.predict._score.compute", exclude_self),
):
    pred, gt = run(signals)
results.append(summarize("self-promoters excluded from denominator", pred, base, base_genes, gt))

dedup = {k: [filtered_bam(p) for p in v] for k, v in files.items()}
dedup = {"H3K27ac": dedup["H3K27ac"], "DHS": dedup["DHS"]}
pred, gt = run(dedup)
results.append(summarize("duplicates and secondary alignments removed", pred, base, base_genes, gt))

pd.DataFrame(results).to_csv(
    sys.argv[1] if len(sys.argv) > 1 else "conventions.tsv", sep="\t", index=False
)
