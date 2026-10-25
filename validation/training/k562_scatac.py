"""Genome-wide scATAC training test on K562 fragments: predict, train on CRISPR, compare.

python k562_scatac.py OUTDIR CRISPR FRAGMENTS... (fragment files are pooled, barcodes prefixed)
"""

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from abcmodel import io
from abcmodel import reference as abc_reference

from sce2g import elements, model, predict, train

MODEL = "scATAC_powerlaw_v3"


def peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def benchmark(scores: pd.DataFrame, crispr: pd.DataFrame, tss: pd.DataFrame, column: str) -> dict:
    """AUPRC and precision at 70 % recall of ``column`` on CRISPR pairs within 1 Mb (missing: 0)."""
    table = pd.DataFrame(
        {
            "feature": [column],
            "input_col": [column],
            "aggregate_function": ["max"],
            "fill_value": [0],
        }
    )
    merged, missing = train.crispr_overlap(scores, crispr, table, tss)
    pairs = pd.concat([merged, missing.assign(**{column: 0.0})], ignore_index=True)
    pairs = pairs[pairs["Regulated"].notna()]
    mid = (pairs["chromStart"] + pairs["chromEnd"]) / 2
    pairs = pairs[np.abs(mid - pairs["startTSS"]) < 1_000_000]
    y = pairs["Regulated"].astype(bool).astype(int).to_numpy()
    s = pairs[column].fillna(0).to_numpy()
    return {
        "pairs": len(pairs), "positives": int(y.sum()),
        "AUPRC": train.auprc(y, s), "precision_at_70_recall": train.precision_at_recall(y, s),
    }  # fmt: skip


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message} (peak RSS {peak_gb():.1f} GB)", flush=True)


def main(outdir, crispr_path, *fragment_files):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    sizes = io.read_chrom_sizes(abc_reference.load("hg38").chrom_sizes)
    t = time.perf_counter()
    parts = []
    for i, path in enumerate(fragment_files):
        f = elements.read_fragments(path, sizes)
        parts.append(
            elements.Fragments(
                f.chroms,
                f.starts,
                f.ends,
                np.char.add(f"r{i}_", f.barcodes.astype(str)).astype(object),
            )
        )
    frags = elements.Fragments(
        *(
            np.concatenate([getattr(p, a) for p in parts])
            for a in ("chroms", "starts", "ends", "barcodes")
        )
    )
    report["fragments"] = len(frags)
    report["cells"] = len(pd.unique(frags.barcodes))
    report["read_s"] = time.perf_counter() - t
    log(f"read {report['fragments']} fragments, {report['cells']} barcodes")
    t = time.perf_counter()
    result = predict.cluster(frags, name="K562_ENCODE_scATAC", models=[MODEL], threads=8)
    report["predict_s"] = time.perf_counter() - t
    report["pairs"] = len(result.features)
    report["peak_rss_gb_after_predict"] = peak_gb()
    log(f"predicted {report['pairs']} pairs in {report['predict_s']:.0f} s")
    result.features.to_parquet(out / "genomewide_features.parquet")
    crispr = train.read_crispr(crispr_path)
    tss = io.read_genes(abc_reference.load("hg38").tss)
    shipped = model.Model.load(MODEL)
    report["shipped"] = benchmark(result.predictions[MODEL], crispr, tss, "E2G.Score")
    merged, _ = train.crispr_overlap(result.features, crispr, shipped.feature_table, tss)
    data = train.for_training(merged, tss)
    t = time.perf_counter()
    fit = train.fit(data, shipped.feature_table)
    report["fit_s"] = time.perf_counter() - t
    log(f"fitted on {len(data)} CRISPR pairs")
    held_out = fit.predictions[fit.predictions["E2G.Score"].notna()]
    y = held_out["Regulated"].astype(bool).astype(int)
    report["training"] = {
        "pairs": len(data), "positives": int(data["Regulated"].astype(bool).sum()),
        "AUPRC_cv": train.auprc(y, held_out["E2G.Score"]),
        "precision_at_70_recall_cv": train.precision_at_recall(y, held_out["E2G.Score"]),
        "threshold_70_recall": train.threshold_at_recall(y, held_out["E2G.Score"]),
    }  # fmt: skip
    report["coefficients"] = pd.DataFrame(
        {"feature": shipped.features, "shipped": shipped.coef, "fitted": fit.coef}
    ).to_dict("records")
    report["intercept"] = {"shipped": shipped.intercept, "fitted": fit.intercept}
    fit.predictions.to_csv(out / "training_predictions.tsv.gz", sep="\t", index=False)
    report["peak_rss_gb"] = peak_gb()
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    print(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:])
