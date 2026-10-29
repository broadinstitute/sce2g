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

from sce2g import elements, evaluate, model, predict, reference, train
from sce2g.abc import io

MODEL = "scATAC_powerlaw_v3"


def peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message} (peak RSS {peak_gb():.1f} GB)", flush=True)


def main(outdir, crispr_path, *fragment_files):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    sizes = io.read_chrom_sizes(reference.load().chrom_sizes)
    t = time.perf_counter()
    parts = [elements.read_fragments(path, sizes) for path in fragment_files]
    chroms = pd.Index(pd.unique(np.concatenate([p.chroms for p in parts])))
    offsets = np.cumsum([0] + [len(p.barcodes) for p in parts])
    frags = elements.Fragments(
        "pooled",
        np.concatenate(
            [chroms.get_indexer(p.chroms).astype(np.int32)[p.chrom_codes] for p in parts]
        ),
        chroms.to_numpy(dtype=object),
        np.concatenate([p.starts for p in parts]),
        np.concatenate([p.ends for p in parts]),
        np.concatenate(
            [p.barcode_codes + np.int32(o) for p, o in zip(parts, offsets[:-1], strict=True)]
        ),
        np.concatenate([f"r{i}_" + p.barcodes.astype(object) for i, p in enumerate(parts)]),
    )
    del parts
    report["fragments"] = len(frags)
    report["cells"] = int(np.count_nonzero(np.bincount(frags.barcode_codes)))
    report["read_s"] = time.perf_counter() - t
    log(f"read {report['fragments']} fragments, {report['cells']} barcodes")
    t = time.perf_counter()
    result = predict.cluster(frags, name="K562_ENCODE_scATAC", models=[MODEL], threads=8)
    report["predict_s"] = time.perf_counter() - t
    features = result.predictions[MODEL]
    report["pairs"] = len(features)
    report["peak_rss_gb_after_predict"] = peak_gb()
    log(f"predicted {report['pairs']} pairs in {report['predict_s']:.0f} s")
    features.to_parquet(out / "genomewide_features.parquet")
    crispr = train.read_crispr(crispr_path)
    tss = io.read_genes(reference.load().tss)
    shipped = model.Model.load(MODEL)
    pairs = evaluate.crispr_scores(features, crispr, tss, ["e2g_score"])
    shipped_row = evaluate.benchmark(pairs, ["e2g_score"]).iloc[0]
    report["shipped"] = {
        "pairs": int(shipped_row["pairs"]), "positives": int(shipped_row["positives"]),
        "AUPRC": shipped_row["AUPRC"], "precision_at_70_recall": shipped_row["precision"],
    }  # fmt: skip
    merged, _ = train.crispr_overlap(features, crispr, shipped.feature_table, tss)
    data = train.for_training(merged, tss)
    t = time.perf_counter()
    fit = train.fit(data, shipped.feature_table)
    report["fit_s"] = time.perf_counter() - t
    log(f"fitted on {len(data)} CRISPR pairs")
    held_out = fit.predictions[fit.predictions["e2g_score"].notna()]
    y = held_out["Regulated"].astype(bool).astype(int)
    report["training"] = {
        "pairs": len(data), "positives": int(data["Regulated"].astype(bool).sum()),
        "AUPRC_cv": train.auprc(y, held_out["e2g_score"]),
        "precision_at_70_recall_cv": train.precision_at_recall(y, held_out["e2g_score"]),
        "threshold_70_recall": train.threshold_at_recall(y, held_out["e2g_score"]),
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
