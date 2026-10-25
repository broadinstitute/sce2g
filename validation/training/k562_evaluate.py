"""Feature store and evaluation on genome-wide K562 fragments: baseline vs added predictors.

python k562_evaluate.py OUTDIR CRISPR FRAGMENTS
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sce2g import evaluate, predict, reference, train
from sce2g.abc import io
from sce2g.features import GENE
from sce2g.store import Store

BASELINE = ["n_tss_between", "promoter_atac_rpkm_quantile", "n_nearby_elements", "gene_is_ubiquitous_uniform",
            "n_elements_between", "abc_score"]  # fmt: skip


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def main(outdir, crispr_path, fragments):
    out = Path(outdir)
    path = out / "store"
    if not (path / "provenance.json").exists():
        t = time.perf_counter()
        predict.cluster(
            fragments,
            name="K562_ENCODE_scATAC",
            models=["scATAC_powerlaw_v3"],
            store=path,
            threads=8,
        )
        log(f"store built in {time.perf_counter() - t:.0f} s")
    store = Store(path)
    genes = pd.read_parquet(path / "pairs.parquet", columns=[GENE])[GENE].drop_duplicates()
    noise = pd.DataFrame(
        {GENE: genes, "random_gene_score": np.random.default_rng(0).random(len(genes))}
    )
    store.add_features(noise, "random_gene_score", fill=0.0)
    sets = {
        "scATAC_v3 features": BASELINE,
        "+ distance": [*BASELINE, "distance"],
        "+ nearby_activity": [*BASELINE, "nearby_activity"],
        "+ random gene score": [*BASELINE, "random_gene_score"],
    }
    tss = io.read_genes(reference.load().tss)
    t = time.perf_counter()
    table = evaluate.from_stores([store], train.read_crispr(crispr_path), tss, sets)
    log(f"evaluated {len(sets)} sets in {time.perf_counter() - t:.0f} s")
    table.to_csv(out / "evaluation.tsv", sep="\t", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(table.drop(columns="coefficients").round(4).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
