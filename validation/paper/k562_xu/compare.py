"""PLAN.md 1.3 (compare): sce2g's K562 Xu run (stages.py) against the paper's tables, stage by stage.

python compare.py ROOT RUN_DIR OUT

Elements, peak-gene pairs and Kendall correlations, RNA metrics, then every feature and score
column of the predictions, then the CRISPR benchmark. Differing rows are written to OUT for the
follow-up.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark import CRISPR, RUN

from sce2g import evaluate, legacy, reference, train
from sce2g.abc import io
from sce2g.store import Store

CLUSTER = "K562_Xu_pl"
MODELS = ("multiome_powerlaw_v3", "scATAC_powerlaw_v3")
PAIR = ["chr", "start", "end", "gene_id"]
# columns compared per pair (sce2g names); scores are compared per model
COLUMNS = [
    "distance", "promoter_atac_rpkm_quantile", "element_atac_normalized", "abc_score",
    "n_elements_between", "n_tss_between", "n_nearby_elements", "gene_is_ubiquitous_uniform",
    "rna_mean_log_norm", "rna_tpm", "rna_pct_cells", "kendall", "arc_e2g_score",
]  # fmt: skip
SCORES = ["e2g_score", "e2g_score_cv", "e2g_score_qnorm", "e2g_score_cv_qnorm"]
RNA = {
    "mean_log_normalized_rna": "rna_mean_log_norm",
    "RnaDetectedPercent": "rna_pct_cells",
    "RnaPseudobulkTPM": "rna_tpm",
}


def regions(df: pd.DataFrame) -> set:
    return set(zip(df["chr"], df["start"], df["end"], strict=True))


def differences(both: pd.DataFrame, column: str, out: Path, name: str) -> dict:
    """How ``column`` of sce2g (``_sce2g``) differs from the paper's (``_paper``) on shared rows."""
    ours, theirs = both[f"{column}_sce2g"], both[f"{column}_paper"]
    a, b = ours.to_numpy(np.float64), theirs.to_numpy(np.float64)
    nan = np.isnan(a) | np.isnan(b)
    same = np.isclose(a, b, rtol=1e-6, atol=1e-9) | (np.isnan(a) & np.isnan(b))
    diff = np.abs(a - b)
    differ = both[~same]
    if len(differ):
        differ.head(100_000).to_csv(out / f"differ_{name}_{column}.tsv.gz", sep="\t", index=False)
    return {
        "table": name, "column": column, "rows": len(both), "differ": int((~same).sum()),
        "nan_sce2g": int(np.isnan(a).sum()), "nan_paper": int(np.isnan(b).sum()),
        "max_abs_diff": float(np.nanmax(diff[~nan])) if (~nan).any() else np.nan,
        "spearman": float(pd.Series(a[~nan]).corr(pd.Series(b[~nan]), method="spearman")),
    }  # fmt: skip


def main(root, run, out):
    root, run, out = Path(root), Path(run), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paper = root / RUN / CLUSTER
    store = Store(run / "store")
    genes = io.read_genes(reference.load().tss)
    by_name = genes.drop_duplicates("gene_name").set_index("gene_name")["gene_id"]
    rows = []

    # 1. candidate elements
    ours = regions(pd.read_parquet(run / "store" / "elements.parquet"))
    theirs = regions(
        io.read_bed(paper / "Peaks" / "macs2_peaks.narrowPeak.sorted.candidateRegions.bed")
    )
    print(f"1. elements: sce2g {len(ours)}, paper {len(theirs)}, shared {len(ours & theirs)}")

    # 2. peak-gene pairs, Kendall and RNA metrics
    kendall = pd.read_parquet(run / "store" / "kendall.parquet")
    old = pd.read_csv(paper / "Kendall" / "Pairs.Kendall.tsv.gz", sep="\t")
    old["gene_id"] = by_name.reindex(old["TargetGene"]).to_numpy()
    print(f"2. Kendall pairs: sce2g {len(kendall)}, paper {len(old)} "
          f"({int(old['gene_id'].isna().sum())} paper rows without a gene ID)")  # fmt: skip
    both = kendall.merge(old.rename(columns={"Kendall": "kendall"}), on=PAIR,
                         suffixes=("_sce2g", "_paper"), how="outer", indicator=True)  # fmt: skip
    print(f"   {both['_merge'].value_counts().to_dict()}")
    both[both["_merge"] != "both"].to_csv(
        out / "kendall_pairs_unshared.tsv.gz", sep="\t", index=False
    )
    rows.append(differences(both[both["_merge"] == "both"], "kendall", out, "kendall"))
    gene_table = pd.read_parquet(run / "store" / "genes.parquet")
    old_genes = old.drop_duplicates("gene_id").dropna(subset=["gene_id"]).rename(columns=RNA)
    rna = gene_table.merge(old_genes[["gene_id", *RNA.values()]], on="gene_id",
                           suffixes=("_sce2g", "_paper"))  # fmt: skip
    print(f"   genes with RNA metrics in both: {len(rna)}")
    for column in RNA.values():
        rows.append(differences(rna, column, out, "genes"))

    # 3. predictions, per pair
    params = {"anchor": "far"}
    ours = store.inputs_table(COLUMNS, params)
    for name in MODELS:
        scores = pd.read_parquet(run / f"predictions_{name}.parquet", columns=[*PAIR, *SCORES])
        mine = ours.merge(scores, on=PAIR, how="inner", validate="1:1")
        path = paper / name / "encode_e2g_predictions.tsv.gz"
        header = pd.read_csv(path, sep="\t", nrows=0).columns
        usecols = [c for c in header if legacy.column(c) in [*PAIR, *COLUMNS, *SCORES]]
        theirs = legacy.rename(pd.read_csv(path, sep="\t", usecols=usecols, engine="pyarrow"))
        both = mine.merge(theirs, on=PAIR, how="outer", suffixes=("_sce2g", "_paper"),
                          indicator=True)  # fmt: skip
        print(f"3. {name} pairs: {both['_merge'].value_counts().to_dict()}")
        both[both["_merge"] != "both"][[*PAIR, "_merge"]].to_csv(
            out / f"pairs_unshared_{name}.tsv.gz", sep="\t", index=False
        )
        shared = both[both["_merge"] == "both"]
        for column in [c for c in [*COLUMNS, *SCORES] if f"{c}_paper" in shared]:
            rows.append(differences(shared, column, out, name))

    table = pd.DataFrame(rows)
    table.to_csv(out / "columns.tsv", sep="\t", index=False)
    print(table.to_string(index=False))

    # 4. CRISPR benchmark of sce2g's predictions
    crispr = train.read_crispr(root / CRISPR)
    tables = []
    for name in MODELS:
        pred = pd.read_parquet(run / f"predictions_{name}.parquet")
        pairs = evaluate.crispr_scores(pred, crispr, genes, ["e2g_score_cv_qnorm"])
        tables.append(evaluate.benchmark(pairs, ["e2g_score_cv_qnorm"]).assign(model=name))
    bench = pd.concat(tables, ignore_index=True)
    bench.to_csv(out / "benchmark.tsv", sep="\t", index=False)
    print("4. benchmark (paper: multiome 0.6255 / 0.550, ATAC 0.5870 / 0.518)")
    print(bench[["model", "AUPRC", "AUPRC_low", "AUPRC_high", "precision"]].to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
