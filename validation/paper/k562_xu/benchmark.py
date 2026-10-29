"""PLAN.md 1.1: the scE2G paper's K562 Xu CRISPR benchmark, recomputed with sce2g.

python benchmark.py ROOT OUT

ROOT holds Projects/ and Users/ as /oak/stanford/groups/engreitz on Sherlock. Checks, in order:
the metric on the paper's own merged pairs, the CRISPR pair set, the overlap of the paper's
genome-wide predictions with each pair, and the AUPRCs.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sce2g import evaluate, legacy, reference, train
from sce2g.abc import io

RUN = "Users/sheth/scE2G_temp/scE2G/results/2025_0318_5x_K562_fix_gene_matching"
PAPER = "Projects/scE2G/data/CRISPR_benchmarking/sc.250425_2.K562.Xu.cv"
CRISPR = (
    "Users/sheth/scE2G_temp/scE2G/resources/"
    "EPCrisprBenchmark_ensemble_data_GRCh38.intGENCODEv43.tsv.gz"
)
# paper predictor: predictions file (model folder) and sce2g column
PREDICTORS = {
    "scE2G_multiome.E2G.Score.cv.qnorm": ("multiome_powerlaw_v3", "e2g_score_cv_qnorm"),
    "scE2G_ATAC.E2G.Score.cv.qnorm": ("scATAC_powerlaw_v3", "e2g_score_cv_qnorm"),
    "ARC.ARC.E2G.Score": ("multiome_powerlaw_v3", "arc_e2g_score"),
    "Kendall.Kendall": ("multiome_powerlaw_v3", "kendall"),
    "scATAC_ABC.ABC.Score": ("multiome_powerlaw_v3", "abc_score"),
}
LEGACY = {
    "e2g_score_cv_qnorm": "E2G.Score.cv.qnorm",
    "arc_e2g_score": "ARC.E2G.Score",
    "kendall": "Kendall",
    "abc_score": "ABC.Score",
}
KEY = ["dataset", "name"]


def paper(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The paper's merged pairs (one row per pair, one column per predictor) and its summary."""
    merged = pd.read_csv(
        root / PAPER / "expt_pred_merged_annot.txt.gz",
        sep="\t",
        usecols=[*KEY, "Regulated", "pred_uid", "pred_value"],
    )
    wide = merged.pivot_table(index=KEY, columns="pred_uid", values="pred_value", aggfunc="first")
    regulated = merged.drop_duplicates(KEY).set_index(KEY)["Regulated"]
    wide.insert(0, "Regulated", regulated.reindex(wide.index).astype(bool))
    summary = pd.read_csv(root / PAPER / "performance_summary.txt", sep="\t")
    return wide.reset_index(), summary.set_index("pred_uid")


def predictions(root: Path, cluster: str, folder: str, columns: list[str]) -> pd.DataFrame:
    """Genome-wide predictions of the paper run, with sce2g names."""
    path = root / RUN / cluster / folder / "encode_e2g_predictions.tsv.gz"
    usecols = ["chr", "start", "end", "TargetGene", "TargetGeneEnsembl_ID"]
    usecols += [LEGACY[c] for c in columns]
    return legacy.rename(pd.read_csv(path, sep="\t", usecols=usecols, engine="pyarrow"))


def main(root, out):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    wide, summary = paper(root)
    y = wide["Regulated"].to_numpy()
    print(f"paper pairs: {len(wide)}, positives {int(y.sum())}")

    rows = []
    for uid in PREDICTORS:
        s = wide[uid].to_numpy()
        rows.append(
            {
                "predictor": uid,
                "AUPRC_paper": summary.loc[uid, "AUPRC"],
                "AUPRC_sce2g": evaluate.benchmark_auprc(y, s),
                "precision_paper": summary.loc[uid, "PrecMinSens"],
                "precision_sce2g": evaluate.benchmark_precision(y, s),
            }
        )
    metric = pd.DataFrame(rows)
    metric.to_csv(out / "metric.tsv", sep="\t", index=False)
    print("\n1. metric on the paper's merged pairs\n" + metric.to_string(index=False))

    crispr = train.read_crispr(root / CRISPR)
    genes = io.read_genes(reference.load().tss)
    ours = {}
    for folder in dict.fromkeys(f for f, _ in PREDICTORS.values()):
        columns = [c for f, c in PREDICTORS.values() if f == folder]
        pred = predictions(root, "K562_Xu_pl", folder, columns)
        ours[folder] = evaluate.crispr_scores(pred, crispr, genes, columns).set_index(KEY)
        print(f"{folder}: {len(pred)} predicted pairs, {len(ours[folder])} CRISPR pairs")

    paper_keys = set(map(tuple, wide[KEY].to_numpy()))
    for folder, table in ours.items():
        keys = set(table.index)
        print(
            f"\n2. pair set ({folder}): {len(keys)} pairs, {int(table['Regulated'].sum())} "
            f"positive; only sce2g {len(keys - paper_keys)}, only paper {len(paper_keys - keys)}"
        )

    print("\n3. per-pair scores (sce2g overlap vs paper merged)")
    paper_wide = wide.set_index(KEY)
    rows = []
    for uid, (folder, column) in PREDICTORS.items():
        both = pd.DataFrame(
            {
                "Regulated": paper_wide["Regulated"],
                "paper": paper_wide[uid],
                "sce2g": ours[folder][column].reindex(paper_wide.index),
            }
        )
        differ = ~np.isclose(both["paper"], both["sce2g"], rtol=0, atol=1e-9)
        both[differ].to_csv(out / f"differ_{uid}.tsv", sep="\t")
        print(
            f"{uid}: {int(differ.sum())} pairs differ ({int(both['sce2g'].isna().sum())} missing)"
        )
        rows.append(both.rename(columns={"sce2g": uid})[uid])
    scores = pd.concat(rows, axis=1).fillna(0)
    table = evaluate.benchmark(
        scores.assign(Regulated=paper_wide["Regulated"]).reset_index(), list(PREDICTORS)
    )
    paper_columns = {
        "AUPRC_paper": "AUPRC", "AUPRC_paper_low": "AUPRC_lowerCi",
        "AUPRC_paper_high": "AUPRC_upperCi", "precision_paper": "PrecMinSens",
        "precision_paper_low": "PrecMinSens_lowerCi", "precision_paper_high": "PrecMinSens_upperCi",
    }  # fmt: skip
    for new, old in paper_columns.items():
        table[new] = summary.loc[table["score"], old].to_numpy()
    table.to_csv(out / "benchmark.tsv", sep="\t", index=False)
    print("\n4. AUPRC of the paper's predictions, overlapped by sce2g (intervals: bootstrap)")
    columns = ["score", "AUPRC_paper", "AUPRC", "AUPRC_paper_low", "AUPRC_low", "AUPRC_paper_high"]
    columns += ["AUPRC_high", "precision_paper", "precision", "precision_paper_low"]
    columns += ["precision_low", "precision_paper_high", "precision_high"]
    print(table[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
