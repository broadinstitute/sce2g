"""Does Kendall add anything? The paper's own K562 predictions on its CRISPR benchmark.

python kendall.py ROOT OUT

The multiome v3 model is the scATAC model with ABC replaced by ARC-E2G (ABC and Kendall) plus a
TPM gate. For each K562 dataset of the paper run: the scATAC and multiome scores with and without
the gate (the gate is taken from the paper's own gated and ungated multiome columns), with paired
bootstrap differences from the scATAC model, and the Kendall factor of ARC-E2G
(ARC = ABC * exp(b * Kendall)).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark import CRISPR, RUN

from sce2g import evaluate, reference, train
from sce2g.abc import io

CLUSTERS = ["K562_Xu_pl", "K562_Wang_pl", "K562_IGVF_pl"]
PAIR = ["chr", "start", "end", "gene_id"]
MULTIOME = {
    "E2G.Score.cv.qnorm": "multiome",
    "E2G.Score.cv.qnorm.ignoreTPM": "multiome_ungated",
    "RNA_pseudobulkTPM": "rna_tpm",
    "ABC.Score": "abc",
    "Kendall": "kendall",
    "ARC.E2G.Score": "arc",
}
SCORES = ["atac", "atac_gated", "multiome_ungated", "multiome", "abc", "arc", "kendall"]


def read(root: Path, cluster: str, folder: str, columns: dict) -> pd.DataFrame:
    path = root / RUN / cluster / folder / "encode_e2g_predictions.tsv.gz"
    usecols = ["chr", "start", "end", "TargetGeneEnsembl_ID", *columns]
    df = pd.read_csv(path, sep="\t", usecols=usecols, engine="pyarrow")
    return df.rename(columns={"TargetGeneEnsembl_ID": "gene_id", **columns})


def scores(root: Path, cluster: str) -> pd.DataFrame:
    """Pairs with the scATAC and multiome scores, gated and not."""
    multi = read(root, cluster, "multiome_powerlaw_v3", MULTIOME)
    atac = read(root, cluster, "scATAC_powerlaw_v3", {"E2G.Score.cv.qnorm": "atac"})
    pairs = multi.merge(atac, on=PAIR, how="outer", validate="1:1", indicator=True)
    print(f"{cluster}: pairs {pairs['_merge'].value_counts().to_dict()}")
    gated = (pairs["multiome"] == 0) & (pairs["multiome_ungated"] != 0)
    below = pairs["rna_tpm"] < 1
    print(
        f"  gated pairs {int(gated.sum())}; with TPM < 1: {int(below.sum())}; both {int((gated & below).sum())}"
    )
    pairs["atac_gated"] = np.where(gated, 0.0, pairs["atac"])
    return pairs.drop(columns="_merge")


def kendall_factor(pairs: pd.DataFrame) -> dict:
    """b of ARC = ABC * exp(b * Kendall), and the spread of exp(b * Kendall)."""
    use = (pairs["abc"] > 0) & pairs["kendall"].notna() & (pairs["kendall"] != 0)
    b = np.log(pairs.loc[use, "arc"] / pairs.loc[use, "abc"]) / pairs.loc[use, "kendall"]
    factor = np.exp(np.median(b) * pairs.loc[use, "kendall"])
    q = np.percentile(factor, [1, 50, 99])
    return {
        "b": float(np.median(b)), "b_spread": float(b.max() - b.min()), "pairs_with_kendall": int(use.sum()),
        "factor_p1": q[0], "factor_p50": q[1], "factor_p99": q[2],
    }  # fmt: skip


def main(root, out):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    crispr = train.read_crispr(root / CRISPR)
    genes = io.read_genes(reference.load().tss)
    tables, factors = [], []
    for cluster in CLUSTERS:
        pairs = scores(root, cluster)
        factors.append({"cluster": cluster, **kendall_factor(pairs)})
        crispr_pairs = evaluate.crispr_scores(pairs, crispr, genes, SCORES)
        crispr_pairs.to_csv(out / f"crispr_{cluster}.tsv.gz", sep="\t", index=False)
        table = evaluate.benchmark(crispr_pairs, SCORES)
        tables.append(table.assign(cluster=cluster))
        print(
            table[
                ["score", "AUPRC", "delta_AUPRC", "delta_AUPRC_low", "delta_AUPRC_high"]
            ].to_string(index=False)
        )
    pd.concat(tables).to_csv(out / "kendall.tsv", sep="\t", index=False)
    pd.DataFrame(factors).to_csv(out / "kendall_factor.tsv", sep="\t", index=False)
    print(pd.DataFrame(factors).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
