"""PLAN.md 1.3 (attribution): sce2g with the legacy behaviours switched back on, against the paper.

python legacy_mode.py ROOT OUT [COLLATION]   (with the repository root on PYTHONPATH)

Runs the golden harness (tests/golden/legacy.py: the legacy shims of every documented sce2g fix,
as validated against scE2G b76d206) on K562 Xu with the paper's peaks, and compares elements,
Kendall correlations, features and scores with the paper's tables. Legacy ABC ranks the strongest
peaks with `sort -nr`, whose ties depend on the locale: the harness emulates the C locale,
COLLATION (default en_US.UTF-8, as the paper's run) is used here (see locale_ties.py).
"""

import locale
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from benchmark import CRISPR, RUN
from compare import COLUMNS, PAIR, SCORES, differences, regions
from stages import DATA

from sce2g import evaluate, legacy, model, reference, train
from sce2g.abc import io
from tests.golden import legacy as harness

MODELS = ("multiome_powerlaw_v3", "scATAC_powerlaw_v3")


def main(root, out, collation="en_US.UTF-8"):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paper = root / RUN / "K562_Xu_pl"
    cluster = harness.Cluster(
        "K562_Xu_pl",
        fragments=root / DATA / "atac_fragments.tsv.gz",
        rna=root / DATA / "rna_count_matrix.csv.gz",
        golden=paper,
    )
    with mock.patch.object(harness, "legacy_strongest", strongest_in(collation)):
        abc = harness.run_abc(cluster)
    kendall = harness.run_kendall(cluster, abc)
    arc = harness.run_arc(abc, kendall)
    activity = harness.run_activity_only(cluster, abc)
    table = harness.run_genomewide(cluster, activity, arc)
    abc.enhancers.to_parquet(out / "elements.parquet")
    kendall.to_parquet(out / "kendall.parquet")
    table.to_parquet(out / "features.parquet")
    rows = []

    theirs = regions(
        io.read_bed(paper / "Peaks" / "macs2_peaks.narrowPeak.sorted.candidateRegions.bed")
    )
    ours = regions(abc.enhancers)
    print(f"1. elements: legacy mode {len(ours)}, paper {len(theirs)}, shared {len(ours & theirs)}")

    genes = io.read_genes(reference.load().tss)
    by_name = genes.drop_duplicates("gene_name").set_index("gene_name")["gene_id"]
    old = pd.read_csv(paper / "Kendall" / "Pairs.Kendall.tsv.gz", sep="\t")
    old["gene_id"] = by_name.reindex(old["TargetGene"]).to_numpy()
    both = kendall.merge(old.rename(columns={"Kendall": "kendall"}), on=PAIR,
                         suffixes=("_sce2g", "_paper"), how="outer", indicator=True)  # fmt: skip
    print(f"2. Kendall pairs: {both['_merge'].value_counts().to_dict()}")
    rows.append(differences(both[both["_merge"] == "both"], "kendall", out, "kendall"))

    crispr = train.read_crispr(root / CRISPR)
    tables = []
    for name in MODELS:
        m = model.Model.load(name)
        pred = model.predict(features_for(table, m), m, cv=True)
        path = paper / name / "encode_e2g_predictions.tsv.gz"
        header = pd.read_csv(path, sep="\t", nrows=0).columns
        usecols = [c for c in header if legacy.column(c) in [*PAIR, *COLUMNS, *SCORES]]
        theirs = legacy.rename(pd.read_csv(path, sep="\t", usecols=usecols, engine="pyarrow"))
        mine = table[[c for c in [*PAIR, *COLUMNS] if c in table]].join(pred[SCORES])
        both = mine.merge(theirs, on=PAIR, how="outer", suffixes=("_sce2g", "_paper"),
                          indicator=True)  # fmt: skip
        print(f"3. {name} pairs: {both['_merge'].value_counts().to_dict()}")
        shared = both[both["_merge"] == "both"]
        for column in [c for c in [*COLUMNS, *SCORES] if f"{c}_paper" in shared]:
            rows.append(differences(shared, column, out, name))
        pairs = evaluate.crispr_scores(pred, crispr, genes, ["e2g_score_cv_qnorm"])
        tables.append(evaluate.benchmark(pairs, ["e2g_score_cv_qnorm"]).assign(model=name))
    columns = pd.DataFrame(rows)
    columns.to_csv(out / "columns.tsv", sep="\t", index=False)
    print(columns.to_string(index=False))
    bench = pd.concat(tables, ignore_index=True)
    bench.to_csv(out / "benchmark.tsv", sep="\t", index=False)
    print("4. benchmark (paper: multiome 0.6255 / 0.550, ATAC 0.5870 / 0.518)")
    print(bench[["model", "AUPRC", "precision"]].to_string(index=False))


def strongest_in(collation: str):
    """The harness's ``legacy_strongest``, with line ties compared in ``collation``."""
    try:
        locale.setlocale(locale.LC_COLLATE, collation)
    except locale.Error as error:
        raise SystemExit(
            f"locale {collation} is not installed here (see `locale -a`); the paper's run used "
            "en_US.UTF-8, and C gives the golden harness's order"
        ) from error

    def strongest(peaks, counts, n, chrom_sizes):
        merged = harness._intervals.merge(
            peaks[["chr", "start", "end"]].assign(count=counts), value="count"
        )
        text = merged["count"].map(harness._number_text)
        lines = (
            merged["chr"] + "\t" + merged["start"].astype(str) + "\t"
            + merged["end"].astype(str) + "\t" + text
        ).tolist()  # fmt: skip
        numeric = text.map(harness._sort_n).tolist()
        order = sorted(
            range(len(lines)), key=lambda i: (numeric[i], locale.strxfrm(lines[i])), reverse=True
        )
        return merged.iloc[order[:n]].reset_index(drop=True)

    return strongest


def features_for(table: pd.DataFrame, m: model.Model) -> pd.DataFrame:
    """The model's features (and rna_tpm for its TPM gate) from the genome-wide feature table."""
    columns = [*PAIR, *m.features]
    if m.tpm_threshold:
        columns.append("rna_tpm")
    return table[list(dict.fromkeys(c for c in columns if c in table))].fillna(np.nan)


if __name__ == "__main__":
    main(*sys.argv[1:])
