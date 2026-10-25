"""Every legacy scE2G stage of a cluster, rebuilt with sce2g and the legacy shims."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from sce2g import model
from tests.golden import exact, legacy

PAIR = ["element_id", "gene_name"]
LEAKED = ["enh_midpoint", "enh_idx", "gene_idx"]


@dataclass
class Stages:
    cluster: legacy.Cluster
    reports: dict[str, list[str]] = field(default_factory=dict)
    kendall: pd.DataFrame | None = None
    arc: pd.DataFrame | None = None
    predictions: dict[str, pd.DataFrame] = field(default_factory=dict)

    def legacy_predictions(self, name: str) -> pd.DataFrame:
        """Legacy predictions of ``name`` in the row order of ours."""
        old = pd.read_csv(
            self.cluster.file(f"{name}/scE2G_predictions.tsv.gz"), sep="\t",
            usecols=["name", "TargetGene", "E2G.Score", "E2G.Score.qnorm"],
        ).rename(columns={"name": "element_id", "TargetGene": "gene_name", "E2G.Score": "e2g_score",
                          "E2G.Score.qnorm": "e2g_score_qnorm"})  # fmt: skip
        keys = pd.MultiIndex.from_frame(self.predictions[name][PAIR])
        return old.set_index(PAIR).reindex(keys).reset_index(drop=True)

    thresholded: dict[str, tuple[set, set]] = field(default_factory=dict)


def run(cluster: legacy.Cluster) -> Stages:
    out = Stages(cluster)
    abc = legacy.run_abc(cluster)
    kendall_table = legacy.run_kendall(cluster, abc)
    out.reports["Kendall"] = exact.compare(
        kendall_table, cluster.file("Kendall/Pairs.Kendall.tsv.gz"), ["peak_id", "gene_name"]
    )
    arc_table = legacy.run_arc(abc, kendall_table)
    out.kendall, out.arc = kendall_table, arc_table
    out.reports["ARC"] = exact.compare(
        arc_table, cluster.file("ARC/EnhancerPredictionsAllPutative_ARC.tsv.gz"), PAIR,
        ignore=[*LEAKED, "width", "strand"],
    )  # fmt: skip
    activity = legacy.run_activity_only(cluster, abc)
    out.reports["ActivityOnly"] = exact.compare(
        activity, cluster.file("ActivityOnly_features.tsv.gz"), PAIR
    )
    final = legacy.run_genomewide(cluster, activity, arc_table)
    out.reports["genomewide"] = exact.rounded(
        final, cluster.file("genomewide_features.tsv.gz"), PAIR
    )
    for name in cluster.models:
        path = cluster.file(f"{name}/scE2G_predictions.tsv.gz")
        pred = model.predict(final, name).reset_index(drop=True)
        out.predictions[name] = pred
        out.reports[name] = exact.rounded(pred, path, PAIR)
        m = model.Model.load(name)
        hits = model.threshold(pred, m.score_threshold, "e2g_score_qnorm")
        old = pd.read_csv(
            next(cluster.file(name).glob("scE2G_predictions_threshold*[0-9].tsv.gz")),
            sep="\t", usecols=["name", "TargetGene"],
        )  # fmt: skip
        out.thresholded[name] = (
            set(zip(hits["element_id"], hits["gene_name"], strict=True)),
            set(zip(old["name"], old["TargetGene"], strict=True)),
        )
    return out


def main() -> None:
    import sys

    clusters = {**legacy.chr22_clusters(), **legacy.chr22_hic_clusters()}
    for name in sys.argv[1:] or list(clusters):
        cluster = clusters[name]
        stages = run(cluster)
        print(f"== {name}", flush=True)
        for stage, lines in stages.reports.items():
            print(f"  {stage}: " + " | ".join(lines), flush=True)
        for model_name, (ours, old) in stages.thresholded.items():
            print(
                f"  thresholded {model_name}: ours {len(ours)} legacy {len(old)} same {ours == old}"
            )


if __name__ == "__main__":
    main()
