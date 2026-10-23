"""Compare sce2g with legacy scE2G outputs: ``python -m tests.golden.check [CLUSTER ...]``."""

from __future__ import annotations

import sys

from tests.golden import legacy
from tests.golden.compare import as_text, compare, read_text

PAIR_KEYS = ["chr", "start", "end", "TargetGene", "TargetGeneTSS"]
LEAKED = ["enh_midpoint", "enh_idx", "gene_idx"]


def abc_reports(cluster: legacy.Cluster, result) -> list:
    old = read_text(
        cluster.file("Peaks/macs2_peaks.narrowPeak.sorted.candidateRegions.bed"),
        names=["chr", "start", "end"],
    )
    out = [compare("candidateRegions", as_text(result.regions), old, ["chr", "start", "end"])]
    out.append(
        compare(
            "EnhancerList", as_text(result.enhancers), read_text(cluster.file("Neighborhoods/EnhancerList.txt")),
            ["chr", "start", "end"], sets=["promoterSymbol", "genicSymbol"],
        )
    )  # fmt: skip
    out.append(
        compare(
            "GeneList",
            as_text(result.genes),
            read_text(cluster.file("Neighborhoods/GeneList.txt")),
            ["name"],
        )
    )
    expressed = result.pred["TargetGeneIsExpressed"].astype(bool)
    for key, part, path in (
        (
            "AllPutative",
            result.pred[expressed],
            "Predictions/EnhancerPredictionsAllPutative.tsv.gz",
        ),
        (
            "NonExpressed",
            result.pred[~expressed],
            "Predictions/EnhancerPredictionsAllPutativeNonExpressedGenes.tsv.gz",
        ),
    ):
        out.append(
            compare(
                key,
                as_text(part, na_rep="NaN"),
                read_text(cluster.file(path)),
                PAIR_KEYS,
                ignore=LEAKED,
            )
        )
    return out


def kendall_reports(cluster: legacy.Cluster, abc) -> list:
    peaks = legacy.io.read_narrowpeak(cluster.file("Peaks/macs2_peaks.narrowPeak.sorted"))
    expressed = abc.pred[abc.pred["TargetGeneIsExpressed"].astype(bool)]
    pairs = legacy.legacy_pairs(peaks, expressed)
    old = read_text(cluster.file("Kendall/Pairs.tsv.gz"))
    return [compare("Kendall pairs", as_text(pairs), old, ["PairName"])]


def main(argv=None) -> int:
    clusters = legacy.chr22_clusters()
    names = (argv if argv is not None else sys.argv[1:]) or list(clusters)
    ok = True
    for name in names:
        cluster = clusters[name]
        print(f"== {name}", flush=True)
        abc = legacy.run_abc(cluster)
        for report in abc_reports(cluster, abc) + kendall_reports(cluster, abc):
            print(report, flush=True)
            ok &= report.ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
