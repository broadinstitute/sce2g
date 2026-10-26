"""Compare sce2g.abc outputs with legacy ABC outputs: ``python -m tests.abc.golden.check [SAMPLE ...]``."""

from __future__ import annotations

import argparse
import sys

import pyarrow as pa

from sce2g import legacy as column_names
from sce2g import outputs
from tests.abc.golden import legacy
from tests.abc.golden.compare import Report, as_text, compare, read_text

PAIR_KEYS = ["chr", "start", "end", "gene_name", "gene_tss"]
LEAKED = ["enh_midpoint", "enh_idx", "gene_idx"]
SLIM = ["chr", "start", "end", "element_id", "gene_name", "gene_tss", "abc_score"]


def legacy_table(path, table: str = "pairs", names=None) -> pa.Table:
    """A legacy output with sce2g column names, without the columns sce2g does not keep."""
    return as_text(column_names.rename(read_text(path, names=names).to_pandas(), table))


def reports(sample: legacy.Sample, result: legacy.Result) -> list[Report]:
    old = read_text(sample.golden_file("candidates"), names=["chr", "start", "end"])
    out = [compare("candidateRegions", as_text(result.regions), old, ["chr", "start", "end"])]
    out.append(
        compare(
            "EnhancerList",
            as_text(result.enhancers),
            legacy_table(sample.golden_file("enhancers"), "elements"),
            ["chr", "start", "end"],
            sets=["overlapping_promoters", "overlapping_genes"],
        )
    )
    out.append(
        compare(
            "GeneList",
            as_text(result.genes),
            legacy_table(sample.golden_file("genes"), "genes"),
            ["gene_name"],
        )
    )
    expressed = result.pred["gene_is_expressed"].astype(bool)
    for key, part in (
        ("expressed", result.pred[expressed]),
        ("nonexpressed", result.pred[~expressed]),
    ):
        out.append(
            compare(
                key,
                as_text(part, na_rep="NaN"),
                legacy_table(sample.golden_file(key)),
                PAIR_KEYS,
                ignore=LEAKED,
            )
        )
    out.append(
        compare(
            "variant_overlap",
            as_text(result.variant_overlap),
            legacy_table(sample.golden_file("overlap")),
            PAIR_KEYS,
            ignore=LEAKED,
        )
    )
    out.append(
        compare(
            "full",
            as_text(result.filtered),
            legacy_table(sample.golden_file("full")),
            PAIR_KEYS,
            ignore=LEAKED,
        )
    )
    out.append(
        compare(
            "slim",
            as_text(result.filtered[SLIM]),
            legacy_table(sample.golden_file("slim")),
            PAIR_KEYS,
        )
    )
    bedpe = outputs.bedpe(result.filtered, "abc_score")
    bedpe["name"] = bedpe["name"].str.replace(r"\|[a-z]+\|", "|", regex=True)  # legacy names
    names = list(bedpe.columns)
    new_bedpe = read_text(bedpe.to_csv(sep="\t", header=False, index=False).encode(), names)
    old_bedpe = read_text(sample.golden_file("bedpe"), names)
    out.append(compare("bedpe", new_bedpe, old_bedpe, ["chr1", "x1", "x2", "name"]))
    out.append(
        compare(
            "stats",
            as_text(result.gene_stats),
            legacy_table(sample.golden_file("stats")),
            ["chr", "gene_name", "gene_tss"],
        )
    )
    return out


def main(argv=None) -> int:
    samples = (
        legacy.chr22_samples()
        | legacy.scatac_samples()
        | legacy.genome_samples()
        | legacy.mini_samples()
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("samples", nargs="*", default=list(samples))
    parser.add_argument("--no-shims", action="store_true")
    args = parser.parse_args(argv)
    ok = True
    for name in args.samples:
        sample = samples[name]
        result = legacy.run(sample, shims=not args.no_shims)
        print(f"== {name}")
        for report in reports(sample, result):
            print(report)
            ok &= report.ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
