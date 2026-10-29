"""Are the last differing K562 Xu elements ties of legacy `sort -nr` broken in another locale?

python locale_ties.py ROOT   (with the repository root on PYTHONPATH, for tests.golden)

The golden harness ranks the strongest peaks as `sort -nr -k 4 | head` does in the C locale: ties
of the count are broken by comparing whole lines byte by byte. Other locales (e.g. en_US.UTF-8)
compare lines with their collation, which ignores tabs at first and can keep other peaks among
equal counts. Runs the legacy-mode ABC elements with each collation and counts the elements shared
with the paper's.
"""

import sys
from pathlib import Path
from unittest import mock

from legacy_mode import RUN, strongest_in
from stages import DATA

from sce2g.abc import io
from tests.golden import legacy as harness


def main(root):
    root = Path(root)
    paper = root / RUN / "K562_Xu_pl"
    cluster = harness.Cluster(
        "K562_Xu_pl", fragments=root / DATA / "atac_fragments.tsv.gz", rna=None, golden=paper
    )
    theirs = io.read_bed(paper / "Peaks" / "macs2_peaks.narrowPeak.sorted.candidateRegions.bed")
    theirs = set(zip(theirs["chr"], theirs["start"], theirs["end"], strict=True))
    for collation in ("C", "en_US.UTF-8"):
        with mock.patch.object(harness, "legacy_strongest", strongest_in(collation)):
            abc = harness.run_abc(cluster)
        ours = abc.enhancers
        ours = set(zip(ours["chr"], ours["start"], ours["end"], strict=True))
        print(f"{collation}: {len(ours)} elements; shared with the paper {len(ours & theirs)} "
              f"of {len(theirs)}; only here {sorted(ours - theirs)[:20]}")  # fmt: skip


if __name__ == "__main__":
    main(*sys.argv[1:])
