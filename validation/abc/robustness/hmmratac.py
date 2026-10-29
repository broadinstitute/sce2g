"""HMMRATAC peak sets (MACS3 `hmmratac`) for the robustness panel.

python hmmratac.py OUT DATASET PEAK_SET [THREADS]

PEAK_SET is `hmmratac` (all fragments) or `hmmratac_` followed by a perturbation of peaks.py
(sub50_s1, sub50_s2, half_a, half_b), whose fragments are taken as peaks.py takes them. The
fragments are written as BEDPE (chromosome, start, end) for `macs3 hmmratac -f BEDPE`, and its
accessible regions with their summits are written to OUT/DATASET/peaks/PEAK_SET.narrowPeak.gz.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from common import chrom_sizes, fragments, peak_file
from peaks import subset

from sce2g import elements
from sce2g.abc import io

MACS3 = Path(sys.executable).with_name("macs3")


def main(out, dataset, peak_set, threads="4"):
    if peak_set != "hmmratac" and not peak_set.startswith("hmmratac_"):
        raise SystemExit(f"{peak_set}: not hmmratac or hmmratac_<perturbation>")
    sizes = chrom_sizes(dataset)
    frags = elements.read_fragments(fragments(dataset), sizes)
    frags = subset(frags, peak_set.removeprefix("hmmratac").removeprefix("_"))
    with tempfile.TemporaryDirectory() as tmp:
        bedpe = Path(tmp) / "fragments.bedpe"
        pd.DataFrame(
            {"chr": frags.chroms[frags.chrom_codes], "start": frags.starts, "end": frags.ends}
        ).to_csv(bedpe, sep="\t", header=False, index=False)
        command = [str(MACS3), "hmmratac", "-i", str(bedpe), "-f", "BEDPE", "-n", peak_set,
                   "--outdir", tmp, "--threads", threads]  # fmt: skip
        subprocess.run(command, check=True)
        called = io.read_narrowpeak(Path(tmp) / f"{peak_set}_accessible_regions.narrowPeak")
    path = peak_file(Path(out), dataset, peak_set)
    path.parent.mkdir(parents=True, exist_ok=True)
    called[io.NARROWPEAK].to_csv(path, sep="\t", header=False, index=False)
    print(f"{dataset} {peak_set}: {len(frags.starts)} fragments, {len(called)} regions")


if __name__ == "__main__":
    main(*sys.argv[1:])
