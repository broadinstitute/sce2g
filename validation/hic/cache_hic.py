"""Cache the contacts of a .hic file near the diagonal, as ABC normalizes them, per chromosome.

python cache_hic.py HIC OUT [CHROM ...]

Each chromosome is read with sce2g.abc.contact.HiC (5 kb, SCALE; hicstraw for URLs): diagonal bins
filled and values divided by the mean row sum of the whole chromosome. Contacts within 5 Mb are
written to OUT/<chrom>.parquet (bin1, bin2, contact) with OUT/<chrom>.json (rows, seconds, peak
memory). Without CHROM, every chromosome of the file.
"""

import json
import resource
import sys
import time
from pathlib import Path

from sce2g.abc import contact

RESOLUTION = 5000
MAX_DISTANCE = 5_000_000


def main(hic_path, out, *chroms):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    hic = contact.HiC(hic_path, resolution=RESOLUTION)
    sizes = hic.chromosomes()
    for chrom in chroms or [c for c in sizes if c.lower() != "all"]:
        start = time.perf_counter()
        table = hic.matrix(chrom, MAX_DISTANCE).astype({"bin1": "int32", "bin2": "int32"})
        table.to_parquet(out / f"{chrom}.parquet")
        info = {
            "chrom": chrom, "rows": len(table), "seconds": round(time.perf_counter() - start),
            "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1),
        }  # fmt: skip
        (out / f"{chrom}.json").write_text(json.dumps(info) + "\n")
        print(info, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
