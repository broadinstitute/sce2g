"""Cache the contacts of a .hic file near the diagonal, as ABC normalizes them, per chromosome.

python cache_hic.py HIC OUT [CHROM ...]

Each chromosome is read with sce2g.abc.contact.HiC (5 kb, SCALE; hicstraw for URLs): diagonal bins
filled and values divided by the mean row sum of the whole chromosome. Contacts within 5 Mb are
written to OUT/<chrom>.parquet (bin1, bin2, contact) with OUT/<chrom>.json (rows, seconds, peak
memory), named as in the file. Without CHROM, every chromosome of the file. OUT/manifest.json
holds the source with its size (and ETag for a URL), the parameters and the chromosome lengths of
the file; contact.HiC(OUT) reads the cache.
"""

import json
import resource
import sys
import time
import urllib.request
from pathlib import Path

from sce2g.abc import contact

RESOLUTION = 5000
MAX_DISTANCE = 5_000_000


def source_version(path: str) -> dict:
    """Size of a local file, or ETag and size of a URL from one HEAD request."""
    if "://" not in path:
        return {"size": Path(path).stat().st_size}
    request = urllib.request.Request(path, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        return {"etag": response.headers["ETag"], "size": int(response.headers["Content-Length"])}


def main(hic_path, out, *chroms):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    hic = contact.HiC(hic_path, resolution=RESOLUTION)
    sizes = {c: n for c, n in hic.chromosomes().items() if c.lower() != "all"}
    manifest = {
        "source": hic.path, **source_version(hic.path), "resolution": hic.resolution,
        "normalization": hic.normalization, "tss_hic_contribution": hic.tss_hic_contribution,
        "max_distance": MAX_DISTANCE, "chromosomes": sizes,
    }  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    for chrom in chroms or sizes:
        name = contact._match_chrom(chrom, sizes)
        if name is None:
            continue
        start = time.perf_counter()
        table = hic.matrix(name, MAX_DISTANCE).astype({"bin1": "int32", "bin2": "int32"})
        table.to_parquet(out / f"{name}.parquet")
        info = {
            "chrom": name, "rows": len(table), "seconds": round(time.perf_counter() - start),
            "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1),
        }  # fmt: skip
        (out / f"{name}.json").write_text(json.dumps(info) + "\n")
        print(info, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
