"""ENCODE chromatin tracks of each candidate element, streamed from the portal (never on disk).

PYTHONPATH=src:validation/abc/robustness python -s encode_features.py \
    STORE_ROOT DATASETS BIOSAMPLE OUT_DIR [WORKERS]
SCE2G_PYTHON=PYTHON sbatch -J encode -c 8 --mem 32G -t 4:00:00 run.sbatch WORKTREE \
    encode_features.py STORE_ROOT DATASETS BIOSAMPLE OUT_DIR

PYTHON's pyBigWig must read URLs (pyBigWig.remote, the bioconda build of pixi.lock); that of
run.sbatch's default environment does not.

DATASETS is a dataset, or several of one biosample comma-separated (the tracks are then streamed
once for all). The elements of a dataset are STORE_ROOT/DATASET/store/elements.parquet, else the
elements of its pairs.parquet. BIOSAMPLE is ENCODE's name of the biosample, or `auto` for
encode_tracks.biosample (K562_Xu: K562, WTC11_d0: WTC11, Jurkat: "Jurkat, Clone E6-1"). Columns,
for the tracks of encode_tracks.py:

- h3k27ac, h3k4me1, h3k4me3, h3k27me3, ctcf_signal: the mean fold change over the element's bases.
  The bigWig is read over HTTP one chromosome at a time (WORKERS chromosomes at once, default the
  job's CPUs, else 4) into memory. Its records are half-open intervals; bases without one count
  as 0, as in ABC's signal (so do all bases of a chromosome the file lacks).
- ctcf_peak, ep300_peak: the largest signalValue of the IDR peaks overlapping the element, 0
  without one.

Tracks ENCODE lacks for the biosample get no column. Writes OUT_DIR/DATASET.parquet (chr, start,
end and the columns, in the store's element order) and OUT_DIR/DATASET.manifest.tsv: per track the
ENCODE file (accession, download URL, assay, target, output type, replicates, date, experiment,
md5sum, size; no accession when missing), the share of the elements with a nonzero value and the
seconds it took.
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import encode_tracks
import numpy as np
import pandas as pd
import pyBigWig

from sce2g.abc import _intervals

ATTEMPTS = 3
WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))


def interval_means(starts, ends, values, element_starts, element_ends) -> np.ndarray:
    """Mean over the bases of each element of a signal on sorted, disjoint half-open intervals.

    The signal is ``values`` on ``[starts, ends)`` and 0 elsewhere; elements are half-open too.
    """
    starts, ends = np.asarray(starts, np.int64), np.asarray(ends, np.int64)
    values = np.asarray(values, np.float64)
    element_starts = np.asarray(element_starts, np.int64)
    element_ends = np.asarray(element_ends, np.int64)
    if len(starts) == 0:
        return np.zeros(len(element_starts))
    if np.any(starts[1:] < ends[:-1]):
        raise ValueError("intervals overlap or are not sorted")
    widths = ends - starts
    before = np.concatenate([[0.0], np.cumsum(values * widths)])  # signal before each interval

    def integral(x):  # the signal summed over the bases before x
        i = np.searchsorted(starts, x, side="right") - 1
        j = np.maximum(i, 0)
        total = before[j] + values[j] * np.clip(x - starts[j], 0, widths[j])
        return np.where(i >= 0, total, 0.0)

    return (integral(element_ends) - integral(element_starts)) / (element_ends - element_starts)


def chrom_means(url, chrom, element_starts, element_ends) -> np.ndarray:
    """Mean signal of the bigWig at ``url`` over elements of ``chrom``, read in one pass."""
    for attempt in range(ATTEMPTS):
        try:
            bw = pyBigWig.open(url)
            records = bw.intervals(chrom) if chrom in bw.chroms() else None  # None: no records
            bw.close()
            break
        except RuntimeError:  # pyBigWig's error for a failed read, such as a dropped connection
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(30)
    records = np.array(records or (), np.float64).reshape(-1, 3)
    return interval_means(records[:, 0], records[:, 1], records[:, 2], element_starts, element_ends)


def signal_means(url, elements, workers) -> np.ndarray:
    """Mean signal of the bigWig at ``url`` over each element, one chromosome per process."""
    rows = elements.groupby("chr", sort=False).indices
    starts, ends = elements["start"].to_numpy(), elements["end"].to_numpy()
    out = np.zeros(len(elements))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        jobs = {
            chrom: pool.submit(chrom_means, url, chrom, starts[i], ends[i])
            for chrom, i in sorted(rows.items(), key=lambda item: -len(item[1]))  # largest first
        }
        for chrom, job in jobs.items():
            out[rows[chrom]] = job.result()
    return out


def read_peaks(url) -> pd.DataFrame:
    """chr, start, end and signalValue (``signal``) of the gzipped narrowPeak file at ``url``."""
    peaks = pd.read_csv(url, sep="\t", header=None, usecols=[0, 1, 2, 6], compression="gzip")
    return peaks.set_axis(["chr", "start", "end", "signal"], axis=1)


def peak_max(elements, peaks) -> np.ndarray:
    """Largest ``signal`` of the peaks overlapping each element, 0 without one."""
    ia, ib = _intervals.overlap_pairs(elements, peaks)
    out = np.zeros(len(elements))
    np.maximum.at(out, ia, peaks["signal"].to_numpy(np.float64)[ib])
    return out


def read_elements(root, dataset) -> pd.DataFrame:
    """chr, start and end of the candidate elements of a dataset's store."""
    store = Path(root) / dataset / "store"
    if (store / "elements.parquet").exists():
        return pd.read_parquet(store / "elements.parquet", columns=["chr", "start", "end"])
    pairs = pd.read_parquet(store / "pairs.parquet", columns=["chr", "start", "end"])
    return pairs.drop_duplicates(ignore_index=True)


def main(store_root, datasets, biosample, out_dir, workers=WORKERS):
    datasets = datasets.split(",")
    if biosample == "auto":
        (biosample,) = {encode_tracks.biosample(d) for d in datasets}  # one biosample for all
    elements = pd.concat(
        [read_elements(store_root, d).assign(dataset=d) for d in datasets], ignore_index=True
    )
    table = encode_tracks.tracks(biosample)
    columns, seconds = {}, {}
    for track in table.dropna(subset=["accession"]).itertuples():
        start = time.time()
        if track.output_type == encode_tracks.SIGNAL:
            columns[track.track] = signal_means(track.stream, elements, int(workers))
        else:
            columns[track.track] = peak_max(elements, read_peaks(track.stream))
        seconds[track.track] = round(time.time() - start)
        print(f"{track.track}: {track.accession}, {track.file_size / 1e6:.0f} MB, "
              f"{seconds[track.track]} s", flush=True)  # fmt: skip
    missing = table.loc[table["accession"].isna(), "track"].tolist()
    print(f"{biosample}: {len(columns)} tracks, missing {missing}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    features = elements.assign(**columns)
    for dataset in datasets:
        part = features[features["dataset"] == dataset].drop(columns="dataset")
        part.reset_index(drop=True).to_parquet(out_dir / f"{dataset}.parquet", index=False)
        nonzero = {c: float((part[c] > 0).mean()) for c in columns}
        manifest = table.drop(columns="stream").assign(
            nonzero=table["track"].map(nonzero), seconds=table["track"].map(seconds)
        )
        manifest.to_csv(out_dir / f"{dataset}.manifest.tsv", sep="\t", index=False)
        print(f"{dataset}: {len(part)} elements, nonzero "
              + ", ".join(f"{c} {v:.3f}" for c, v in nonzero.items()))  # fmt: skip


if __name__ == "__main__":
    main(*sys.argv[1:])
