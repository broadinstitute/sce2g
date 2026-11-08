"""ENCODE chromatin marks of candidate elements, streamed from the ENCODE portal.

:func:`tracks` finds a biosample's files, :func:`element_marks` measures them over elements,
:func:`to_reference_scale` puts another cell type's marks on the scale of the training data, and
:func:`add_marks` adds them to a feature store with the ABC score that uses H3K27ac
(docs/predictors.md).
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from sce2g import arc
from sce2g.abc import _intervals, score

PORTAL = "https://www.encodeproject.org"
SIGNAL = "fold change over control"
PEAKS = "conservative IDR thresholded peaks"
HISTONE = ["Histone ChIP-seq", "Mint-ChIP-seq"]
TF = ["TF ChIP-seq"]
# column: (assays, target, output type); signals are bigWigs, peaks narrowPeak beds
TRACKS = {
    "element_h3k27ac": (HISTONE, "H3K27ac", SIGNAL),
    "element_h3k4me1": (HISTONE, "H3K4me1", SIGNAL),
    "element_h3k4me3": (HISTONE, "H3K4me3", SIGNAL),
    "element_h3k27me3": (HISTONE, "H3K27me3", SIGNAL),
    "element_ctcf_signal": (TF, "CTCF", SIGNAL),
    "element_ctcf_peak": (TF, "CTCF", PEAKS),
    "element_ep300_peak": (TF, "EP300", PEAKS),
}
FORMATS = {SIGNAL: "bigWig", PEAKS: "bed"}
FIELDS = ["accession", "href", "dataset", "biological_replicates", "preferred_default",
          "date_created", "md5sum", "file_size"]  # fmt: skip
COLUMNS = ["track", "biosample", "assay", "target", "output_type", "accession", "url", "replicates",
           "date", "experiment", "md5sum", "file_size", "stream"]  # fmt: skip
ELEMENT = ["chr", "start", "end"]
ATTEMPTS = 3


def tracks(biosample: str) -> pd.DataFrame:
    """One row per track of ``biosample`` (ENCODE's name, e.g. ``K562``): the file used or none.

    Released GRCh38 files of the biosample's unperturbed experiments; the file used is ENCODE's
    preferred default, else the one with the most biological replicates, then the newest.
    ``stream`` is the URL the download link redirects to (signed, it expires), which pyBigWig
    can read; ``url`` is the download link.
    """
    rows = []
    for track, (assays, target, output) in TRACKS.items():
        where = {"assay_title": assays, "target.label": target,
                 "biosample_ontology.term_name": biosample}  # fmt: skip
        experiments = search(
            type="Experiment", perturbed="false", field=["accession", "assay_title"], **where
        )
        assay = {e["@id"]: e["assay_title"] for e in experiments}
        files = search(
            type="File", assembly="GRCh38", output_type=output, file_format=FORMATS[output],
            field=FIELDS, **where,
        )  # fmt: skip
        files = [f for f in files if f["dataset"] in assay]
        row = {"track": track, "biosample": biosample, "assay": ", ".join(assays),
               "target": target, "output_type": output}  # fmt: skip
        if files:
            file = choose(files)
            url = PORTAL + file["href"]
            row |= {
                "assay": assay[file["dataset"]], "accession": file["accession"], "url": url,
                "replicates": ",".join(map(str, file["biological_replicates"])),
                "date": file["date_created"][:10], "experiment": file["dataset"].split("/")[2],
                "md5sum": file["md5sum"], "file_size": file["file_size"], "stream": resolve(url),
            }  # fmt: skip
        rows.append(row)
    return pd.DataFrame(rows, columns=COLUMNS).astype({"file_size": "Int64"})


def search(**params) -> list[dict]:
    """Released objects of the portal matching ``params``; empty without a match."""
    params = {"status": "released", "format": "json", "limit": "all", **params}
    query = urllib.parse.urlencode(params, doseq=True)
    request = urllib.request.Request(
        f"{PORTAL}/search/?{query}", headers={"Accept": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)["@graph"]
    except urllib.error.HTTPError as error:
        if error.code == 404:  # the portal's answer to a search without results
            return []
        raise


def choose(files: list[dict]) -> dict:
    """The preferred default file, else the one with the most biological replicates, the newest."""
    return max(
        files,
        key=lambda f: (bool(f.get("preferred_default")), len(f["biological_replicates"]),
                       f["date_created"], f["accession"]),
    )  # fmt: skip


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def resolve(url: str) -> str:
    """The URL that ``url`` redirects to (itself without a redirect)."""
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(urllib.request.Request(url, method="HEAD"), timeout=60):
            return url
    except urllib.error.HTTPError as error:
        if error.code in (301, 302, 303, 307, 308):
            return error.headers["Location"]
        raise


def element_marks(elements: pd.DataFrame, table: pd.DataFrame, workers: int = 4) -> pd.DataFrame:
    """``elements`` (chr, start, end) with one column per track of ``table`` (:func:`tracks`).

    Signals: the mean fold change over the element's bases, bases without a bigWig record 0
    (each bigWig is read over HTTP one chromosome at a time, ``workers`` chromosomes at once).
    Peaks: the largest signalValue of the peaks overlapping the element, 0 without one. Tracks
    without a file get no column.
    """
    out = elements[ELEMENT].reset_index(drop=True)
    for track in table.dropna(subset=["accession"]).itertuples():
        if track.output_type == SIGNAL:
            out[track.track] = signal_means(track.stream, out, workers)
        else:
            out[track.track] = peak_max(out, read_peaks(track.stream))
    return out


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
    import pyBigWig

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


def signal_means(url, elements: pd.DataFrame, workers: int = 4) -> np.ndarray:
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
    return peaks.set_axis([*ELEMENT, "signal"], axis=1)


def peak_max(elements: pd.DataFrame, peaks: pd.DataFrame) -> np.ndarray:
    """Largest ``signal`` of the peaks overlapping each element, 0 without one."""
    ia, ib = _intervals.overlap_pairs(elements, peaks)
    out = np.zeros(len(elements))
    np.maximum.at(out, ia, peaks["signal"].to_numpy(np.float64)[ib])
    return out


def to_reference_scale(marks: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """``marks`` with each track mapped by rank onto the same track of ``reference``.

    An element's average rank among the elements gives a fraction (rank - 1) / (n - 1), and its
    new value is the reference's quantile at that fraction, as ABC's qnorm puts activity on
    K562's scale. A table mapped onto itself is unchanged.
    """
    out = marks.copy()
    for column in marks.columns.drop(ELEMENT):
        values = marks[column].to_numpy()
        out[column] = np.quantile(
            reference[column].to_numpy(), (rankdata(values) - 1) / (len(values) - 1)
        )
    return out


def add_marks(store, marks: pd.DataFrame) -> list[str]:
    """Add element ``marks`` to a feature store, with the ABC scores of H3K27ac; returns the columns.

    The marks are added as table ``encode`` (by element overlap: the mean for signals, the max
    for peaks, 0 without a match). ``abc_h3k27ac`` is ABC with activity sqrt(element activity x
    H3K27ac), as bulk ABC defines it, and the store's contact; ``arc_h3k27ac`` combines it with
    the pair's Kendall correlation (:func:`sce2g.arc.integrate`; RNA data only). They are added
    as table ``encode_abc``.
    """
    columns = [c for c in marks.columns if c not in ELEMENT]
    added = store.add_features(
        marks, "encode", aggregate={c: "max" if c.endswith("peak") else "mean" for c in columns},
        fill=dict.fromkeys(columns, 0.0),
    )  # fmt: skip
    if "element_h3k27ac" not in columns:
        return added
    pairs = pd.read_parquet(store.root / "pairs.parquet")
    h3k27ac = store.features(["element_h3k27ac"])["element_h3k27ac"].to_numpy()
    activity = np.sqrt(pairs["element_activity"].to_numpy(float) * h3k27ac)
    abc = score.scores(
        activity * pairs["contact"].to_numpy(float), score.gene_groups(pairs),
        pairs["is_self_promoter"].to_numpy(bool),
    )  # fmt: skip
    table = pairs[[*ELEMENT, "gene_id"]].assign(abc_h3k27ac=abc)
    kendall = store.features(["kendall"])
    if "kendall" in kendall:
        table["arc_h3k27ac"] = arc.integrate(abc, kendall["kendall"].to_numpy())
    scores = [c for c in table.columns if c not in (*ELEMENT, "gene_id")]
    return added + store.add_features(
        table, "encode_abc", aggregate=dict.fromkeys(scores, "mean") | {"abc_h3k27ac": "sum"}
    )
