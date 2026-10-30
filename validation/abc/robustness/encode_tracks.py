"""ENCODE tracks of a biosample (GRCh38), with the URLs to stream them from.

python encode_tracks.py BIOSAMPLE

TRACKS are the fold change over control (bigWig) of histone marks, from Histone ChIP-seq or
Mint-ChIP-seq (WTC11 has only the latter), and for CTCF and EP300 TF ChIP-seq conservative IDR
thresholded peaks (bed) and the CTCF fold change. Each is searched among the released files of the
biosample's unperturbed experiments (the portal's JSON search); the file used is ENCODE's preferred
default, else the one with the most biological replicates, then the newest, and `assay` is its
experiment's. Tracks without a file are reported missing (`assay`: the assays searched). ENCODE's
download links redirect to S3 and libBigWig does not follow redirects, so each file also gets the
redirect target (`stream`, a signed URL that expires; manifests keep the download link `url`).
"""

import sys

import pandas as pd
import requests

PORTAL = "https://www.encodeproject.org"
SIGNAL = "fold change over control"
PEAKS = "conservative IDR thresholded peaks"
HISTONE = ["Histone ChIP-seq", "Mint-ChIP-seq"]
TF = ["TF ChIP-seq"]
TRACKS = {
    "h3k27ac": (HISTONE, "H3K27ac", SIGNAL),
    "h3k4me1": (HISTONE, "H3K4me1", SIGNAL),
    "h3k4me3": (HISTONE, "H3K4me3", SIGNAL),
    "h3k27me3": (HISTONE, "H3K27me3", SIGNAL),
    "ctcf_signal": (TF, "CTCF", SIGNAL),
    "ctcf_peak": (TF, "CTCF", PEAKS),
    "ep300_peak": (TF, "EP300", PEAKS),
}
FORMATS = {SIGNAL: "bigWig", PEAKS: "bed"}
FIELDS = ["accession", "href", "dataset", "biological_replicates", "preferred_default",
          "date_created", "md5sum", "file_size"]  # fmt: skip
COLUMNS = ["track", "biosample", "assay", "target", "output_type", "accession", "url", "replicates",
           "date", "experiment", "md5sum", "file_size", "stream"]  # fmt: skip
# ENCODE biosamples not named as the dataset (before "_"); plain "Jurkat" has only Hi-C
BIOSAMPLES = {"Jurkat": "Jurkat, Clone E6-1"}


def biosample(dataset: str) -> str:
    """The ENCODE biosample of a dataset: K562_Xu is K562, WTC11_d0 WTC11, Jurkat BIOSAMPLES'."""
    name = dataset.split("_")[0]
    return BIOSAMPLES.get(name, name)


def search(**params) -> list[dict]:
    """Released objects of the portal matching ``params``; empty without a match."""
    params = {"status": "released", "format": "json", "limit": "all", **params}
    response = requests.get(
        f"{PORTAL}/search/", params=params, headers={"Accept": "application/json"}, timeout=120
    )
    if response.status_code == 404:  # the portal's answer to a search without results
        return []
    response.raise_for_status()
    return response.json()["@graph"]


def choose(files: list[dict]) -> dict:
    """The preferred default file, else the one with the most biological replicates, the newest."""
    return max(
        files,
        key=lambda f: (bool(f.get("preferred_default")), len(f["biological_replicates"]),
                       f["date_created"], f["accession"]),
    )  # fmt: skip


def resolve(url: str) -> str:
    """The URL that ``url`` redirects to (itself without a redirect)."""
    response = requests.head(url, allow_redirects=False, timeout=60)
    response.raise_for_status()
    return response.headers.get("Location", url)


def tracks(biosample: str) -> pd.DataFrame:
    """One row per track: the file used, its ``url`` and ``stream`` URL, or no accession."""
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


def main(biosample):
    table = tracks(biosample).drop(columns=["biosample", "url", "md5sum", "stream"])
    pd.set_option("display.width", 250)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
