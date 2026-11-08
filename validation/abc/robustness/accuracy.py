"""Held-out accuracy of E2G feature sets on the three K562 datasets, with models trained on one.

python accuracy.py OUT [train=DATASET|all] [bands=split] NAME=feature,feature,... [NAME=...]

Models are trained on Xu by default; train=DATASET trains them on another dataset, and train=all on
the CRISPR pairs of the three datasets pooled (each pair once per dataset, chromosomes still held
out). bands=split fits one model per distance band of the pair (MODEL_BANDS: < 10 kb, 10-100 kb and
>= 100 kb by the store's `distance`, element midpoint to TSS; a training CRISPR pair takes the mean
distance of the store pairs overlapping it), and scores each pair with the model of its band.

For each feature set, logistic regressions on the training CRISPR pairs leave out one chromosome at a time
(sce2g.train.fit, as the v3 models were trained), and every dataset's pairs get the score of the
model fitted without their chromosome (the full model where there is none). The AUPRC of these
held-out scores on the paper's 9,686 CRISPR pairs (evaluate.crispr_scores and benchmark) is
reported per dataset, overall and per distance band of the CRISPR element from the TSS (BANDS),
without and with the TPM >= 1 gate of the multiome models, with paired differences from the first
set. Stores: OUT/DATASET/store (feature stores of the paper-peak runs; extra columns are tables
added with Store.add_features). Writes OUT/accuracy/<names>[.train_DATASET][.bands_split].tsv, and
the CRISPR pairs with their held-out scores as .pairs.parquet (`store`: the dataset scored).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from common import CRISPR, DATASETS, ROOT

from sce2g import evaluate, model, reference, train
from sce2g.abc import io
from sce2g.store import Store

TRAIN = "K562_Xu"
KEYS = ["chr", "start", "end", "gene_id"]
BANDS = {"<10k": (0, 1e4), "10k-50k": (1e4, 5e4), "50k-100k": (5e4, 1e5), ">=100k": (1e5, np.inf)}
# bands=: the distance bands with a model of their own, by their lower edge
MODEL_BANDS = {"all": {"all": 0}, "split": {"<10k": 0, "10k-100k": 1e4, ">=100k": 1e5}}


def band_of(distance: np.ndarray, bands: dict) -> np.ndarray:
    """Index of the band of each distance, with ``bands`` mapping band names to lower edges."""
    return np.digitize(distance, list(bands.values())[1:])


def held_out(store: Store, fits: list, bands: dict, table: pd.DataFrame) -> pd.DataFrame:
    """The store's pairs with the score of their band's model fitted without their chromosome."""
    pairs = store.table(table)
    x = np.log(np.abs(pairs[table["feature"]].to_numpy(np.float64)) + fits[0].epsilon)
    band = band_of(pairs["distance"].to_numpy(), bands)
    scores = np.empty(len(pairs))
    for i, fit in enumerate(fits):
        rows = band == i
        scores[rows] = model._probability(x[rows], fit.coef, fit.intercept)
        for chrom, (coef, intercept) in fit.cv.items():
            held = rows & (pairs["chr"] == chrom).to_numpy()
            scores[held] = model._probability(x[held], coef, intercept)
    out = pairs[KEYS].copy()
    out["score"] = scores
    tpm = store.features(["rna_tpm"])["rna_tpm"].to_numpy()
    out["gated"] = np.where(tpm >= 1, scores, 0.0)
    return out


def main(out, *sets):
    out = Path(out)
    options = {"train": TRAIN, "bands": "all"}
    while sets and sets[0].split("=", 1)[0] in options:
        key, value = sets[0].split("=", 1)
        options[key], sets = value, sets[1:]
    trained_on, model_bands = options["train"], MODEL_BANDS[options["bands"]]
    pooled = trained_on == "all"
    feature_sets = dict(s.split("=", 1) for s in sets)
    feature_sets = {name: columns.split(",") for name, columns in feature_sets.items()}
    crispr = train.read_crispr(ROOT / CRISPR)
    genes = io.read_genes(reference.load().tss)
    stores = {d: Store(out / d / "store") for d in DATASETS}
    frames = dict.fromkeys(DATASETS)
    for name, columns in feature_sets.items():
        table = evaluate.feature_table(columns, stores[TRAIN])
        with_distance = list(dict.fromkeys([*columns, "distance"]))
        overlap = evaluate.feature_table(with_distance, stores[TRAIN])
        parts = []
        for dataset in DATASETS if pooled else [trained_on]:
            keys = pd.read_parquet(stores[dataset].root / "pairs.parquet", columns=KEYS)
            features = pd.concat([keys, stores[dataset].features(with_distance)], axis=1)
            parts.append(evaluate.crispr_data(features, crispr, genes, overlap))
        data = pd.concat(parts, ignore_index=True)
        band = band_of(data["distance"].to_numpy(), model_bands)
        fits = [train.fit(data[band == i], table) for i in range(len(model_bands))]
        for label, fit in zip(model_bands, fits, strict=True):
            y = fit.predictions["Regulated"].astype(bool)
            coef = ", ".join(f"{f} {c:+.3f}" for f, c in zip(columns, fit.coef, strict=True))
            print(f"{name} {label} ({len(y)} pairs, {y.sum()} positive): {coef}")
        for dataset, store in stores.items():
            scores = held_out(store, fits, model_bands, table)
            pairs = evaluate.crispr_scores(scores, crispr, genes, ["score", "gated"])
            pairs = pairs.set_index(["dataset", "name"])
            if frames[dataset] is None:
                tss = (pairs["startTSS"] + pairs["endTSS"]) / 2
                distance = ((pairs["chromStart"] + pairs["chromEnd"]) / 2 - tss).abs()
                identity = ["chrom", "chromStart", "chromEnd", "gene_id", "Regulated"]
                frames[dataset] = pairs[identity].assign(distance=distance)
            frames[dataset][name] = pairs["score"]
            frames[dataset][f"{name} gated"] = pairs["gated"]
    rows = []
    for dataset, frame in frames.items():
        frame = frame.fillna(0).reset_index()
        bands = [("all", frame)] + [
            (band, frame[(frame["distance"] >= lo) & (frame["distance"] < hi)])
            for band, (lo, hi) in BANDS.items()
        ]
        for suffix in ("", " gated"):
            columns = [f"{name}{suffix}" for name in feature_sets]
            for band, part in bands:
                bench = evaluate.benchmark(part, columns)
                rows.append(bench.assign(dataset=dataset, gate=bool(suffix), band=band))
    table = pd.concat(rows, ignore_index=True)
    folder = out / "accuracy"
    folder.mkdir(parents=True, exist_ok=True)
    stem = "+".join(feature_sets) + ("" if trained_on == TRAIN else f".train_{trained_on}")
    stem += "" if options["bands"] == "all" else f".bands_{options['bands']}"
    table.to_csv(folder / f"{stem}.tsv", sep="\t", index=False)
    scored = pd.concat(
        {dataset: frame.fillna(0) for dataset, frame in frames.items()}, names=["store"]
    )
    scored.reset_index().to_parquet(folder / f"{stem}.pairs.parquet")
    pd.set_option("display.width", 250)
    columns = ["dataset", "gate", "band", "score", "AUPRC", "AUPRC_low", "AUPRC_high",
               "delta_AUPRC", "delta_AUPRC_low", "delta_AUPRC_high", "precision"]  # fmt: skip
    summary = table.loc[table["band"] == "all"].reindex(columns=columns)  # one set: no deltas
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
