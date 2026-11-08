"""Toy tests of validation/abc/robustness/chrombpnet_features.py."""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyBigWig

SCRIPTS = Path(__file__).parents[1] / "validation" / "abc" / "robustness"


def _script():
    os.environ.setdefault("USER", "ci")
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(
        "chrombpnet_features", SCRIPTS / "chrombpnet_features.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cf = _script()


def test_attributions_match_brute_force(tmp_path):
    rng = np.random.default_rng(0)
    values = rng.normal(0, 1, 300)
    covered = np.zeros(300, bool)
    covered[20:120] = covered[150:260] = True  # per-base records in two regions, gaps elsewhere
    path = str(tmp_path / "contrib.bw")
    bw = pyBigWig.open(path, "w")
    bw.addHeader([("chr1", 300)])
    starts = np.flatnonzero(covered)
    bw.addEntries("chr1", starts.tolist(), values=values[covered].tolist(), span=1, step=1)
    bw.close()
    elements = pd.DataFrame(
        {"chr": ["chr1", "chr1", "chr1", "chr1", "chr2"], "start": [0, 100, 125, 250, 0],
         "end": [50, 200, 145, 400, 10]}
    )  # fmt: skip
    out = cf.attributions(path, elements)
    for i, (_, start, end) in enumerate(elements.itertuples(index=False)):
        mask = covered[start : min(end, 300)] if elements.at[i, "chr"] == "chr1" else []
        v = values[start : min(end, 300)][mask] if len(mask) else np.array([])
        want_sum = np.clip(v, 0, None).sum() if len(v) else 0.0
        want_max = v.max() if len(v) else 0.0
        # bigWig values are float32
        assert np.isclose(out.at[i, "element_attr_pos_sum"], want_sum, atol=1e-4)
        assert np.isclose(out.at[i, "element_attr_max"], want_max, atol=1e-6)
    assert out.loc[2].tolist() == [0.0, 0.0]  # a gap only
    assert out.loc[4].tolist() == [0.0, 0.0]  # a chromosome the file lacks


def test_positive_hits_drop_negative_and_non_canonical_and_heads_count_once():
    instances = pd.DataFrame(
        {"chr": "chr1", "start": [10, 10, 10, 50, 70, 90], "end": [20, 20, 20, 60, 80, 100],
         "name": ["GATA_pos_high", "GATA_pos_high", "CTCF_pos_high", "GATA_neg_high",
                  "unvalidated", "low-complexity"],
         "head": ["counts", "profile", "counts", "profile", "counts", "counts"]}
    )  # fmt: skip
    hits = cf.positive_hits(instances)
    assert hits[["start", "name"]].values.tolist() == [[10, "GATA_pos_high"], [10, "CTCF_pos_high"]]


def test_motif_features_match_brute_force():
    rng = np.random.default_rng(1)
    names = [n for names in cf.FAMILIES.values() for n in names] + ["NRF-NRF1_pos_high"]
    starts = rng.integers(0, 5000, 400)
    hits = pd.DataFrame(
        {"chr": "chr1", "start": starts, "end": starts + rng.integers(5, 20, 400),
         "name": rng.choice(names, 400)}
    )  # fmt: skip
    e_start = rng.integers(0, 5000, 60)
    elements = pd.DataFrame({"chr": "chr1", "start": e_start, "end": e_start + 200})
    out = cf.motif_features(elements, hits)
    for i, (_, start, end) in enumerate(elements.itertuples(index=False)):
        inside = hits[(hits["start"] < end) & (hits["end"] > start)]  # half-open overlap
        assert out.at[i, "element_n_motif_hits"] == len(inside)
        assert out.at[i, "element_n_motifs"] == inside["name"].nunique()
        for family, family_names in cf.FAMILIES.items():
            assert out.at[i, f"element_is_{family}"] == int(inside["name"].isin(family_names).any())


def test_crispr_coverage_by_function(tmp_path):
    pairs = pd.DataFrame(
        {"chrom": "chr1", "chromStart": [0, 0, 100, 300], "chromEnd": [50, 50, 150, 350],
         "Regulated": [True, False, False, False]}
    )  # fmt: skip
    path = tmp_path / "pairs.parquet"
    pairs.to_parquet(path)
    regions = pd.DataFrame({"chr": ["chr1"], "start": [40], "end": [120]})
    table = cf.crispr_coverage(path, regions)
    assert table.loc[True].tolist() == [1, 1.0]  # the element at 0-50 has a positive
    assert table.loc[False].tolist() == [2, 0.5]


def _error_split():
    spec = importlib.util.spec_from_file_location("error_split", SCRIPTS / "error_split.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_error_split_counts_false_positives_by_element_function():
    es = _error_split()
    pairs = pd.DataFrame(
        {"chrom": "chr1", "chromStart": [0, 0, 100, 200, 300, 400],
         "chromEnd": [50, 50, 150, 250, 350, 450],
         "Regulated": [True, False, True, False, False, False],
         "score": [0.9, 0.8, 0.5, 0.7, 0.6, 0.1]}
    )  # fmt: skip
    # recall 0.7 of 2 positives needs both: cutoff 0.5 calls the first five pairs
    assert es.split(pairs, "score") == {"tp": 2, "fp_inactive": 2, "fp_wrong_gene": 1}


def test_enrichment_auroc_and_odds_match_brute_force():
    spec = importlib.util.spec_from_file_location(
        "chrombpnet_enrichment", SCRIPTS / "chrombpnet_enrichment.py"
    )
    ce = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ce)
    rng = np.random.default_rng(3)
    y = rng.random(80) < 0.3
    x = rng.integers(0, 5, 80).astype(float)  # with ties
    pairs = [(a, b) for a in x[y] for b in x[~y]]
    want = np.mean([1.0 if a > b else 0.5 if a == b else 0.0 for a, b in pairs])
    assert np.isclose(ce.auroc(y, x), want)
    hit = rng.random(80) < 0.4
    a, b, c, d = (hit & y).sum(), (~hit & y).sum(), (hit & ~y).sum(), (~hit & ~y).sum()
    want = np.log2((a + 0.5) * (d + 0.5) / ((b + 0.5) * (c + 0.5)))
    assert np.isclose(ce.log2_odds(y, hit), want)


def _lineage():
    spec = importlib.util.spec_from_file_location("lineage_motifs", SCRIPTS / "lineage_motifs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_lineage_table_calls_enriched_clusters_but_never_ctcf():
    lm = _lineage()

    def hits(counts):
        names = [n for n, k in counts.items() for _ in range(k)]
        return pd.DataFrame({"chr": "chr1", "start": range(len(names)), "end": range(1, len(names) + 1),
                             "name": names})  # fmt: skip

    table = lm.lineage_table({
        "A": hits({"GATA_pos_high": 300, "CTCF_pos_high": 400, "KLF-SP_pos_high": 300}),
        "B": hits({"IRF_pos_high": 200, "CTCF_pos_high": 100, "KLF-SP_pos_high": 700}),
        "C": hits({"TEAD_pos_high": 1, "CTCF_pos_high": 49, "KLF-SP_pos_high": 900, "CTCF_pos_low": 50}),
    })  # fmt: skip
    t = table.set_index(["cell_type", "cluster"])
    assert np.isclose(t.loc[("A", "GATA_pos_high"), "share"], 0.3)
    others = (0.1 + 0.049) / 2  # CTCF_pos_high in B and C
    assert np.isclose(t.loc[("A", "CTCF_pos_high"), "enrichment"], (0.4 + 1e-4) / (others + 1e-4))
    lineage = table[table["is_lineage"]].groupby("cell_type")["cluster"].apply(set).to_dict()
    # CTCF clusters are never lineage (enriched in A, CTCF_pos_low in C); TEAD is below the floor
    assert lineage == {"A": {"GATA_pos_high"}, "B": {"IRF_pos_high"}}


def test_lineage_features_count_hits_of_the_chosen_clusters():
    lm = _lineage()
    hits = pd.DataFrame({"chr": "chr1", "start": [10, 20, 30, 300], "end": [15, 25, 35, 305],
                         "name": ["GATA_pos_high", "GATA_pos_high", "CTCF_pos_high", "GATA_pos_high"]})  # fmt: skip
    elements = pd.DataFrame({"chr": "chr1", "start": [0, 100, 290], "end": [50, 200, 310]})
    out = lm.lineage_features(elements, hits, ["GATA_pos_high"])
    assert out["element_n_lineage_hits"].tolist() == [2, 0, 1]
    assert out["element_is_lineage"].tolist() == [1, 0, 1]
