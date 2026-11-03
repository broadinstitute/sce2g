import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pysam
import pytest

SCRIPT = Path(__file__).parents[1] / "validation" / "abc" / "robustness" / "seq_gene_features.py"
CONSENSUS = "TGGCCACCAGGGGGCGCTA"  # the best base of each MA0139.1 position
COMPLEMENT = str.maketrans("ACGTacgt", "TGCAtgca")


def _script():
    spec = importlib.util.spec_from_file_location("seq_gene_features", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _script()


def _random(rng, n, alphabet="ACGT"):
    return "".join(rng.choice(list(alphabet), n))


def _brute_best(seq, start, end):
    """Best MA0139.1 log2-odds over the windows in [start, end) of seq, both strands."""
    counts = script.CTCF
    pwm = np.log2((counts + 0.25) / (counts.sum(axis=0) + 1) / 0.25)
    best = -np.inf
    for p in range(start, min(end, len(seq)) - 18):
        window = seq[p : p + 19].upper()
        if set(window) - set("ACGT"):
            continue
        for w in (window, window.translate(COMPLEMENT)[::-1]):
            best = max(best, sum(pwm["ACGT".index(b), k] for k, b in enumerate(w)))
    return best if np.isfinite(best) else np.nan


def _scores(seq, intervals):
    starts, ends = (np.array(x, np.int64) for x in zip(*intervals, strict=True))
    codes = script.CODES[np.frombuffer(seq.encode(), np.uint8)]
    return script.best_scores(codes, starts, ends, script.log_odds(script.CTCF))


def _best():
    return script.log_odds(script.CTCF)[:, :4].max(axis=1).sum()


def test_best_scores_match_brute_force():
    rng = np.random.default_rng(0)
    seq = _random(rng, 400, "ACGTacgtN" + "ACGT" * 6)
    seq = seq[:200] + "N" * 30 + seq[230:]
    intervals = [(0, 400), (5, 30), (10, 28), (100, 119), (190, 260), (205, 225), (370, 420)]
    expected = [_brute_best(seq, s, e) for s, e in intervals]
    np.testing.assert_allclose(_scores(seq, intervals), expected)
    assert np.isnan(expected[2])
    assert np.isnan(expected[5])
    assert not np.isnan(expected[6])


def test_planted_motif_on_either_strand_scores_the_maximum():
    rng = np.random.default_rng(1)
    for motif in (CONSENSUS, CONSENSUS.translate(COMPLEMENT)[::-1], CONSENSUS.lower()):
        seq = _random(rng, 100) + motif + _random(rng, 100)
        whole, cut, inside = _scores(seq, [(0, 219), (101, 219), (100, 119)])
        assert whole == pytest.approx(_best())
        assert inside == pytest.approx(_best())
        assert cut < _best() - 1


def _genes():
    return pd.DataFrame(
        {
            "chr": ["chr1"] * 6 + ["chr2"] * 2,
            "gene_id": [f"g{i}" for i in range(8)],
            "gene_tss": [100, 300, 300, 500, 900, 2000, 50, 400],
        }
    )


def test_n_tss_between_counts_strictly_between():
    rng = np.random.default_rng(2)
    genes = _genes()
    starts = rng.integers(0, 2200, 300)
    pairs = genes.sample(300, replace=True, random_state=3).reset_index(drop=True)
    pairs = pairs.assign(start=starts, end=starts + rng.integers(1, 120, 300))
    # midpoint on other genes' TSS (300); midpoint on the pair's TSS, shared with another gene
    pairs.loc[0, ["chr", "gene_tss", "start", "end"]] = ["chr1", 900, 250, 350]
    pairs.loc[1, ["chr", "gene_tss", "start", "end"]] = ["chr1", 300, 250, 350]
    mid = (pairs["start"] + pairs["end"]) / 2
    expected = [
        sum(
            (g.chr == p.chr) and min(m, p.gene_tss) < g.gene_tss < max(m, p.gene_tss)
            for g in genes.itertuples()
        )
        for p, m in zip(pairs.itertuples(), mid, strict=True)
    ]
    counts = script.n_tss_between(pairs, genes)
    np.testing.assert_array_equal(counts, expected)
    assert counts[:2].tolist() == [1, 0]


def test_nearest_other_excludes_only_the_gene_itself():
    genes = _genes()
    members = np.array([True, True, False, False, True, False, True, False])
    tss, chrom = genes["gene_tss"].to_numpy(), genes["chr"].to_numpy()
    for mask in (np.ones(len(genes), bool), members):
        expected = [
            min(
                (abs(tss[j] - tss[i]) for j in range(len(genes)) if j != i and mask[j]
                 and chrom[j] == chrom[i]),
                default=np.nan,
            )
            for i in range(len(genes))
        ]  # fmt: skip
        np.testing.assert_array_equal(script.nearest_other(genes, mask), expected)
    np.testing.assert_array_equal(
        script.nearest_other(genes, members), [200, 200, 0, 200, 600, 1100, np.nan, 350]
    )


def test_main_writes_the_three_tables(tmp_path):
    rng = np.random.default_rng(4)
    genome = tmp_path / "genome.fa"
    chr1 = _random(rng, 1000) + CONSENSUS + _random(rng, 1500)
    genome.write_text(f">chr1 test\n{chr1}\n>chr2\n{_random(rng, 600)}\n")
    with pytest.raises(FileNotFoundError, match="faidx"):
        script.main(tmp_path, "toy", tmp_path / "out", genome)
    pysam.faidx(str(genome))
    store = tmp_path / "toy" / "store"
    store.mkdir(parents=True)
    _genes().to_parquet(store / "genes.parquet")
    elements = pd.DataFrame(
        {"chr": ["chr1", "chr1", "chr2"], "start": [980, 1500, 100], "end": [1100, 1600, 600]}
    )
    elements.assign(element_class="genic").to_parquet(store / "elements.parquet")
    # expressed genes: g0, g4 and g1 (g7's pair is not expressed; other genes have no pairs)
    pairs = pd.DataFrame(
        {
            "chr": ["chr1", "chr1", "chr1", "chr2"],
            "start": [980, 980, 1500, 100],
            "end": [1100, 1100, 1600, 600],
            "gene_id": ["g0", "g4", "g1", "g7"],
            "gene_tss": [100, 900, 300, 400],
            "gene_is_expressed": [True, True, True, False],
        }
    )
    pairs.to_parquet(store / "pairs.parquet")
    script.main(tmp_path, "toy", tmp_path / "out", genome)
    out = tmp_path / "out"
    ctcf = pd.read_parquet(out / "ctcf_motif" / "toy.parquet")
    assert ctcf.columns.tolist() == [*script.ELEMENT, "element_ctcf_motif_odds"]
    pd.testing.assert_frame_equal(ctcf[script.ELEMENT], elements)
    odds = ctcf["element_ctcf_motif_odds"].to_numpy()
    assert odds[0] == pytest.approx(2 ** _best())
    assert (odds[1:] < 2 ** (_best() - 1)).all()
    between = pd.read_parquet(out / "n_expressed_tss_between" / "toy.parquet")
    pd.testing.assert_frame_equal(between[script.PAIR], pairs[script.PAIR])
    # midpoints 1040 (pairs of g0 at 100 and g4 at 900), 1550 (g1 at 300) and chr2
    assert between["n_expressed_tss_between"].tolist() == [2, 0, 1, 0]
    neighbours = pd.read_parquet(out / "gene_neighbourhood" / "toy.parquet")
    pd.testing.assert_frame_equal(neighbours[script.PAIR], pairs[script.PAIR])
    np.testing.assert_array_equal(neighbours["gene_nearest_tss_distance"], [200, 400, 0, 350])
    np.testing.assert_array_equal(
        neighbours["gene_nearest_expressed_tss_distance"], [200, 600, 200, np.nan]
    )
