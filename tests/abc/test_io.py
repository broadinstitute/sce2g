import pytest

from sce2g.abc import io


def test_read_bed_skips_track_and_comments(tmp_path):
    path = tmp_path / "x.bed"
    path.write_text("track name=x\n#comment\nchr1\t1\t5\tA\nchr2\t3\t9\tB\n")
    df = io.read_bed(path)
    assert df.columns.tolist() == ["chr", "start", "end", "name"]
    assert df["start"].tolist() == [1, 3]


def test_read_empty_narrowpeak(tmp_path):
    path = tmp_path / "x.narrowPeak"
    path.write_text("")
    df = io.read_narrowpeak(path)
    assert df.empty
    assert df.columns.tolist() == io.NARROWPEAK
    assert df["start"].dtype == "int64"
    assert io.read_bed(path).columns.tolist() == io.BED3


def test_read_genes_requires_ensembl(tmp_path):
    path = tmp_path / "genes.bed"
    path.write_text("chr1\t1\t5\tA\t0\t+\tNOPE\tprotein_coding\n")
    with pytest.raises(ValueError, match="Ensembl"):
        io.read_genes(path)


def test_read_expression_rejects_text(tmp_path):
    path = tmp_path / "expr.tsv"
    path.write_text("gene\tTPM\nA\t3\n")
    with pytest.raises(ValueError, match="non-numeric"):
        io.read_expression(path)
    path.write_text("A\t3\nA\t5\nB\t1\n")
    assert io.read_expression(path).to_dict() == {"A": 5, "B": 1}


def test_read_gene_list_keeps_first_line(tmp_path):
    path = tmp_path / "ue.txt"
    path.write_text("AARS\nABCF1\n")
    assert io.read_gene_list(path) == ["AARS", "ABCF1"]


def test_chrom_sizes_order(tmp_path):
    path = tmp_path / "sizes.tsv"
    path.write_text("chr2\t10\nchr1\t20\n")
    assert list(io.read_chrom_sizes(path)) == ["chr2", "chr1"]


def test_write_table_matches_pandas(tmp_path):
    import gzip

    import numpy as np
    import pandas as pd

    df = pd.DataFrame(
        {
            "chr": ["chr1", "chr2", "chr3"],
            "start": [1, 2, 3],
            "x": [0.1234565, np.nan, -0.0000001],
            "big": [1e17, 2.5, 1 / 3],
            "flag": [True, False, True],
            "maybe": pd.array([True, None, False], dtype="boolean"),
            "label": ["a", None, "c"],
            "empty": [None, None, None],
        }
    )
    for na in ("", "NaN"):
        expected = df.to_csv(sep="\t", index=False, float_format="%.6f", na_rep=na)
        assert io.format_table(df, na_rep=na) == expected
    io.write_table(df, tmp_path / "t.tsv.gz", na_rep="NaN")
    assert gzip.decompress((tmp_path / "t.tsv.gz").read_bytes()).decode() == df.to_csv(
        sep="\t", index=False, float_format="%.6f", na_rep="NaN"
    )


def test_write_large_gzipped_table(tmp_path):
    import gzip

    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    n = 200_000
    df = pd.DataFrame(
        {
            "chr": rng.choice(["chr1", "chr2", "chrX"], n),
            "start": rng.integers(0, 10**8, n),
            "score": rng.lognormal(-5, 3, n),
            "contact": rng.uniform(-1, 1, n),
            "flag": rng.random(n) < 0.5,
        }
    )
    df.loc[::97, "score"] = np.nan
    io.write_table(df, tmp_path / "t.tsv.gz", na_rep="NaN", threads=4)
    text = gzip.decompress((tmp_path / "t.tsv.gz").read_bytes()).decode()
    assert len(text) > 4 << 20
    assert text == df.to_csv(sep="\t", index=False, float_format="%.6f", na_rep="NaN")
