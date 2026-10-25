import gzip

from sce2g import reference
from sce2g.abc import activity, io, pipeline

GTF = [
    (
        "chr1",
        "gene",
        101,
        900,
        "+",
        'gene_id "ENSG01.1"; gene_type "protein_coding"; gene_name "A";',
    ),
    (
        "chr1",
        "transcript",
        101,
        500,
        "+",
        'gene_id "ENSG01.1"; gene_type "protein_coding"; gene_name "A"; tag "basic";',
    ),
    (
        "chr1",
        "transcript",
        201,
        900,
        "+",
        'gene_id "ENSG01.1"; gene_type "protein_coding"; gene_name "A"; tag "basic"; tag "Ensembl_canonical";',
    ),
    ("chr1", "gene", 2001, 3000, "-", 'gene_id "ENSG02.3"; gene_type "lncRNA"; gene_name "B";'),
    (
        "chr1",
        "gene",
        5001,
        6000,
        "+",
        'gene_id "ENSG03.1"; gene_type "processed_pseudogene"; gene_name "P";',
    ),
    (
        "chrX",
        "gene",
        7001,
        8000,
        "+",
        'gene_id "ENSG04.1"; gene_type "protein_coding"; gene_name "PAR";',
    ),
    (
        "chrY",
        "gene",
        7001,
        8000,
        "+",
        'gene_id "ENSG05.1"; gene_type "protein_coding"; gene_name "PAR";',
    ),
]


def write_gtf(path):
    with gzip.open(path, "wt") as f:
        f.write("##description: test\n")
        for chrom, feature, start, end, strand, attributes in GTF:
            f.write(f"{chrom}\tTEST\t{feature}\t{start}\t{end}\t.\t{strand}\t.\t{attributes}\n")
    return path


def test_genes_from_gtf(tmp_path):
    genes = reference.genes_from_gtf(write_gtf(tmp_path / "test.gtf.gz"))
    assert genes["gene_name"].tolist() == ["A", "B", "PAR"]
    assert genes["start"].tolist() == [200, 2000, 7000]
    assert genes["end"].tolist() == [900, 3000, 8000]
    assert genes["chr"].tolist() == ["chr1", "chr1", "chrX"]
    assert genes["gene_id"].tolist() == ["ENSG01", "ENSG02", "ENSG04"]
    assert genes.attrs["duplicates_dropped"] == 1
    tss = reference.tss_regions(genes)
    assert tss["start"].tolist() == [0, 2750, 6750]
    assert tss["end"].tolist() == [450, 3250, 7250]


def test_pipeline_gencode(tmp_path, ref):
    gtf = write_gtf(tmp_path / "test.gtf.gz")
    (tmp_path / "samples.tsv").write_text("biosample\tDHS\nx\ta.bam\n")
    (tmp_path / "config.yaml").write_text(
        f'biosamplesTable: "{tmp_path}/samples.tsv"\nresults_dir: "{tmp_path}/results"\n'
        f'ref:\n  gencode: "{gtf}"\n  gene_types: [protein_coding]\n'
    )
    config = pipeline.load_config(tmp_path / "config.yaml")
    pipeline.prepare_gencode(config)
    genes = io.read_genes(config.genes)
    assert genes["gene_name"].tolist() == ["A", "PAR"]
    assert config.annotation["gene_types"] == ["protein_coding"]
    assert config.annotation["source"] == str(gtf)
    assert len(config.annotation["sha256"]) == 64
    assert len(activity.prepare_genes(genes, {"chr1": 10_000, "chrX": 10_000})) == 2
    assert io.read_bed(config.tss)["start"].tolist() == [0, 6750]


def test_gencode_files_depend_on_gene_types(tmp_path, ref):
    gtf = write_gtf(tmp_path / "test.gtf.gz")
    names = {}
    for types in (("protein_coding",), ("protein_coding", "lncRNA")):
        config = pipeline.Config(
            biosamples=[], results_dir=str(tmp_path), gencode=str(gtf), gene_types=types
        )
        pipeline.prepare_gencode(config)
        names[types] = io.read_genes(config.genes)["gene_name"].tolist()
    assert names == {
        ("protein_coding",): ["A", "PAR"],
        ("protein_coding", "lncRNA"): ["A", "B", "PAR"],
    }
