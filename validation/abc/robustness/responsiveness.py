"""Promoter responsiveness features (E16) added to the accuracy stores.

python responsiveness.py OUT_ACCURACY OUT_ROBUSTNESS DATASET

Two gene-level estimates of how much a gene responds to its enhancers:
- sequence: CpG observed / expected (`promoter_cpg_oe`) and GC fraction (`promoter_gc`) of
  TSS +/- 500 bp in the hg38 FASTA (CpG-island promoters, mostly housekeeping, respond less to
  distal enhancers); computed once into OUT_ACCURACY/promoter_sequence.parquet;
- Kendall: the share of the gene's cis peak pairs within 100 kb called by
  kendall_background.py (paper peaks; broad peaks left out) minus the gene's trans background
  rate r_g, clipped at 0 (`gene_kendall_resp`), and the mean z_gene of those pairs
  (`gene_mean_z`, clipped at 0).
Added to OUT_ACCURACY/DATASET/store as the gene table `responsiveness`; genes without a value get 0.
"""

import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sce2g import reference
from sce2g.abc import io
from sce2g.store import Store

FASTA = "/data/annotations/human/hg38/IGVFFI0653VCGH.fasta.gz"
WINDOW = 500
NEAR = 100_000


def chromosomes(path, names):
    """(name, upper-case sequence as uint8) of the FASTA chromosomes in ``names``, in file order."""
    name, parts = None, []
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith(">"):
                if name in names:
                    yield name, np.frombuffer("".join(parts).upper().encode(), np.uint8)
                name, parts = line[1:].split()[0], []
            elif name in names:
                parts.append(line.rstrip())
    if name in names:
        yield name, np.frombuffer("".join(parts).upper().encode(), np.uint8)


def promoter_sequence(genes):
    """CpG observed / expected and GC fraction of each gene's TSS +/- WINDOW."""
    tss = np.where(genes["strand"] == "-", genes["end"] - 1, genes["start"]).astype(np.int64)
    out = pd.DataFrame(
        {"gene_id": genes["gene_id"], "promoter_cpg_oe": np.nan, "promoter_gc": np.nan}
    )
    rows = genes.groupby("chr").indices
    for chrom, seq in chromosomes(FASTA, set(rows)):
        c, g = seq == ord("C"), seq == ord("G")
        cg = np.append(c[:-1] & g[1:], False)
        sums = [np.concatenate([[0], np.cumsum(x, dtype=np.int64)]) for x in (c, g, cg)]
        i = rows[chrom]
        lo = np.clip(tss[i] - WINDOW, 0, len(seq))
        hi = np.clip(tss[i] + WINDOW, 0, len(seq))
        n_c, n_g, n_cg = (s[hi] - s[lo] for s in sums)
        length = np.maximum(hi - lo, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out.loc[i, "promoter_cpg_oe"] = np.where(n_c * n_g > 0, n_cg * length / (n_c * n_g), 0)
        out.loc[i, "promoter_gc"] = (n_c + n_g) / length
    return out


def kendall_responsiveness(robustness, dataset):
    """Called share of each gene's near cis pairs minus its background rate, and their mean z."""
    folder = Path(robustness) / dataset / "specificity/kendall"
    pairs = pd.read_parquet(folder / "paper_macs2.pairs.parquet")
    genes = pd.read_parquet(folder / "paper_macs2.genes.parquet").set_index("gene_id")
    near = pairs[(pairs["distance"] < NEAR) & ~pairs["broad"] & pairs["kendall"].notna()]
    by_gene = near.groupby("gene_id").agg(called=("called", "mean"), z=("z_gene", "mean"))
    resp = by_gene["called"] - genes["r_g"].reindex(by_gene.index)
    return pd.DataFrame({
        "gene_id": by_gene.index,
        "gene_kendall_resp": np.clip(resp.to_numpy(), 0, None),
        "gene_mean_z": np.clip(by_gene["z"].to_numpy(), 0, None),
    })  # fmt: skip


def main(accuracy, robustness, dataset):
    accuracy = Path(accuracy)
    cache = accuracy / "promoter_sequence.parquet"
    if not cache.exists():
        promoter_sequence(io.read_genes(reference.load().genes)).to_parquet(cache)
    table = pd.read_parquet(cache).merge(
        kendall_responsiveness(robustness, dataset), on="gene_id", how="left"
    )
    table = table.drop_duplicates("gene_id").fillna(0.0)
    store = Store(accuracy / dataset / "store")
    added = store.add_features(table, "responsiveness", fill=0.0)
    print(f"{dataset}: added {added}")
    print(table.describe().round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
