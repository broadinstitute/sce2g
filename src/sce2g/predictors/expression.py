"""RNA expression of each pair's gene: mean log-normalized expression, pseudobulk TPM, detection."""

import pandas as pd

from sce2g.features import GENE

COLUMNS = ("rna_mean_log_norm", "rna_tpm", "rna_pct_cells")
NEEDS = ("pairs", "genes")
VERSION = 4
AGGREGATE = dict.fromkeys(COLUMNS, "mean")
FILL = dict.fromkeys(COLUMNS, 0)
PARAMS = {}


def compute(inputs) -> pd.DataFrame:
    """RNA metrics of each pair's gene, from the gene table (RNA data only)."""
    genes = inputs.genes
    if genes is None or not set(COLUMNS) <= set(genes.columns):
        return pd.DataFrame(index=pd.RangeIndex(len(inputs.pairs)))
    metrics = genes.drop_duplicates(GENE).set_index(GENE)[list(COLUMNS)]
    return metrics.reindex(inputs.pairs[GENE].to_numpy()).reset_index(drop=True)
