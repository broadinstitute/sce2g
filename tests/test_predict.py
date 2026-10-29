import pandas as pd
import pytest

from sce2g import predict


def test_gene_classes_must_be_keyed_by_gene_id():
    by_name = pd.DataFrame({"gene_name": ["A"], "gene_is_ubiquitous_uniform": [True]})
    with pytest.raises(ValueError, match="one row per gene_id"):
        predict.cluster(
            "unused.tsv.gz",
            genes=pd.DataFrame(),
            tss=pd.DataFrame(),
            gene_classes=by_name,
            chrom_sizes={"chr1": 1000},
        )
