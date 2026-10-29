import pandas as pd
import pytest

from sce2g import predict


@pytest.mark.parametrize(
    "classes",
    [
        pd.DataFrame({"gene_name": ["A"], "gene_is_ubiquitous_uniform": [True]}),
        pd.DataFrame({"gene_id": ["ENSG1", "ENSG1"], "gene_is_ubiquitous_uniform": [True, False]}),
    ],
)
def test_gene_classes_need_one_row_per_gene_id(classes):
    with pytest.raises(ValueError, match="one row per gene_id"):
        predict.cluster(
            "unused.tsv.gz",
            genes=pd.DataFrame(),
            tss=pd.DataFrame(),
            gene_classes=classes,
            chrom_sizes={"chr1": 1000},
        )
