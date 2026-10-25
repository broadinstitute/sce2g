# Quickstart

## Command line

`sce2g run` takes the legacy scE2G config and cluster table:

| cluster | rna_matrix_file | atac_frag_file | HiC_file | HiC_type | HiC_resolution | alt_TSS | alt_genes | model_dir |
|---|---|---|---|---|---|---|---|---|
| T_cells | T.h5ad | T.fragments.tsv.gz | | | | | | models/multiome_powerlaw_v3 |
| B_cells | | B.fragments.tsv.gz | | | | | | models/scATAC_powerlaw_v3 |

```yaml
cell_clusters: clusters.tsv
results_dir: results
max_cell_count: 20000
threads: 8
```

```bash
sce2g run --config config.yaml
```

Relative paths are read from the config file's folder (`--root` to change it). A `model_dir`
whose last component is a model of the reference directory (`sce2g models`) uses that model; other folders are
read as model directories. Reference files of the legacy config (`genes`, `gene_TSS500`,
`gene_annotations`) are optional: the files of the reference directory are used by default
(see {doc}`install`). `final_score_col` (default `E2G.Score.qnorm`) is the score that pairs are
thresholded on and that the statistics and IGV tracks use. `HiC_file` must be a `.hic` file
(`HiC_type` empty or `hic`).

One cluster without a table:

```bash
sce2g predict -f T.fragments.tsv.gz -r T.h5ad -n T_cells -o results
```

Outputs keep the legacy layout, see {doc}`pipeline`.

## Python

One cluster:

```python
import sce2g.predict

result = sce2g.predict.cluster("T.fragments.tsv.gz", rna_counts=adata_t, name="T_cells")
result.thresholded["multiome_powerlaw_v3"]
```

Every group of an AnnData object, from one fragment file:

```python
for name, result in sce2g.predict.groups("fragments.tsv.gz", "cell_type", rna=adata):
    result.thresholded["multiome_powerlaw_v3"].to_csv(f"{name}.tsv.gz", sep="\t", index=False)
```

`rna` must hold raw counts (`layer=` selects a layer). ABC uses the fragments of every cell of a
group; groups known only from the RNA AnnData leave out cells without RNA, so give the groups of
all ATAC barcodes (for example from a snapatac2 clustering) as `fragment_groups=`. Kendall
correlations use the cells with RNA. Without RNA, pass the groups as a Series indexed by barcode;
only the scATAC models run.
