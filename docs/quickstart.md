# Quickstart

## Command line

`sce2g run` takes a config file and a sample table (one row per cell cluster):

| sample | fragments | rna | models |
|---|---|---|---|
| T_cells | T.fragments.tsv.gz | T.h5ad | multiome_powerlaw_v3 |
| B_cells | B.fragments.tsv.gz | | scATAC_powerlaw_v3 |

```yaml
samples: samples.tsv
results_dir: results
threads: 8
```

```bash
sce2g run --config config.yaml
```

Relative paths are read from the folder of the file that holds them. Other sample columns are
`hic` (a `.hic` file or URL, or a Hi-C cache directory, see {doc}`abc/methods`),
`hic_resolution`, `tss` and `genes`; `models` lists model names (`sce2g models`) or model
directories, comma-separated, and defaults to the config's `models`. Other
config keys are `models` (a list or comma-separated; default `multiome_powerlaw_v3` and
`scATAC_powerlaw_v3`; samples without RNA run only the models that need none), `max_cells`
(20000), `rna_filtered` (true), `score_column` (`e2g_score_qnorm`, the score that pairs are
thresholded on; `e2g_score`, `e2g_score_cv` or `e2g_score_cv_qnorm`), `kendall_null` (none;
`trans`, `far_cis` or `both` computes the Kendall background, see {doc}`methods`),
`specificity` (false; true, with `kendall_null`, also writes its specificity report),
`reference` (`genes`, `tss`, `gtf`; by default the files of the reference directory, see
{doc}`install`) and `abc`, the candidate elements and activity ({doc}`abc/methods`):

```yaml
abc:
  split_summits: false           # cut elements between summits; needs qnorm_method quantile or null
  qnorm_method: rank             # rank, quantile, or null for no quantile normalization
  accessibility_measure: reads   # reads, or density: the cut-site density at the element's peak
```

The v3 models were trained on the defaults.

A legacy scE2G config and cluster table convert with:

```bash
sce2g convert-config legacy/config.yaml --root legacy/ -o config.yaml
```

One cluster without a table:

```bash
sce2g predict -f T.fragments.tsv.gz -r T.h5ad -n T_cells -o results
```

The outputs are described in {doc}`pipeline`.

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
