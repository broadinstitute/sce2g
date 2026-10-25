# Single-cell ATAC-seq

ABC runs on pseudobulk accessibility: the fragments of each group of cells (for example a cluster)
are pooled and used as the ATAC signal of that group. Groups should have at least 3 million
(preferably 6 million) unique fragments.

## From a notebook

Groups are any mapping from barcode to label, such as an `obs` column of an AnnData object made by
scanpy or SnapATAC2:

```python
import abcmodel as abc
import snapatac2 as snap

adata = snap.read("pbmc.h5ad", backed=None)
groups = adata.obs["leiden"]

pred = abc.sc.predict_groups("fragments.tsv.gz", groups, flavor="abc")
pred.groupby("group").size()
```

`pred` holds the thresholded predictions of every group with a `group` column. For each group,
peaks are called with MACS3 on that group's reads, candidate regions and activity are computed as
for bulk ATAC-seq, and contact is the powerlaw (pass `hic=abc.contact.HiC(...)` for Hi-C).

To use one set of regions for all groups, e.g. peaks merged by SnapATAC2:

```python
peaks = snap.tl.macs3(adata, groupby="leiden", inplace=False)
merged = snap.tl.merge_peaks(peaks, snap.genome.hg38)
regions = abc.sc.parse_regions(merged["Peaks"])
pred = abc.sc.predict_groups("fragments.tsv.gz", groups, candidate_regions=regions)
```

Element–gene scores of one group as a sparse table (pandas sparse columns; `links.sparse.to_coo()`
gives a SciPy matrix), e.g. to compare with gene expression:

```python
links = abc.sc.link_matrix(pred, group="0")
```

Pseudobulk tracks for a genome browser (requires `figwig`):

```python
abc.sc.write_tracks("fragments.tsv.gz", groups, "tracks", flavor="insertion")
```

## Counting flavors

`flavor` sets how fragments are counted over regions:

| Flavor | Counts | Library size |
|---|---|---|
| `"abc"` | Each fragment split into two reads, `[start, mid)` and `[mid + 1, end)`, as in the legacy ABC scATAC-seq tagAlign conversion | reads |
| `"fragment"` | Fragments overlapping the region | fragments |
| `"insertion"` | Tn5 insertions (`start` and `end - 1`) in the region | insertions |
| `"paired-insertion"` | Fragments with at least one insertion in the region | fragments |

The recommended thresholds were calibrated with `"abc"`, the default. With `"abc"`, results are
identical to running the legacy pipeline on each group's converted tagAlign file.

Counts for any regions, without running ABC:

```python
counts = abc.signal.count_fragments("fragments.tsv.gz", regions, groups=groups, flavor="insertion")
counts.attrs["total"]  # library size of each group
```

To read a fragment file once and reuse it, load it as {class}`abcmodel.signal.Fragments`
(chromosomes and barcodes as integer codes) and pass it instead of the path:

```python
frags = abc.signal.Fragments.read("fragments.tsv.gz")
counts = abc.signal.count_fragments(frags, regions, groups=groups, flavor="insertion")
```
