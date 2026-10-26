# Method conventions

{mod}`sce2g.abc` keeps these choices of the legacy pipeline; the recommended thresholds were calibrated
with them. The table shows what changing each one does to genome-wide K562 predictions (DNase-seq +
H3K27ac, powerlaw contact, threshold 0.017, 106,484 predictions with the defaults).

| Convention | Alternative | Predictions | Overlap with default (Jaccard) | Genes affected |
|---|---|---|---|---|
| TSS of a minus-strand gene is its BED `end` | `end - 1` | 106,488 | 0.9999 | 9 |
| chrX and chrY counts are doubled | no doubling | 106,527 | 0.993 | 717 |
| chrY is not scored | score chrY | 106,743 | 0.998 | 40 |
| Self-promoters are part of the denominator | leave them out | 136,432 | 0.78 | 11,605 |
| All alignments are counted | drop duplicates, secondary and QC-fail reads | 106,484 | 1.0 | 0 |

- **TSS.** Moving minus-strand TSSs by 1 bp changes scores by about 1e-6 (median); a few promoter
  elements stop or start being self-promoters at the ±500 bp boundary.
- **chrX/chrY doubling.** The doubling assumes one X (and one Y) copy; it applies to every sample.
  Without it, chrX elements rank lower in the quantile normalization, chrX loses 40 predictions and
  78 genes change their expressed call. Other chromosomes change slightly because quantile
  normalization is genome-wide.
- **chrY.** Scoring chrY in this female cell line adds 259 predictions on chrY, from reads mapped to
  chrY, and changes nothing elsewhere. For male samples set `contact: {include_chry: true}` in the config,
  `--include-chry` in `sce2g abc predict` or `include_chry=True` in {func}`sce2g.abc.predict.run`.
- **Self-promoters.** Leaving them out of the denominator raises every other score of their gene and
  adds 28% more predictions; the thresholds would need recalibrating.
- **Hi-C pseudocount.** The pseudocount is `min(powerlaw(d), powerlaw(D))` with `D` = 5 kb, which
  equals the powerlaw at every distance. With intact Hi-C on chr22 (threshold 0.027, 1,353
  predictions), `D` = 100 kb gives 1,195 predictions (Jaccard 0.87) and `D` = 1 Mb gives 1,266
  (Jaccard 0.91); the thresholds were calibrated with 5 kb (`validation/abc/pseudocount.py`).
- **Read filtering.** These BAM files have no reads flagged as duplicates or secondary alignments,
  so filtering changes nothing here; for BAM files with marked duplicates, counts would drop.

The script is `validation/abc/conventions.py`.
