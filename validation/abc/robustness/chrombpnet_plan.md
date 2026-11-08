# ChromBPNet sequence features of element activity (plan, pre-registered 2026-11-08)

Written before any of these results. Runs on slurm1 on the phase 2 power-law stores
(`OUT=/scratch/$USER/sce2g/phase2/powerlaw`).

## Question

At the 70 % recall cutoff, 236 of v3's 257 false positives on K562 Xu (174 of 202 for `pl_all`) are
pairs of CRISPR elements that regulate none of their tested genes; knowing which elements are
functional would add 0.18-0.24 AUPRC (`partition_plan.md`). Do ChromBPNet's sequence attributions
and motif hits of an element tell functional elements from the others, beyond what the ENCODE marks
already do?

## Data

- K562: the ChromBPNet model of ENCODE's K562 ATAC-seq ENCSR868FGK (annotation ENCSR893SUD,
  released 2026-06-06): counts sequence contribution scores (bigWig ENCFF407GCO), sequence motif
  instances (bigBed ENCFF155LMJ, tar ENCFF394WIA), the selected regions the scores were computed on
  (ENCFF834JBL) and the motif report (ENCFF717SQX). Downloaded to
  `/scratch/$USER/sce2g/chrombpnet/raw/`, checked against the portal's md5 sums.
- No STARR-seq or MPRA data, and no model trained on them (ReporterNet).
- Validation lines, only if K562 passes: the 2026 ATAC models of GM12878, HCT116 and WTC11 (DNase
  for Jurkat, the only one ENCODE has).

## Steps

0. **Coverage (the gate).** The fraction of each store's elements, and of the 3,760 CRISPR elements
   split by functional (a positive) or not, that overlap a selected region. If coverage differs
   between functional and non-functional elements, a missing score leaks the label: report it,
   and set the fill from it before any accuracy run.
1. **Element features** (`chrombpnet_features.py`, table `chrombpnet`, keyed by element):
   - `element_attr_pos_sum`: the sum of the positive counts contributions over the element's bases;
   - `element_attr_max`: the largest per-base contribution;
   - `element_n_motif_hits` and `element_n_motifs`: the motif instances overlapping the element,
     and their distinct patterns;
   - family indicators: an element has a hit of the family. Families are fixed here, before any
     label is looked at, from the motif names of the instances file: GATA (with GATA::TAL
     composites), AP-1 (FOS, JUN, NFE2, BACH, MAF), CTCF, ETS, KLF/SP. How each pattern name maps
     to a family is written down when the file is read, before step 2.
2. **Enrichment (exploratory).** Each pattern's and family's hit rate in functional vs
   non-functional CRISPR elements, with bootstrap intervals over elements. It uses the evaluation
   labels, so it can motivate later work but does not choose the families of step 3.
3. **Accuracy** (`accuracy.py`, models trained on Xu, chromosomes held out, the 9,686 pairs), with
   the false-positive split at 70 % recall for every set:
   - on v3: `v3_multiome`, + `element_attr_pos_sum`, + the two motif counts, + the families,
     + all (`cbp`);
   - on the ENCODE marks: `pl_enc`, and the same four additions.

### Motif families (fixed on reading the instances file, before any label)

The bigBed (1,489,583 hits) names each hit by its MotifCompendium cluster (`<name>_<pos|neg>_<confidence>`),
from the counts or the profile head. Hits are those of positive patterns (`_pos_`) from either head,
without the non-canonical classes (`unvalidated`, `low-complexity`, `tandem-repeats`,
`high-GC/AT`); a hit found by both heads at the same position and with the same cluster counts
once. `element_n_motif_hits` counts them and `element_n_motifs` their distinct clusters. Families:

| family | clusters |
|---|---|
| GATA | `GATA_pos_high` (the file has no separate GATA::TAL composite) |
| AP-1 | `FOS-JUN_pos_high`, `AP1_pos_low`, `MAF-NFE_pos_high` |
| CTCF | `CTCF_pos_high` |
| ETS | `ELF-GABP_pos_high`, `ELF1::ELF1_pos_low`, `GABP::ETV-ETS_pos_high`, `ETV-ETS::AP1_pos_low` |
| KLF/SP | `KLF-SP_pos_high`, `KLF-SP_pos_low`, `SP1_pos_high` |

Negative patterns (`_neg_`, 248,000 hits: GATA, HIC, KLF, NFYB, SNAI-TCF-ZEB, FOS, REST, CTCF) are
counted only in the exploratory enrichment of step 2.

### Gate result and decision (2026-11-08, before any accuracy run)

The selected regions cover 71 % / 77 % / 72 % of the elements of the Xu / Wang / IGVF stores, and
94.9 % of the 411 functional CRISPR elements against 89.4 % of the 3,349 others (Xu store). The
regions are the peaks of ENCODE's own K562 ATAC-seq, made without the CRISPR data, so coverage is
not a leak of the label; but part of any gain could be "the element is a bulk ATAC peak" rather than
what the model learned from sequence. Decision: keep fill 0 (an element outside the peaks has no
attribution and no called hit) and add a control set with `element_is_covered` alone, on v3 and on
`pl_enc`. The pre-registered `element_attr_max` set is run too.

## Expectations

- `element_attr_pos_sum` beats `element_attr_max` and is the feature with the largest gain.
- Signs in the model: attribution, motif counts, GATA and AP-1 positive; CTCF and KLF/SP negative
  (insulators, promoter-like elements).
- On v3 the gain is large (attribution is a refined accessibility signal and v3 has only ATAC);
  on `pl_enc` it is small (+0.005 to +0.015), since H3K27ac already marks active elements.
- The gain comes from fewer false positives in elements without a positive, mostly at 10-50 kb.

## Acceptance

- **Primary:** `pl_enc` + `cbp` against `pl_enc` on Xu, paired AUPRC difference with its 95 %
  interval above 0, and no significant loss on Wang or IGVF.
- **Mechanism:** fewer false positives in elements without a positive at the 70 % recall cutoff.
- Then the validation screens and the lines; a feature that passes becomes a predictor or an
  `sce2g.encode`-style module.

## Caveat for production

The features need a ChromBPNet model of the cell type: ENCODE has them for many biosamples
(K562, GM12878, HCT116, WTC11, Jurkat), and otherwise one would be trained on the sample's own
ATAC pseudobulk (a GPU job).
