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

## Results (2026-11-08)

Held-out AUPRC, models trained on Xu, ungated; Δ from the base set, * when the 95 % interval
excludes 0. Tables: `$OUT/accuracy/v3_multiome+v3_attr+v3_attr_max+v3_motifs+v3_families+v3_cbp+v3_covered.tsv`
and `$OUT/accuracy/pl_enc+enc_attr+enc_motifs+enc_families+enc_cbp+enc_covered.tsv`.

| added | to v3 (0.630 / 0.608 / 0.587) | to `pl_enc` (0.683 / 0.655 / 0.649) |
|---|---|---|
| `element_attr_pos_sum` | -0.000 / +0.000 / -0.001* | -0.000 / +0.000 / -0.000 |
| `element_attr_max` | +0.008* / +0.010* / +0.012* | |
| motif counts | +0.000 / -0.001 / -0.004 | +0.001 / +0.002 / +0.003 |
| families | +0.018* / +0.017* / +0.023* | +0.002 / +0.003 / +0.005 |
| all (`cbp`) | +0.023* / +0.020* / +0.024* | +0.005 / +0.005 / +0.006 |
| `element_is_covered` (control) | -0.001* / -0.000 / -0.001* | -0.000 / -0.000 / -0.000 |

- **Primary criterion: not met.** On the ENCODE marks, `cbp` adds +0.005 / +0.005 / +0.006 with
  intervals across 0 (Xu [-0.001, +0.012]).
- On v3, without ChIP, `cbp` adds +0.02 on all three datasets, about 40 % of what the ENCODE marks
  add (+0.053 / +0.047 / +0.062); the families carry most of it. Coverage alone adds nothing, so
  the gain is not "the element is a bulk ATAC peak".
- Expectations: `element_attr_pos_sum` was expected to be the best feature; it adds nothing over
  ARC (its coefficient is about 0: the counts attribution restates accessibility). The largest
  attribution adds +0.01. Coefficients on v3 (`v3_families`): GATA +0.18, CTCF -0.15, ETS +0.06,
  KLF/SP +0.01, AP-1 -0.03; GATA and CTCF as expected, AP-1 not positive, KLF/SP not negative.
- Mechanism: on v3 the gain is at 10-50 kb (+0.034 to +0.051 for `cbp`), as expected; false
  positives in inactive elements at 70 % recall fall on Xu (236 -> 215) and Wang (263 -> 254), not
  on IGVF (300 -> 300; 259 with the families only). On `pl_enc` the small gain is at 50 kb and
  beyond, and inactive false positives fall only on Wang (224 -> 198).
- Exploratory enrichment (step 2, evaluation labels): GATA hits in 75 % of functional against
  57 % of other CRISPR elements (log2 odds +1.22 [0.88, 1.56]), CTCF depleted (-0.98 [-1.49,
  -0.55]), KLF/SP enriched (+0.85), AP-1 neutral (-0.07); element AUROC of
  `element_attr_pos_sum` 0.661 [0.628, 0.686], `element_attr_max` 0.645, motif hits 0.586.

### Decision

ChromBPNet's sequence features carry part of the element-activity information that the ENCODE
marks carry, and little beyond it: they are worth +0.02 where there is no ChIP and +0.005 (n.s.)
where there is. The validation screens and lines are not run, as the primary criterion failed. Not
tested (post hoc, if wanted): `cbp` on top of v3 + `element_ctcf_motif_odds`, the reference-only
predictor on `main`, which overlaps the CTCF family.

## Post hoc: on top of the CTCF motif predictor (added 2026-11-08, after the results above)

The families include CTCF, which overlaps `element_ctcf_motif_odds` (the reference-only `ctcf_motif`
predictor on `main`, +0.016 / +0.018 / +0.017 on v3). Base `ctcf_odds` = v3 +
`element_ctcf_motif_odds`; sets + families, + `element_attr_max`, + `cbp` and + `cbp` with
`element_attr_max`. Same models and pairs; paired differences from `ctcf_odds`.

### Post hoc result

Base `ctcf_odds` 0.646 / 0.625 / 0.604 (table
`$OUT/accuracy/ctcf_odds+ctcf_families+ctcf_attr_max+ctcf_cbp+ctcf_cbp_max.tsv`):

| added to v3 + CTCF motif | AUPRC | Δ |
|---|---|---|
| families | 0.654 / 0.631 / 0.616 | +0.008* / +0.006 / +0.012* |
| `element_attr_max` | 0.655 / 0.634 / 0.617 | +0.009* / +0.009* / +0.014* |
| `cbp` | 0.659 / 0.635 / 0.616 | +0.013* / +0.009 / +0.013* |
| `cbp` + `element_attr_max` | 0.662 / 0.636 / 0.618 | +0.016* / +0.011 / +0.015* |

ChromBPNet adds about +0.01 to +0.016 beyond the CTCF motif predictor. With the motif odds in the
model the CTCF family's coefficient falls to about 0 (+0.007 to +0.030; the motif odds keep
-0.15), while GATA (+0.17) and the largest attribution (+0.48 to +0.55) keep theirs. The last set
is 0.662 / 0.636 / 0.618 ungated and 0.657 / 0.629 / 0.550 with the gate (paper's v3: 0.626 /
0.602 / 0.523), with no ChIP; it was chosen after seeing the results, so expect it to shrink.

## Validation of the post hoc set (written 2026-11-08, before running it)

Sets: `v3_multiome`, `ctcf_odds`, `v3_cbp` (v3 + ChromBPNet) and `ctcf_cbp_max` (v3 + CTCF motif +
ChromBPNet + `element_attr_max`), paired differences from `v3_multiome`.
- K562 screens of the validation file (`validation.py`, models fitted on all Xu chromosomes).
- Lines (`celltypes.py`, K562-trained models on each line's own CRISPR pairs), with the features
  computed from the line's own ChromBPNet model: the 2026 ATAC model of the line, the one with
  more selected regions when there are two (GM12878); Jurkat has only a DNase model, which is used
  and reported as such. WTC11 c5 and d0 share the WTC11 model.
- Expectations: K562 screens and GM12878, HCT116 gain; WTC11 loses, as the CTCF motif did there
  (-0.034 / -0.051). The lines have 7-40 positives, so only large changes are readable.

## Cell-type lineage motifs instead of K562's families (written 2026-11-08, before computing them)

The families above are K562's: GATA, the largest family weight, is erythroid and absent from the
GM12878 and HCT116 hits, so a K562-trained weight on it cannot transfer. Replacement, the same in
every cell type and chosen without CRISPR labels (`lineage_motifs.py`):

- For cell type c (K562, GM12878, HCT116, WTC11, Jurkat; each its ChromBPNet model's instances) and
  positive canonical cluster m, the share s(c, m) of c's hits (positive patterns, non-canonical
  classes dropped, a hit of both heads counted once), and its enrichment
  r(c, m) = (s(c, m) + 1e-4) / (mean of s(c', m) over the four other cell types + 1e-4).
- c's lineage clusters: r(c, m) >= 3 and s(c, m) >= 0.005. CTCF is never one (it is a feature of
  its own). The lists are reported before any accuracy run.
- Features (table `chrombpnet_lineage`): `element_n_lineage_hits`, the hits of c's lineage
  clusters in the element, and `element_is_lineage`.
- Sets, against v3 and v3 + CTCF motif: `lin` = attribution (`element_attr_pos_sum`,
  `element_attr_max`), motif counts, `element_is_ctcf` and the two lineage columns, in place of the
  five K562 families. Scored on K562 held out, the K562 validation screens and the lines, next to
  the pre-registered `ctcf_cbp_max`.
- Expectation: in K562 about the same as the families (the lineage clusters should include GATA);
  on the lines better than the K562 families.

### The lineage clusters (computed 2026-11-08, before any accuracy run)

`/scratch/$USER/sce2g/chrombpnet/lineage_motifs.tsv`; share of the cell type's hits and enrichment:

- K562: ARNTL (an E-box cluster; 0.193, x1931), HIC (0.052), MAF-NFE (0.014, x145), GATA (0.120, x15), YY, ATF.
- GM12878: REL, RELB, IKZF1, POU2F1, EBF, IKZF, IRF::IRF (0.082, x47), ELF-GABP (0.412, x5.6), JUND, ATF.
- HCT116: CAMTA-DNTTIP, ZBTB7A (0.084), NFI, FOS-JUN (0.112, x4.4).
- WTC11: ZIC, SOX, NANOG-POU, POU, RFX, SIX, TEAD, TFAP, ZBTB, BHLH-HEY.
- Jurkat (DNase model): TCF-TFAP (0.106, x1057), CAMTA2, ZNF606, RUNX2::TCF, ETV::ETV, TCF, CBFB, CBFB-RUNX (0.275, x8).

Each is the cell type's known lineage program (erythroid, B cell, epithelial AP-1, pluripotency,
T cell). The first run let `CTCF_pos_low` into HCT116's list; the rule excludes every CTCF cluster,
as written above, and the table was recomputed.

## Validation and lineage results (2026-11-08)

`attr` = `element_attr_pos_sum`, `element_attr_max` and the two motif counts; `fam` adds the five
K562 families, `lin` adds `element_is_ctcf` and the two lineage columns. AUPRC (Δ from the base).

| set | K562 held out | K562 validation screens |
|---|---|---|
| v3 | 0.630 / 0.608 / 0.587 | 0.471 / 0.528 / 0.497 |
| v3 + attr + fam | 0.656 / 0.630 / 0.613 (+0.026* / +0.022* / +0.027*) | 0.523 / 0.577 / 0.538 (+0.051* / +0.049* / +0.041*) |
| v3 + attr + lin | 0.654 / 0.634 / 0.618 (+0.024* / +0.026* / +0.032*) | 0.520 / 0.578 / 0.548 (+0.049* / +0.050* / +0.051*) |
| v3 + CTCF motif | 0.646 / 0.625 / 0.604 | 0.501 / 0.552 / 0.512 |
| + attr + fam (`ctcf_cbp_max`) | 0.662 / 0.636 / 0.618 (+0.016* / +0.011 / +0.015*) | 0.531 / 0.590 / 0.541 (+0.030 / +0.039* / +0.029) |
| + attr + lin | 0.659 / 0.640 / 0.622 (+0.013* / +0.014* / +0.019*) | 0.531 / 0.595 / 0.554 (+0.030 / +0.043* / +0.042*) |

Lines (K562-trained models, each line's own ChromBPNet model and lineage clusters; Δ from v3):

| set | GM12878 (18) | HCT116 (36) | WTC11 c5 / d0 (40) | Jurkat (7) |
|---|---|---|---|---|
| v3 | 0.534 | 0.348 | 0.251 / 0.227 | 0.268 |
| + CTCF motif | 0.560 | 0.386 | 0.217 / 0.176 | 0.557* |
| + attr + fam | 0.560 | 0.390 | 0.241 / 0.222 | 0.418 |
| + attr + lin | 0.552 | 0.382 | 0.227 / 0.193 (-0.034*) | 0.290 |
| + CTCF motif + attr + fam | 0.597 (+0.063) | 0.409 (+0.061) | 0.222 / 0.195 | 0.641* |
| + CTCF motif + attr + lin | 0.567 | 0.403 | 0.200 / 0.167 (-0.060*) | 0.555* |

- K562: the lineage columns match the families (the expectation), and the gain replicates on the
  validation screens, larger than on the training pairs. The lineage hit count carries a weight
  of +0.51.
- Lines: **the lineage columns do not beat the families** (the expectation is not met): they are
  0.01-0.03 lower everywhere, within noise. GM12878 and HCT116 lean positive with every ChromBPNet
  set (up to +0.06, n.s. with 18 and 36 positives); WTC11 loses with every set that carries CTCF
  information (significantly on d0 for the lineage sets), as the CTCF motif did; Jurkat's 7
  positives cannot be read.
- Reading: in other cell types the K562 GATA indicator is 0 everywhere, so the family model falls
  back on CTCF, AP-1, ETS and KLF/SP terms that exist in every cell type; the lineage column asks
  one K562-trained weight to mean the same for SOX/POU in WTC11 as for GATA in K562, which these
  lines cannot confirm. Transfer beyond K562 is not shown for either encoding.
