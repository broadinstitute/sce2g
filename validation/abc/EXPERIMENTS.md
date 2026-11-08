# Experiments toward a held-out AUPRC of 0.70 (October-November 2026)

Every test below has a branch on `origin` with its scripts in `validation/abc/robustness/` (data
paths in `common.py`, heavy runs through `run.sbatch`). Outputs are on slurm1 under
`/scratch/emattei/sce2g/` (`abc_robustness`, `abc_accuracy`, `phase2`), which is not backed up; the
first round's full report is `abc_robustness/report/REPORT.md` there. This file is the record.

**How to read.**
- AUPRC is the scE2G paper's CRISPR benchmark: 9,686 K562 pairs, 461 positive, each pair scored by
  the max over the predicted pairs overlapping it.
- "Held out": logistic regressions trained on K562 Xu leaving one chromosome out (`accuracy.py`),
  scored on the three K562 datasets. Triples are Xu / Wang / IGVF, ungated. Δ is the paired
  bootstrap difference from the baseline named, * when its 95 % interval excludes 0.
- Baselines: v3 multiome 0.630 / 0.608 / 0.587 (the paper's model; 0.6255 on Xu with the TPM gate),
  v3 scATAC 0.587 / 0.593 / 0.585. ABC-alone tests use ABC's own AUPRC.
- "Validation": the K562 screens of the validation CRISPR file (2,648 pairs, 85 positives; 95 %
  intervals of ±0.04-0.06). "Lines": K562-trained models on the CRISPR pairs of GM12878 (18
  positives), HCT116 (36), Jurkat (7) and WTC11 (40; samples c5 and d0).
- About 200 intervals were computed and the same 461 positives chose the variants, so a few
  marginal results are chance, and agreement across the three K562 datasets is not independent
  replication. Sets added after seeing results are marked post hoc.

## Outcome

- Best on K562, with K562-specific inputs: K562 intact Hi-C + ENCODE marks, 0.711 / 0.681 / 0.675
  (0.712 / 0.686 / 0.679 with the CTCF motif and access dispersion). Power-law contact + ENCODE
  marks: 0.683 / 0.655 / 0.649; megamap + ENCODE marks: 0.692 / 0.663 / 0.656.
- Best without ChIP: v3 + CTCF motif, 0.646 / 0.625 / 0.604; megamap + calibrated Kendall, 0.638 /
  0.625 / 0.605.
- Where the error is (partition step 0): knowing which CRISPR elements are functional would add
  0.18-0.24; choosing the right gene of each functional element 0.08, and no signal tried picks
  that gene better than distance does.
- Promoted to `main`: ABC options (summit split, quantile or no qnorm, cut-site density;
  `abc-options`), the Hi-C cache (`hic-cache`), the Kendall background with the `kendall_z` and
  `arc_z` predictors (`kendall-null`), the `ctcf_motif` predictor (from `abc/s5-seq`) and
  `sce2g.encode` (from `abc/encode` and `phase2`). No model was retrained.

## Round 1: elements, activity and specificity (2026-10-29)

ABC alone unless stated; Δ from current ABC on the paper's MACS2 peaks.

| Test | Branch | Result | Verdict |
|---|---|---|---|
| Panel: MACS2 vs MACS3, subsamples, cell halves, p 0.01, top 100k/200k peaks | `abc-robustness` | MACS3 = MACS2 (Δ +0.006 / 0.000 / -0.002); every perturbation moves AUPRC by ≤ 0.02; per-pair Spearman 0.98-0.99 | ABC is robust to peak calling |
| Summit split (E2): one element per summit | `abc/summit-split`, `-no-qnorm`, `-quantile` | Xu +0.054 (max), +0.043* (one element per site); Wang, IGVF +0.019 / +0.013 shrink to n.s. under other rules; in the model (stores rebuilt, `abc/split-store`) held out -0.003 / -0.009 / -0.006, validation IGVF -0.049* | Partial on Xu's ABC; fails in the model. Rank qnorm zeroes 44-63 % of split activities |
| Kernel activity (E5): Gaussian cut-site density at the summit | `abc/kernel-activity` | ABC Xu +0.027*, Wang +0.003, IGVF 0.000; in v3 +0.011* / +0.003 / -0.004, validation n.s. | Promising on Xu; option `accessibility_measure: density` |
| No qnorm (V4) | `abc/no-qnorm` | Wang +0.008*; validation -0.012 to -0.019 (Xu *); lines no better | Fail |
| Quantile qnorm (E7) | `abc/qnorm-quantile` | Wang -0.004*; validation ±0.001 | Fail |
| Tiles of 500 bp (V2) | `abc/tiles` | Xu +0.041, Wang and IGVF n.s. | Superseded by summit split |
| Signal denominator (V3) | `abc/signal-denominator` | AUPRC -0.007 to 0.000; validation -0.020 to -0.026 (5 of 6 *) | Fail |
| All peaks, no 150k cut (E4) | `abc/cutoff` | ±0.000; q ≤ 0.01: -0.002 | Neutral |
| Density ranking (V1), full peaks (E1), top summit (E14), top-K denominators (E8), site-weighted scores (E6) | `abc/density`, `abc/full-peak`, `abc/top-summit`, `abc/denominators`, `abc/site-scores` | -0.004, -0.010, -0.016, -0.009 / -0.013*, -0.031* (Wang) | Fail |
| Consensus of sub-calls (V5), bagged ABC (E10), one element set for all datasets (E3) | `abc/consensus`, `abc/bagged`, `abc/shared` | Halves Spearman 0.974 → 0.974 / 0.980; shared set +0.011 / -0.005 / -0.005 | Fail |
| MACS3 BEDPE peaks (E15), HMMRATAC (E12) | `abc/macs-bedpe`, `abc/hmmratac` | 0.503 vs 0.512; 0.439 (Δ -0.073*) | Fail |
| Other cell types (E11) | `abc/cross-celltype`, `abc/cross-celltype-split` | All n.s. (7-40 positives per line) | Underpowered |
| Kendall trans background (S1) | `abc/specificity-kendall` (`kendall-null`) | Above-background share falls with distance (0.85 / 0.78 / 0.63 under 10 kb, 0.24 / 0.18 / 0.10 at 1-5 Mb); calls 20-41 % positive vs 4.8 % base rate | Works; upper bounds |
| Far-cis background (S1b): same chromosome, ≥ 10 Mb | `abc/specificity-farcis` | Removes about 60 % of the 1-5 Mb excess | Stricter null |
| Calibrated Kendall z in ARC-E2G (S2) | `abc/accuracy` | Held out -0.004 / +0.005* / +0.003; validation Wang +0.011*, IGVF +0.008* | Mixed |
| ABC relocation background (S3) | `abc/specificity-abc` | Measures neighbourhood density; percentile AUPRC 0.06 | Fail |
| Metacell Kendall background | `abc/metacell` | ARC with metacell z: -0.043* / -0.023* / -0.005 | Fail |
| Hi-C megamap contact (E18) | `abc/megamap` | 0.640 / 0.622 / 0.602 (+0.010, +0.014*, +0.015*); validation n.s. | Promising, not confirmed |
| Megamap + calibrated Kendall | `abc/combined` | 0.638 / 0.625 / 0.605; validation +0.009 / +0.006 / +0.011 (n.s.) | Best of round 1 |
| Screened ABC variants as model features | `abc/variant-features`, `abc/variant-features-max` | Kernel ARC +0.011* / +0.003 / -0.004; summit-split ARC (max) +0.010 / +0.009 / +0.004; the rest -0.013 to +0.005 | No confirmed gain |
| Promoter CpG / GC and Kendall responsiveness (E16) | `abc/responsiveness` | CpG o/e -0.003* everywhere; responsiveness ±0.01 | Fail |
| ABC decomposition, expression features (E17) | `abc/accuracy` | Activity, contact, denominator instead of ARC -0.040 / -0.024 / -0.007; expression IGVF -0.051 | Fail |
| Pooled training on the three datasets (E19) | `abc/accuracy` | +0.001 to +0.003 | Neutral |
| Gradient-boosted trees (E20) | `abc/gbm` | -0.020 / -0.021 / -0.029 (fixed, untuned parameters) | Fail |

`abc/specificity` holds the chr21-22 multiome smoke dataset the specificity scripts are tested on.

## Round 2: published ingredients and step 5 features (2026-10-30)

Pre-registered in `phase2/preregistered_2026-10-30.md` (on slurm1); integration branch `phase2`.
Feature sets: b5 = n_tss_between, promoter_atac_rpkm_quantile, n_nearby_elements,
gene_is_ubiquitous_uniform, n_elements_between; marks = H3K27ac, H3K4me1, H3K4me3, H3K27me3, CTCF
signal, CTCF and EP300 peaks (`abc/encode`); `enc` = b5 + `arc_h3k27ac` + marks; `all` = `enc` +
CTCF motif + access dispersion. Power law (`pl_`), megamap (`mm_`, contact instead of
n_elements_between) and K562 intact Hi-C (`hic_`, addendum) contact.
On `main`, `sce2g.encode` names the mark columns with the `element_` prefix (`element_h3k27ac`,
...); the phase 2 stores and the sets below use the bare names (`h3k27ac`).

| Test | Branch | Result | Verdict |
|---|---|---|---|
| ENCODE marks, power law: `pl_enc` vs v3 | `abc/encode` | +0.053* / +0.047* / +0.062*; validation Xu +0.058*; lines (no EP300) GM12878 +0.019, HCT116 +0.192, WTC11 -0.064 / -0.060 | Large K562 gain; loses on WTC11 |
| ENCODE marks, megamap: `mm_enc` vs megamap | `abc/encode`, `abc/megamap` | +0.052* / +0.045* / +0.057*; validation Xu +0.066* | Large K562 gain |
| K562 Hi-C (addendum): `hic_enc` vs `hic` | `phase2` | 0.711 / 0.681 / 0.675 vs 0.659 / 0.636 / 0.618; validation Xu 0.557 vs 0.493* | Best on K562; K562-only |
| Our additions on top: `all` vs `enc` | `phase2` | pl +0.002 / +0.004 / +0.004, mm +0.001 / +0.005 / +0.004, hic +0.002 / +0.005 / +0.004 (all n.s.) | Hypothesis (+0.005) not confirmed |
| Floored far-cis Kendall z in ARC: `all_zf` vs `all` | `abc/s5-model` | -0.002 to +0.002, n.s. | No gain |
| No single-cell Kendall: `bulk` (abc_h3k27ac) vs `enc` | `phase2` | pl -0.025* / -0.008* / 0.000; mm -0.026* / -0.008* / +0.001 | Kendall helps on Xu |
| CTCF motif odds: v3 + `element_ctcf_motif_odds` | `abc/s5-seq` | +0.016* / +0.018* / +0.017*; validation Xu +0.029*; lines GM12878 +0.026, HCT116 +0.038, Jurkat +0.29 (7 positives), WTC11 -0.034 / -0.051 | Promoted (`ctcf_motif`) |
| CTCF ChIP peaks instead of the motif | `abc/encode` | +0.003 / +0.003 / +0.004 (n.s.) | Motif better |
| H3K27ac only: v3 + `h3k27ac` | `abc/encode` | +0.014* / +0.012 / +0.026* | Gain, smaller than all marks |
| Access dispersion: v3 + `access_dispersion` | `abc/s5-sc` | +0.006* / +0.001 / +0.003; with the CTCF motif +0.018* / +0.017* / +0.017* | Small |
| Single-cell element features (`elem`: z_best_any, dispersion, short-fragment share, CTCF motif in bits, other promoter) | `abc/s5-sc` | +0.014* / +0.002 / +0.004; validation Xu +0.033* | Xu only |
| Competition and rank features (addendum retest, base v3 + CTCF motif) | `abc/s5-sc`, `abc/s5-model` | z rank +0.005 / +0.007 / -0.002, gene-z rank +0.002 / +0.003 / +0.002, z gap 0.000, ABC rank -0.001 / -0.004 / -0.001 (all n.s.); other promoter -0.002 | Fail |
| Gene neighbourhood (nearest TSSs), expressed TSSs between | `abc/s5-seq` | -0.002* / -0.002* / -0.001 | Fail |
| CTCF terms and the WTC11 loss (post hoc): `noctcf` | `phase2` | WTC11 still -0.064 / -0.091 (mm) | CTCF terms are not the cause |
| Marks mapped onto K562's scale (post hoc 2): `enc6q` vs `enc6` | `abc/encode` (`encode_qnorm.py`) | WTC11 +0.022 / +0.030 (pl), GM12878 +0.032, HCT116 -0.032; WTC11 still below v3 (0.21 / 0.20 vs 0.25 / 0.23) | Narrows, does not close |
| Calibrated Kendall z with megamap | `abc/combined` | -0.004 / +0.004 / +0.001 | No gain |

## Partition (2026-11-08)

Valgardson, Swigut & Wysocka 2026 (regulation by partition: an enhancer's output shared among
competing promoters). Branch `abc/partition`, `partition_plan.md` for the full results.

| Test | Result | Verdict |
|---|---|---|
| Step 0 oracles (v3) | Perfect gene choice within functional elements 0.711 / 0.693 / 0.672 (+0.08); perfect element functionality 0.849 / 0.834 / 0.828; 41 positives outscored by a negative gene of their element, 21 at ≥ 100 kb | Ceiling +0.08 |
| Step 1 element-side shares (expressed genes within 500 kb) | v3 + `arc_share` +0.007* / +0.006 / -0.004; the distance-share control +0.010* / +0.009* / -0.004; gains at 10-50 kb, IGVF -0.04 at ≥ 100 kb; on `pl_all` +0.002 / +0.001 / -0.005 | Fail (mechanism check) |
| Gene-choice diagnostic: within-element AUROC of each signal | Distance 0.89 on the conditioned elements, best of all; nothing beats it at ≥ 100 kb (distance 0.52, Kendall 0.67 n.s.) or in the elements v3 gets wrong (Kendall at chance, Hi-C no better) | No signal for a partition; stop |

## ChromBPNet sequence features (2026-11-08)

ENCODE's ChromBPNet model of K562 ATAC-seq ENCSR868FGK (annotation ENCSR893SUD): counts
contribution scores and MotifCompendium motif instances of each element; no STARR-seq or MPRA
data. Branch `abc/chrombpnet`, `chrombpnet_plan.md` (pre-registered) for the full results.

| Test | Result | Verdict |
|---|---|---|
| Coverage gate | Selected regions cover 71-77 % of store elements, 94.9 % of functional and 89.4 % of other CRISPR elements; coverage alone adds -0.001 | No leak; fill 0 |
| On v3 (no ChIP) | Families (GATA, AP-1, CTCF, ETS, KLF/SP) +0.018* / +0.017* / +0.023*; all features +0.023* / +0.020* / +0.024*, at 10-50 kb; summed attribution 0.000, max attribution +0.008* / +0.010* / +0.012* | +0.02 without ChIP |
| On the ENCODE marks (`pl_enc`, primary) | All features +0.005 / +0.005 / +0.006, intervals across 0 | Fail: little beyond the marks |

## Library branches

| Branch | What | Status |
|---|---|---|
| `abc-options` | Summit split, quantile qnorm or none, cut-site density (`abc:` config keys) | On `main` |
| `hic-cache` | Hi-C read from a cache directory, URLs kept in the `hic` column | On `main` |
| `kendall-null` | Kendall background (trans and far-cis nulls), `kendall_z` and `arc_z` predictors, specificity report | On `main` |
| `phase2` | Integration of round 2, environment with bioconda pyBigWig and pysam | Library part on `main` |
