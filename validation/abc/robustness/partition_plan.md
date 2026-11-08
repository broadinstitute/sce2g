# Regulation by partition in scE2G (plan)

Status (2026-11-08): steps 0 and 1 run on slurm1, on the phase 2 power-law stores
(`OUT=/scratch/$USER/sce2g/phase2/powerlaw`). Step 0's oracle as planned understated the
ceiling: perfect gene choice is worth about +0.08, not +0.02 (below). Step 1 failed its mechanism
check; steps 2-5 are not run. Results at the end of this file.

## Context

The aim is a held-out AUPRC of about 0.70 on the K562 Xu multiome CRISPR pairs (9,686 pairs; the
paper's v3 model has 0.6255). The ABC and element variants, Kendall nulls, ENCODE, megamap and
step 5 features were tested on the other `abc/*` branches.

Valgardson, Swigut & Wysocka, *Regulation by partition predicts enhancer target selection in
mammalian genomes*, bioRxiv 2026.10.23.761042, argue that an enhancer's output is shared among
competing promoters. ABC normalises the other way, per gene over its enhancers. scE2G has no
enhancer-side competition term apart from `n_tss_between` and `n_elements_between`.

Decisions:
- Every change is judged on the 9,686-pair held-out AUPRC (`accuracy.py`). The paper's narrower
  "which gene" metric is only a diagnostic.
- Promoter features come in two tiers: reference-only features, which could ship, and K562 ChIP
  features, kept separate as an experiment, like `encode_features.py`.

## The paper

- **SPIE-seq:** piggyBac insertion of enhancers with an allele-specific readout in F1 hybrid mouse
  ES cells: 724 clonal lines, 29,954 mapped insertions, 18,440 enhancer-gene pairs with an effect.
- **Findings:**
  - The insertion's position, not the enhancer's identity, decides the target.
  - Effects decay with log distance in a similar way across enhancers, and TAD boundaries limit
    target choice beyond what distance and contact explain.
  - An enhancer usually activates only one or two promoters. It often skips the nearest one (18 %
    of insertions bypass at least one promoter), and skipping increases with the number of
    competing promoters.
- **Model (RbP):** r_i = attractiveness_i + β_d log d_i + β_c contact_i, followed by a softmax over
  the enhancer's candidate promoters with a learned temperature (T = softplus(θ) + 0.1). The terms:
  - Attractiveness is a three-layer MLP on six promoter features: GC and TA dinucleotide content
    in [TSS - 1000, TSS + 500) on the gene's strand, FANTOM5 CAGE dynamic range (p95 - p5 of
    log(TPM + 1)) and Gini, and promoter H3K27ac and H3K27me3.
  - Contact is a Micro-C O/E predicted from sequence by a neural network. Experimental Micro-C
    and AlphaGenome gave similar results.
  - Ordinal heads predict the effect size.
  - Trained on mouse chromosomes 5-19 and X; applied to human without retraining, with the
    features quantile-mapped to the mouse scale.
- **Results (AUCPR):**
  - SPIE-seq, held-out chromosomes 1-2: RbP 0.91, XGBoost with 422 features 0.85, rE2G retrained
    0.70, AlphaGenome 0.68.
  - **K562 CRISPRi: RbP 0.91, ENCODE-rE2G-extended 0.87, 1/distance 0.80.** These are computed
    only on elements with at least one positive and at least two tested genes: 231 elements, 1,069
    pairs, 292 positives from `EPCrisprBenchmark_combined_data.training_K562`. Other models' scores
    are reconditioned as p_i / (1 - ∏_j (1 - p_j)) over the element's genes.
  - GTEx fibroblast eQTLs: 0.93 against 0.58 for rE2G. 18 mESC deletions: 0.878 against 0.445 for
    ABC.
  - Gains are largest beyond 100 kb.
  - Ablations: without the partition (an independent sigmoid instead), SPIE-seq drops from 0.91 to
    0.77 (0.82 to 0.46 beyond 100 kb) and K562 from 0.91 to 0.81. Without promoter features,
    SPIE-seq drops only from 0.91 to 0.89.
- **Not released:** no code, weights or GEO accession ("pending"), so RbP cannot be run zero-shot;
  using it means reimplementing the idea.

## What transfers

1. **The partition.** This is the effect with the strongest evidence.
   - Collinearity: for a fixed element, activity is the same for every gene. The element-side
     share of the ABC numerator is therefore the contact share, which is a distance share under
     the power law, and the model already has that.
   - A partition adds information only through gene-specific weights: promoter attractiveness,
     Kendall or ARC-E2G (multiome), or real Hi-C (megamap).
2. **Promoter attractiveness.**
   - Already tested: GC and CpG (E16, `abc/responsiveness`), and `gene_is_ubiquitous_uniform` (a
     binary version of Gini).
   - New: the continuous FANTOM5 dynamic range and Gini, TA content, and promoter H3K27me3 and
     H3K27ac (`encode_features.py` measures these over elements, not promoters).
3. **Not usable:** insertion orientation and identity, and the ordinal effect-size heads.

RbP addresses "which gene". The full benchmark also asks whether an element is functional at all,
probably the larger part of the error. Step 0 measures how much of the gap to 0.70 gene choice can
account for, before anything is built.

## Steps

Scripts in this folder, toy tests in `tests/` loaded with importlib (as
`tests/test_element_sc_features.py`), heavy runs through `run.sbatch`.

### 0. Diagnostics: decide whether to continue

1. `accuracy.py` also writes the CRISPR pairs with their held-out scores as
   `<stem>.pairs.parquet`, as `celltypes.py` does.
2. `partition_benchmark.py PAIRS_PARQUET`. Groups are CRISPR elements. For the v3 multiome and
   scATAC held-out scores, per dataset and per `BANDS` distance band:
   - the full AUPRC (must match the earlier accuracy runs);
   - the **conditioned AUPRC**: elements with at least one positive and at least two tested genes,
     as in the paper, raw and reconditioned with p_i / (1 - ∏ (1 - p_j)). It is the number to put
     next to the paper's 0.87-0.91;
   - the **gene-choice oracle**: in elements with a positive, the negatives set to 0. Its AUPRC is
     the ceiling of any partition feature;
   - the **element oracle**: all pairs of elements without a positive set to 0. Its AUPRC is the
     ceiling of fixing element functionality.
3. Read the accuracy tables of the step 5 competition features in `$OUT/accuracy`, if they were run
   (`z_gene_reciprocal_rank`, `exp_z_gap`, `is_other_promoter`, `n_expressed_tss_between`): they
   are evidence for or against this direction.
4. **Stop rule:** if the gene-choice oracle is less than 0.05 above the baseline, partition
   features cannot reach 0.70 on their own. Record that here and run only steps 1 and 2 as cheap
   checks.

### 1. Share features: no new data, no fitting

`partition_features.py`, table `partition`. Over each store element's candidate genes (expressed
genes with a TSS within 500 kb, the paper's window):
- `arc_share`: arc_e2g_score_i / Σ_j arc_e2g_score_j (multiome; Kendall makes it gene-specific);
- `abc_megamap_share`, from `abc_megamap` (table `megamap`: Hi-C contact, not the power law);
- `contact_share`, a control expected to add nothing over distance.

Each is added to the v3 features in `accuracy.py` and compared with the baseline (paired
differences).

### 2. Promoter attractiveness, gene table `promoter_rbp`

`promoter_features.py`:
- **Tier 1, reference only (production candidates):**
  - `promoter_gc_rbp` and `promoter_ta` over [TSS - 1000, TSS + 500) on the gene's strand, from
    `promoter_sequence` of `responsiveness.py` (`abc/responsiveness`).
  - `gene_cage_range` (p95 - p5 of log(TPM + 1)) and `gene_cage_gini`, from the FANTOM5 human
    phase 1 and 2 CAGE peak TPM matrix (hg38 reprocessing, or hg19 lifted over as the paper did).
    CAGE peaks are assigned to the reference TSSs by position, within 200 bp, keeping the peak
    with the highest mean, so genes are matched by `gene_id`, never by name.
- **Tier 2, K562 ChIP (experiment only):** `promoter_h3k27ac` (ENCFF381NDD) and
  `promoter_h3k27me3` (ENCFF242ENK), the mean fold change over the same window. These use the
  streaming and `interval_means` of `encode_features.py`, with TSS windows as the elements.
- Missing values get the median, not 0, since the models read log(|x| + 0.01). The two tiers are
  tested separately as additions to v3.

### 3. Fitted partition (RbP-lite), held out by chromosome

In `partition_features.py`:
- **Score:** r_i = θ · x_promoter + β_d log d + β_c log contact, plus β_z `kendall_zf_far_cis` for
  multiome. The softmax runs over the element's candidate genes in the store, so fitting and
  scoring use the same denominator, not just the tested genes.
- **Loss:** -Σ_elements log Σ_{i ∈ positives} share_i, with an L2 penalty, on the K562 Xu
  training elements with at least one positive. Fitted with `scipy.optimize.minimize` (L-BFGS),
  about 6-10 parameters. Attractiveness is linear, not an MLP: there are only a few hundred
  elements.
- **No leakage:** for each chromosome c, fit on the others and write the shares of c's pairs into
  one column, `rbp_share`. The outer leave-one-chromosome-out of `accuracy.py` stays clean.
- **Feature sets:** v3 + `rbp_share`, and v3 + `rbp_share` + tier 1.

### 4. Optional: boundaries between element and gene

`n_ctcf_between`: CTCF sites between the element and the TSS, from MA0139.1 motif odds above a
cutoff (reference only, the scan of `seq_gene_features.py`) or from K562 CTCF peaks (tier 2). It
is the paper's TAD boundary finding as a pair feature, next to `n_tss_between`.

### 5. Promote what passes

A feature that passes becomes a predictor module (`src/sce2g/predictors/partition.py` or
`promoter_rbp.py`) by the `add-predictor` skill: `MODULES`, a test in `tests/test_predictors.py`,
`docs/predictors.md` and `docs/methods.md`. The models are then retrained with `sce2g train`.

## Acceptance

- **Primary:** the paired difference in K562 Xu held-out AUPRC, with its 95 % interval above 0.
- **Checks:** no significant loss on Wang or IGVF (`accuracy.py`), on the five K562 validation
  screens (`validation.py`) or on the validation lines (`celltypes.py`).
- **Mechanism, set before running:** the gain must appear at 100 kb and beyond (`BANDS`); a gain
  only below 10 kb is not the partition effect. The conditioned AUPRC of step 0 is reported for
  every feature set.

## Code to reuse

- `sce2g.evaluate`: `crispr_scores`, `benchmark`, `benchmark_auprc`, `crispr_data`,
  `feature_table`.
- `sce2g.train`: `fit`, `read_crispr`.
- `sce2g.store.Store`: `add_features`, `features`, `table`.
- `sce2g.arc.integrate`, `sce2g._intervals.overlap_by_gene`.
- This folder: `accuracy.py` (`held_out`, `BANDS`, `KEYS`), `common.py` (`DATASETS`, `CRISPR`,
  `ROOT`), `megamap_features.py`, `encode_features.py`, `encode_tracks.py`,
  `seq_gene_features.py`; on another branch, `responsiveness.py` (`abc/responsiveness`).

## Verification

- **Toy tests** (`pixi run test`):
  - the shares of an element sum to 1;
  - the reconditioned scores and both oracles equal a brute-force computation;
  - the fit for chromosome c does not change when c's labels are permuted;
  - GC, TA, Gini and the p95 - p5 range match brute force on a toy FASTA and matrix;
  - CAGE peaks are assigned to TSSs by position.
- **Smoke:** `smoke_multiome` (chr21 and chr22) through `run.sbatch`.
- **Full:** `accuracy.py`, then `validation.py` and `celltypes.py`, with the sets `base` (v3),
  `+arc_share`, `+tier1`, `+tier2` and `+rbp`. The baseline must reproduce the earlier accuracy
  runs. Record the time and peak memory of the first run (`seff`) to size the next.

## Results (2026-11-08)

Held-out AUPRC (`accuracy.py`, models trained on Xu, ungated) on the 9,686 pairs; triples are
Xu / Wang / IGVF. Tables: `$OUT/accuracy/v3_multiome+v3_atac+pl_all.{tsv,pairs.parquet,partition.tsv}`
and `$OUT/accuracy/{v3_multiome+arc_share+abc_share+contact_share,pl_all+pl_all_arc_share}.tsv`.
The baselines reproduce the earlier runs exactly (v3 0.630 / 0.608 / 0.587, `pl_all` 0.685 /
0.659 / 0.652).

### Step 0: perfect gene choice is worth about 0.08

- The benchmark has 3,760 CRISPR elements; 411 have a positive. The paper's conditioned set
  (a positive and at least two tested genes) is 228 elements, 1,043 pairs, 278 positives (the
  paper: 231, 1,069, 292 on `combined_data.training_K562`). Only 765 of the 9,225 negatives are in
  elements with a positive, 633 of them at 100 kb or more.

| set | full | gene-choice oracle | element oracle | conditioned | reconditioned |
|---|---|---|---|---|---|
| v3_multiome | 0.630 / 0.608 / 0.587 | 0.646 / 0.627 / 0.606 | 0.849 / 0.834 / 0.828 | 0.795 / 0.787 / 0.772 | 0.842 / 0.843 / 0.833 |
| v3_atac | 0.587 / 0.593 / 0.585 | 0.604 / 0.612 / 0.604 | 0.843 / 0.834 / 0.829 | 0.790 / 0.785 / 0.773 | 0.841 / 0.840 / 0.833 |
| pl_all | 0.685 / 0.659 / 0.652 | 0.702 / 0.678 / 0.670 | 0.845 / 0.832 / 0.828 | 0.790 / 0.781 / 0.773 | 0.842 / 0.842 / 0.834 |

- The gene-choice oracle as planned is 0.015-0.019 above the full AUPRC, below the stop rule's
  0.05. It understates the ceiling: it zeroes the negatives of functional elements but leaves a
  positive that its element's negative outscores where it is. With the positives of each
  functional element given the element's best score instead (`realloc_max`, the perfect choice of
  gene), Xu reaches 0.711 with v3 (+0.081) and 0.762 with `pl_all` (+0.077); Wang and IGVF
  +0.085 / +0.079 and +0.085 / +0.079. 41 of the 461 positives (v3) are outscored by a negative
  gene of their element, 21 of them at 100 kb or more, where AUPRC would go from 0.322 to 0.547
  (`pl_all`: 0.335 -> 0.575). The element oracle is 0.18-0.24 above the full AUPRC.
- On the paper's conditioned metric v3 already scores 0.77-0.80, and reconditioning alone (no new
  feature) raises it to 0.83-0.84, next to the paper's 0.87 for ENCODE-rE2G-extended; the metric
  favours a partition by construction. The paper's file differs, so the numbers are close but not
  comparable.
- Step 5 competition features (step 0.3) were already null: `z_rr` +0.005 / +0.007 / -0.002,
  `zgap` -0.001 / 0.000 / 0.000, `otherprom` -0.002 / -0.002 / -0.002, all intervals across 0.

### Step 1: share features

Candidates: expressed genes (TPM >= 1) with a TSS within 500 kb (11 % of the store pairs, median
6 per element). `partition_features.py` added table `partition` to the three power-law stores
(`Store.remove_features("partition")` removes it).

| added to | arc_share | abc_share | contact_share (control) |
|---|---|---|---|
| v3_multiome | +0.007* / +0.006 / -0.004 | +0.007* / +0.005 / -0.005 | +0.010* / +0.009* / -0.004 |
| pl_all | +0.002 / +0.001 / -0.005 | | |

\* 95 % interval above 0. The control, a distance share without anything gene-specific, does
best, and the gains are at 10-50 kb (+0.012 to +0.020); at 100 kb and beyond IGVF loses 0.04 with
every share. This fails the mechanism criterion set above.

### Gene-choice diagnostic

`gene_choice.py` (K562 Xu stores of phase 2: power law, megamap and K562 Hi-C;
`$OUT/accuracy/v3_multiome+v3_atac+pl_all.gene_choice.tsv`). Within-element AUROC: over the
(positive, negative) pairs of different genes of one CRISPR element, the share where the positive
has the better value (ties 1/2; lower is better for distance and the `n_*_between` counts),
pooled over elements, with 95 % intervals from 1000 bootstrap samples of the elements; top-1 is
the share of positives among an element's best-valued genes. Subsets: the 228 conditioned elements
(278 positives, 959 comparisons); the 42 of them with a positive at 100 kb or more (those
positives only, 181 comparisons); the 36 elements where a negative outscores a positive under the
held-out v3 scores (53 positives, 338 comparisons). Signals are read as the models read them
(aggregate of the overlapping store pairs, the feature's fill without one); `distance` is the
CRISPR element-TSS distance. `kendall_zf_far_cis` equals `kendall_z_far_cis` (the predictor's
default floor) and is left out. \* / - : the paired difference from `distance` has its 95 %
interval above / below 0.

| signal | conditioned | >= 100 kb | beaten | top-1 (cond. / >= 100 kb / beaten) |
|---|---|---|---|---|
| `distance` | 0.89 [0.84, 0.93] | 0.52 [0.43, 0.64] | 0.73 [0.66, 0.81] | 0.89 / 0.50 / 0.56 |
| `v3_multiome` | 0.87 [0.83, 0.90] | 0.59 [0.44, 0.69] | 0.68 [0.56, 0.75] | 0.85 / 0.60 / 0.28 |
| `pl_all` | 0.86 [0.82, 0.90] | 0.57 [0.45, 0.68] | 0.68 [0.58, 0.75] | 0.85 / 0.60 / 0.33 |
| `n_tss_between` | 0.86 [0.82, 0.90]- | 0.54 [0.45, 0.66] | 0.72 [0.65, 0.79] | 0.82 / 0.56 / 0.46 |
| `n_expressed_tss_between` | 0.86 [0.82, 0.91]- | 0.54 [0.45, 0.66] | 0.72 [0.65, 0.80] | 0.84 / 0.57 / 0.53 |
| `n_elements_between` | 0.85 [0.81, 0.90]- | 0.46 [0.35, 0.56]- | 0.70 [0.63, 0.78] | 0.82 / 0.41 / 0.50 |
| `abc_score` | 0.85 [0.79, 0.90]- | 0.46 [0.37, 0.59] | 0.67 [0.58, 0.76]- | 0.84 / 0.48 / 0.44 |
| `arc_e2g_score` | 0.86 [0.83, 0.90] | 0.58 [0.48, 0.67] | 0.71 [0.63, 0.78] | 0.86 / 0.55 / 0.50 |
| `kendall` | 0.64 [0.58, 0.69]- | 0.67 [0.53, 0.75] | 0.51 [0.36, 0.62]- | 0.58 / 0.57 / 0.25 |
| `kendall_z_trans` | 0.63 [0.57, 0.68]- | 0.65 [0.51, 0.74] | 0.52 [0.37, 0.62]- | 0.53 / 0.57 / 0.25 |
| `kendall_z_far_cis` | 0.61 [0.56, 0.67]- | 0.64 [0.50, 0.74] | 0.49 [0.34, 0.60]- | 0.55 / 0.57 / 0.22 |
| `rna_tpm` | 0.46 [0.40, 0.52]- | 0.44 [0.31, 0.54] | 0.50 [0.41, 0.63]- | 0.30 / 0.31 / 0.17 |
| `promoter_atac_rpkm_quantile` | 0.40 [0.32, 0.48]- | 0.55 [0.32, 0.71] | 0.47 [0.28, 0.61]- | 0.29 / 0.31 / 0.17 |
| `gene_nearest_tss_distance` | 0.61 [0.55, 0.66]- | 0.58 [0.51, 0.70] | 0.53 [0.41, 0.61]- | 0.52 / 0.60 / 0.22 |
| `megamap_contact` | 0.86 [0.82, 0.91]- | 0.52 [0.41, 0.63] | 0.70 [0.62, 0.78] | 0.85 / 0.45 / 0.42 |
| `megamap_abc` | 0.87 [0.82, 0.91] | 0.55 [0.45, 0.69] | 0.70 [0.62, 0.79] | 0.86 / 0.60 / 0.50 |
| `k562_hic_contact` | 0.86 [0.79, 0.91]- | 0.49 [0.39, 0.66] | 0.69 [0.60, 0.81] | 0.87 / 0.57 / 0.53 |
| `k562_hic_abc` | 0.86 [0.80, 0.91] | 0.50 [0.39, 0.68] | 0.70 [0.60, 0.82] | 0.86 / 0.60 / 0.53 |

No signal ranks the right gene above distance does: overall, distance (0.89) is the best and most
signals are significantly worse; at 100 kb and beyond, where distance is at chance (0.52), the
Kendall correlation is highest (0.67, difference +0.14 [-0.05, +0.27]) but no interval clears
distance's; in the beaten elements nothing beats distance (0.73) and the Kendall signals are at
chance (0.49-0.52), with Hi-C contact (megamap or K562) no better than distance anywhere. (The
beaten elements are selected by v3's errors, which biases signals correlated with v3 down.) So
the +0.08 ceiling needs a new gene-specific signal; an allocation (softmax, optimal transport,
diffusion) over the present ones has nothing to redistribute by.

### Decision

The ceiling of a perfect choice of gene (+0.08) is above the stop rule, but the share features
realize none of it: those built from gene-specific evidence (Kendall in ARC) add nothing over the
distance-share control, the gains are at 10-50 kb rather than beyond 100 kb, and nothing remains
on top of `pl_all`. Any allocation (softmax, optimal transport, diffusion) only redistributes the
evidence it is given, so the next step is a diagnostic, not a model: in the 41 elements where a
negative gene outscores the positive, which available signal (Kendall z, megamap or K562 Hi-C
contact, promoter marks, expression, CTCF sites between) ranks the positive first more often than
distance does. Step 2 (promoter attractiveness) is not run: promoter CpG / GC lost 0.003 (E16) and
the paper's own ablation puts promoter features at 0.02 on SPIE-seq.
