# Open4Gene hurdle-model association as an E2G feature (plan, pre-registered 2026-11-16)

This plan was written before any of these results. It runs on slurm1 on the phase 2 power-law stores
(`OUT=/scratch/$USER/sce2g/phase2/powerlaw`).

## Question

Open4Gene (github.com/hbliu/Open4Gene v1.1.0, Hongbo Liu et al.) links a peak to a gene with a
hurdle model of the gene's UMIs per cell: `RNA ~ ATAC + log nCount_RNA + percent.mt`. The zero part is
a logit model of whether the gene is detected; the count part is a zero-truncated negative binomial on
the cells that express it. sce2g's link is the Kendall tau-b of log-normalized RNA with binary ATAC,
which v3 multiome uses through `arc_e2g_score`. Open4Gene differs from it in three ways:
- it adjusts for RNA depth and mitochondrial share;
- it separates detection from expression level;
- it counts ATAC cut sites rather than using open or closed.

Does its association, added to v3 or used in place of Kendall, raise held-out AUPRC on K562?

## Method (`open4gene_features.py`, test `test_open4gene.py`)

**Pairs**
- The store pairs overlapping a CRISPR pair of their gene, from the training file and the K562
  screens of the validation file.
- For each, the peaks of the store's Kendall table that overlap it for that gene (the same peak-gene
  pairs as Kendall).

**Cells:** all cells of the RNA matrix (7,821 / 4,574 / 4,459), as `predict.cluster` uses them for
Kendall. The pre-registered 8,882 for IGVF was the paper's cell count of the IGVF run, not the RNA
matrix's (corrected 2026-11-18).

**Fit:** Open4Gene's `AssociationTest` with `Celltype = "All"`, `Binary = FALSE` and
`MinNum.Cells = 5`.
- A pair is tested when at least one cell has no UMIs, at least 5 cells have UMIs, and at least 5
  cells have ATAC.
- ATAC is the number of Tn5 cut sites per cell in the peak: each fragment's start and end − 1,
  counting each fragment once.
- The hurdle likelihood factorizes, so the parts are fitted separately: statsmodels `Logit`, and a
  zero-truncated NB2 with log link and log alpha bounded to [1e-4, 1e4] (`ztnb`, L-BFGS-B with an
  analytic gradient, se from the Hessian). These are pscl's `hurdle(dist = "negbin")` estimates
  (pscl also fits log theta). statsmodels' `TruncatedLFNegativeBinomialP` was the first choice; it
  failed on near-Poisson counts in the smoke run (step 0), and `ztnb` matches it where it converges
  (`test_open4gene.py`).
- Departure: the covariates stay continuous. Open4Gene's code truncates them with `as.integer()`.

**Features** (table `open4gene`, keyed by pair, max over the element's peaks, fill 0):
- `o4g_zero_z` and `o4g_count_z`: the z of ATAC in each part, clipped at 0. The models fit
  log(|x| + 0.01), so a negative z would otherwise count as a positive one.
- `o4g_tested`: the coverage control, 1 when a peak passed the cell thresholds.
- `o4g_zero_r` (`o4g_zero_z` / √cells): diagnostic only. z grows with √cells, but on the log scale that
  shifts all z > 0 pairs of a dataset by one constant.

There is no ARC from Open4Gene: `arc.integrate` calibrates over the pairs it is given, and only the
CRISPR pairs are scored. The logistic regression combines ABC with the association instead.

## Steps

0. **Checks before any accuracy run** (results below, written before step 1 is run):
   - smoke run on chr22 of Xu: fits per second and the share of failed fits;
   - coverage: the share of CRISPR pairs with a tested peak, functional against not. A gap means
     fill 0 carries the label (through expression), and the `o4g_tested` control set is then run;
   - agreement with Kendall: the Spearman correlation of zero-part z, count-part z and Spearman rho
     with `kendall` over the same tests. At ≥ 0.95 Open4Gene says nothing new; the accuracy run goes
     ahead regardless.
1. **Accuracy** (`accuracy.py`: models trained on Xu, chromosomes held out, the 9,686 pairs; paired
   Δ; then `validation.py` on the K562 screens of the validation file):
   - primary: `v3_multiome` against `v3_o4g` = v3 + `o4g_zero_z` + `o4g_count_z`;
   - secondary, Open4Gene in place of Kendall: `abc_kendall` = base5 + `abc_score` + `kendall`
     against `abc_o4g` = base5 + `abc_score` + `o4g_zero_z` + `o4g_count_z`;
   - secondary, on the best set without ChIP: `ctcf_cbp_max` (v3 + CTCF motif + ChromBPNet +
     `element_attr_max`) against `ctcf_cbp_o4g` = `ctcf_cbp_max` + both z values;
   - control: v3 + `o4g_tested`, if step 0 shows a coverage gap.

   base5 is `n_tss_between`, `promoter_atac_rpkm_quantile`, `n_nearby_elements`,
   `gene_is_ubiquitous_uniform` and `n_elements_between`. Any other set is marked post hoc.
2. **Validation cell lines** (GM12878, HCT116, Jurkat, WTC11) only if K562 passes. A pass means the
   primary Δ is above 0 on at least two of the three datasets with the 95 % interval excluding 0, and
   is not negative on the validation screens.

## Expectations

- Zero-part z correlates with Kendall at about 0.7-0.9: both measure the detection-accessibility link
  across cells, and 3′ RNA is mostly zeros and ones.
- `v3_o4g` gains less than +0.01. The Kendall variants tried so far (calibrated z, metacell, far-cis)
  all moved AUPRC by less than 0.01, and the main error is element functionality, not the strength of
  the link.
- If anything helps, it is the depth adjustment in the 10-100 kb band, where Kendall's trans
  background is highest.

## Results

### Step 0 (2026-11-18, written before any accuracy run)

**Smoke run** (chr22 of Xu, 95 tests):
- With statsmodels' truncated NB the count part failed in 44 of 95 tests. Its alpha went negative on
  low-expressed genes, whose counts given expression are near Poisson (mean 1.2-1.4).
- With `ztnb` all 95 count parts fit, and 91 of 95 zero parts. The 4 failures are RPL3, which has 9
  cells without UMIs; they get fill 0, as pscl's z near 0 would.
- Speed: 44 fits per second on 8 workers.

**Full runs** (4 workers each; 2-5 minutes, at most 12 GB):

| | Xu | Wang | IGVF |
|---|---|---|---|
| cells | 7,821 | 4,574 | 4,459 |
| peak-gene tests (peaks, genes) | 12,031 (4,172, 2,195) | 12,227 (4,280, 2,196) | 11,103 (3,997, 2,119) |
| pass the cell thresholds | 11,589 | 12,227 | 10,831 |
| zero part fitted | 11,287 | 12,042 | 10,733 |
| count part fitted | 11,578 | 12,126 | 10,677 |

The tests that fail the thresholds differ by dataset:
- Xu: 442 tests, all because every cell has UMIs for the gene. Its RNA is the deepest, so highly
  expressed genes have no zero cells, Open4Gene's hurdle cannot be fitted, and these genes get fill 0.
- IGVF: 272 tests, with fewer than 5 cells with UMIs.

**Coverage** of the 9,686 benchmark pairs (461 positive): the share with a tested peak.

| | Xu | Wang | IGVF |
|---|---|---|---|
| positive | 0.900 | 0.915 | 0.842 |
| negative | 0.858 | 0.911 | 0.827 |
| positive, TPM ≥ 1 | 0.979 | 1.000 | 1.000 |
| negative, TPM ≥ 1 | 0.950 | 1.000 | 1.000 |

Most untested pairs have TPM < 1, which the gate already sets to 0.

Xu, the training set, has a gap of 4 points (3 among TPM ≥ 1). It comes from highly expressed
genes without zero cells, which are more often negative. So the `o4g_tested` control is run, as
planned.

The share with zero z > 0 is 0.744 / 0.727 / 0.577 for positives and 0.516 / 0.561 / 0.514 for
negatives. For Kendall > 0 it is 0.839 / 0.826 / 0.701 and 0.620 / 0.736 / 0.611.

**Agreement with Kendall**

Over all tests, the Spearman correlation with `kendall` (Xu / Wang / IGVF):

| | Xu | Wang | IGVF |
|---|---|---|---|
| zero-part z | 0.644 | 0.677 | 0.810 |
| count-part z | 0.495 | 0.399 | 0.282 |
| Spearman rho | 0.396 | 0.766 | 0.838 |

On the tested benchmark pairs (max over peaks, clipped at 0):

| | Xu | Wang | IGVF |
|---|---|---|---|
| zero z with Kendall | 0.628 | 0.624 | 0.773 |
| count z with Kendall | 0.488 | 0.414 | 0.311 |
| zero z with count z | 0.241 | 0.110 | 0.125 |

- All are below 0.95, so Open4Gene is not a copy of Kendall.
- The zero-part z sits near the low end of the expected 0.7-0.9.
- The count part is a nearly separate axis.
- Raw Spearman rho agrees poorly in Xu (0.40). It is not adjusted for depth, and Xu's RNA is the
  deepest.

### Step 1: accuracy (2026-11-19)

Models were trained on Xu with one chromosome held out at a time. The tables give AUPRC on the
9,686 pairs, ungated, with the paired Δ and its 95 % interval. Outputs are in
`OUT/accuracy/{v3_multiome+v3_o4g+v3_o4g_tested, abc_kendall+abc_o4g, ctcf_cbp_max+ctcf_cbp_o4g}.tsv`
and `OUT/accuracy/validation/`.

| Set | Xu | Wang | IGVF |
|---|---|---|---|
| `v3_multiome` | 0.630 | 0.608 | 0.587 |
| `v3_o4g` (primary) | 0.630, Δ -0.001 [-0.003, 0.002] | 0.608, Δ +0.001 [-0.002, 0.003] | 0.585, Δ -0.001 [-0.004, 0.002] |
| `v3_o4g_tested` (control) | 0.628, Δ -0.002 [-0.003, -0.001] | 0.608, Δ 0.000 | 0.585, Δ -0.002 [-0.005, 0.001] |
| `abc_kendall` | 0.627 | 0.604 | 0.574 |
| `abc_o4g` | 0.603, Δ -0.023 [-0.038, -0.009] | 0.601, Δ -0.004 [-0.017, 0.011] | 0.583, Δ +0.009 [-0.004, 0.022] |
| `ctcf_cbp_max` | 0.662 | 0.636 | 0.618 |
| `ctcf_cbp_o4g` | 0.661, Δ -0.001 [-0.002, 0.001] | 0.635, Δ -0.000 [-0.002, 0.002] | 0.617, Δ -0.002 [-0.004, 0.001] |

Gated, the Δ values are within 0.002 of the ungated ones, except `abc_o4g` on IGVF (+0.004 gated,
+0.009 ungated); no interval changes side of 0.

**Coefficients** (on log(|x| + 0.01)):
- In v3: `o4g_zero_z` +0.025, `o4g_count_z` +0.022, `arc_e2g_score` +1.724 → +1.672.
- In place of Kendall: zero z +0.125, count z +0.088 (`kendall` had +1.368), `abc_score` +1.581 →
  +1.716.
- On `ctcf_cbp_max`: +0.013 and +0.026.

**Distance bands** (`v3_o4g`): no band gains. The largest Δ is +0.004 under 10 kb on IGVF, and all
intervals include 0. The 10-100 kb band has Δ between -0.007 and +0.001.

**Validation screens** (2,648 pairs, 85 positives; all screens, ungated):

| Comparison | Xu | Wang | IGVF |
|---|---|---|---|
| v3 0.471 / 0.528 / 0.497 → `v3_o4g` | -0.001 | +0.001 | +0.001 (all n.s.) |
| `abc_kendall` 0.500 / 0.518 / 0.472 → `abc_o4g` | -0.050* | +0.018 | +0.025 (n.s.) |
| `ctcf_cbp_max` 0.531 / 0.590 / 0.541 → `ctcf_cbp_o4g` | +0.003 | +0.000 | -0.002 (all n.s.) |

**Verdict: fail.**
- The primary Δ is within ±0.0015 on all three datasets, with every interval across 0, so the cell
  lines are not run.
- Expectations:
  - Gain under +0.01: held (the gain is about 0).
  - Zero z vs Kendall at 0.7-0.9: lower, 0.62-0.77.
  - A gain at 10-100 kb from the depth adjustment: not seen.
- Once ARC-E2G is in the model, the association adds nothing. ARC already carries the Kendall
  signal, and Open4Gene's extra pieces (depth and MT covariates, separate detection and level, ATAC
  counts) add no ranking information on these pairs.
- In place of Kendall it is worse on Xu: -0.023 on the benchmark and -0.050 on the validation
  screens, both with intervals excluding 0. On Wang and IGVF it is level or slightly better, within
  noise. The loss on Xu is at 50 kb and beyond (-0.067 and -0.068). Its cause is not tested: the 442
  Xu tests without a zero cell (fill 0) are one candidate, but they are under 4 % of the tests.
- No library predictor follows.
