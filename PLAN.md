# Plan

1. Reproduce the scE2G paper's K562 Xu CRISPR benchmark with sce2g: AUPRC 0.6255 (multiome) and
   0.5870 (ATAC) on 9,686 pairs. Data: `validation/paper/README.md`.
2. Fix what blocks a 0.2.0 release (review of 2026-10-28).

`$DATA`, `$SHETH` and `$RUN` are defined in `validation/paper/README.md`. Heavy steps run as Slurm
jobs with an explicit time limit; use `seff` on the first run to size the next.

## 1. Reproduce the paper (K562 Xu)

Each step isolates one source of difference; do them in order.

1. **Metric.** Score the paper's own predictions with sce2g's code.
   - Predictions: `$RUN/K562_Xu_pl/{multiome,scATAC}_powerlaw_v3/encode_e2g_predictions.tsv.gz`
     (11.4 million pairs, legacy names: `sce2g.legacy.rename`).
   - CRISPR pairs: the paper's `EPCrisprBenchmark_ensemble_data_GRCh38.intGENCODEv43.1Mb.tsv.gz`
     is not on Sherlock. Take its pairs from `sc.250425_2.K562.Xu.cv/expt_pred_merged_annot.txt.gz`,
     or filter the training file (`intGENCODEv43.tsv.gz`) to pairs within 1 Mb and check that 9,781
     rows remain.
   - `train.crispr_overlap` (aggregate `max`, fill 0), then `train.auprc` and
     `train.precision_at_recall` on `e2g_score_cv_qnorm`.
   - Expected: 0.6255 / 0.5870, precision 0.550 / 0.518. Otherwise compare pair by pair with
     `expt_pred_merged_annot.txt.gz`: the difference is in the overlap or the metric.
2. **Models.** Convert the v3 models (`$SHETH/sc-E2G/models`, `sce2g.legacy.convert_model`; needs
   scikit-learn) and score the feature columns of the paper predictions with them. `e2g_score`,
   `e2g_score_cv` and their quantile-normalized values should equal the paper's `E2G.Score*` to
   about 1e-6.
3. **Stages.** Run sce2g on `$DATA/K562_260122/K562_Xu` with the paper's peaks
   (`$RUN/K562_Xu_pl/Peaks`) and compare with the paper tables: candidate elements, Kendall pairs
   and correlations (`Kendall/Pairs.Kendall.tsv.gz`), then each feature and score column of
   `encode_e2g_predictions.tsv.gz` (ABC and ARC-E2G only there: their intermediates were not
   kept). Explain each difference by a documented sce2g fix (`docs/legacy-differences.md`,
   `docs/abc/legacy-differences.md`) or by the code the paper ran (scE2G `fix_gene_mapping`,
   ENCODE_rE2G `64dcb0c`; sce2g reproduces `b76d206` with ENCODE_rE2G `5930e74`).
   Prerequisites:
   - sce2g cannot read the RNA matrices: they are plain text named `.csv.gz`, and
     `rna.read_counts` (`src/sce2g/rna.py:56`) lets pandas decompress them as gzip. Detect gzip by
     content and accept `.csv`.
   - `validation/training/k562_scatac.py` uses `Result.features`, removed in `c24f346`.
4. **End to end.** `sce2g run` on K562 Xu with its own MACS3 peaks, benchmarked with step 1's
   code: the number sce2g users get. Retrain on it (`sce2g train`) and compare coefficients with
   the v3 models.
5. **Other K562 data.** Wang (input matches the paper); Xu megamap (compare with
   `2025_0411_K562_megamap`, threshold 0.173); IGVF needs `K562_IGVF_filter` (8,882 cells) from
   the IGVF portal.

Then the other paper analyses (`$SHETH/scE2G_analysis`), starting with the downsampling and the
validation cell lines.

## 2. Before releasing 0.2.0

- **Tests.** Test `predict.cluster`, `pipeline.write`, `evaluate.from_stores` and the `run`,
  `train` and `evaluate` commands. About 15 unit tests error without `$SCE2G_DATA` (e.g.
  `tests/test_pipeline.py:200`); skip them like the others. Golden suites pass when their data
  is missing; report it instead.
- **Paths.** The default reference and golden paths use `/scratch/$USER`, which does not exist on
  Sherlock (`$SCRATCH` is `/scratch/users/$USER`): `src/sce2g/reference.py`,
  `tests/golden/legacy.py`, `tests/abc/golden/legacy.py`, `validation/`.
- **Reference data.** A way to get the reference directory and the converted v3 models
  (`docs/install.md:34` promises a set-up script).
- **CI.** Remove the abc-model deploy key; the docs job and `.readthedocs.yaml` need the imports
  and data of the documented modules.
- **Bugs.**
  - `sce2g.abc.__all__` lists the deleted `reference` submodule (`src/sce2g/abc/__init__.py:18`).
  - `legacy.FEATURES` maps `ABC.Denominator` to `abc_denominator`, its inverse
    (`src/sce2g/legacy.py:86`).
  - `gene_is_ubiquitous_uniform` is joined by gene name (`src/sce2g/features.py:88`).
  - Results folders written between 2026-10-25 and 2026-10-27 record `n_tss_between` with
    `anchor="midpoint"`; `evaluate` and `export` reuse it. Recompute them.
- **Docs.** Changelog (says `pooch` and `Reference.models` were removed and abc-model 0.2 is
  required; no 0.1.1 entry or migration notes), README (legacy configs for `run`), docs/abc
  development and legacy-differences pages, `performance.md` (0.1.0 numbers), `api.md` (abc
  submodules, `legacy`, `export`, `outputs`).
- **Validation scripts.** `validation/training/k562_scatac.py`, `validation/abc/bench_genome.sh`,
  `validation/abc/conventions.py`.
