# Plan

1. Reproduce the scE2G paper with sce2g, starting with its K562 Xu CRISPR benchmark: AUPRC 0.6255
   (multiome) and 0.5870 (ATAC) on 9,686 pairs. Data: `validation/paper/README.md`.
2. Fix what blocks a 0.2.0 release (review of 2026-10-28).

`$DATA`, `$SHETH` and `$RUN` are defined in `validation/paper/README.md`. Heavy steps run as Slurm
jobs with an explicit time limit; record the time and peak memory of the first run to size the
next (`seff`, or the job cgroup's `memory.peak` where accounting is off).

## 1. Reproduce the paper

### K562 Xu (done, 2026-10-29)

Scripts in `validation/paper/k562_xu/`; each takes the root of a copy of the paper data.

1. **Metric** (`benchmark.py`). `sce2g.evaluate.crispr_scores` and `benchmark` reproduce the
   paper's CRISPR_comparison benchmark to 1e-15: the 9,686 pairs (the training file without pairs
   lacking a TSS, at 1 Mb or more, or with genes outside the TSS universe), each pair's score
   (`max` of the overlapping predictions, 0 without one; sce2g overlaps half-open intervals and
   CRISPR_comparison closed ones, which changes no pair here), AUPRC and precision at 70 % recall (0.6255 /
   0.5870, 0.550 / 0.518). `train.auprc` and `train.precision_at_recall` follow ENCODE_rE2G's
   training code and give slightly different values (`docs/training.md`).
2. **Models** (`models.py`). The paper's two power-law v3 models are sce2g's reference models;
   their scores of the paper's features equal `E2G.Score*` to 5e-16 on all 11.4 million pairs.
3. **Stages** (`stages.py`, `compare.py`, `legacy_mode.py`, `locale_ties.py`). On the paper's
   inputs and peaks sce2g gives AUPRC 0.6254 / 0.5870. With the legacy behaviours switched back
   on (`tests/golden/legacy.py`) and legacy `sort -nr` ties broken as in en_US.UTF-8, it
   reproduces the run exactly: 155,174 elements, 11.7 million Kendall pairs and every
   column of the 11.4 million pairs. So every difference in default mode is a documented fix.
4. **End to end** (`end_to_end.py`). `sce2g run` with its own MACS3 peaks: AUPRC 0.6275 / 0.5938,
   paired differences from the paper +0.002 [-0.003, +0.009] / +0.007 [-0.003, +0.022].
   `sce2g train` on it gives coefficients within 0.04 of the v3 models.

Kendall (`kendall.py`, on the paper's predictions): ARC-E2G instead of ABC adds +0.043 AUPRC on
Xu (the training data), +0.015 on Wang and +0.002 on IGVF; its weight b (the cluster's slope of
log ABC on Kendall, not fitted to CRISPR) is 21.5, 11.4 and 9.4. The multiome models' TPM >= 1
gate never helps: -0.004, -0.006 and -0.064 on the ATAC model. On IGVF it removes 46 of the 461
positives (IFITM1, HBE1, PRDX2, HBG1/2, HNRNPA1, ...; the hemoglobin genes and HNRNPA1 have TPM
about 0 in that RNA matrix).

### Next

5. **Other K562 data.**
   - Wang and IGVF (run 2026-10-29 with scratch copies of `stages.py` and the `end_to_end.py`
     config; add them here, by cluster). Both inputs are the paper run's (README). With its own
     peaks sce2g is within noise of the paper on both (paired AUPRC differences -0.003 to +0.001,
     intervals covering 0); with the paper's peaks within 0.0001, except IGVF multiome (-0.002):
     sce2g finds 18,591 of the 20,531 genes in the IGVF RNA matrix.
   - Xu megamap: compare with `2025_0411_K562_megamap` (threshold 0.173).
6. **Expression gate.** Test the multiome models without the TPM gate, and with expression as a
   feature, on the three K562 datasets.

Then the other paper analyses (`$SHETH/scE2G_analysis`), starting with the downsampling and the
validation cell lines.

The October IGVF runs, about 0.01 AUPRC below the paper, called peaks on fragments rebuilt from
the IGVF portal files. On the paper's own fragments the model scores lose nothing (also with
those runs' scoring), so the loss is traced to the rebuilt input, not to sce2g; why those
fragments gave worse elements is not known.

## 2. Before releasing 0.2.0

The four bugs of the review are fixed (`b8bc3ea`, `12afe6b`, `75798a8`, `c70c7ea`); no results
folder with the midpoint `n_tss_between` was left.

- **Tests.** Test `predict.cluster` end to end (its one test, `tests/test_predict.py`, stops at the
  gene-class check), `pipeline.write` (stubbed in `tests/test_pipeline.py`), the CRISPR path of
  `evaluate.from_stores` (stubbed in `tests/test_evaluate.py`) and the `run`, `predict`, `train`
  and `evaluate` commands (only `sce2g --help` runs). Without a reference directory, as in CI, 17
  unit tests fail (e.g. `tests/test_pipeline.py:200`); skip them like the others. Golden suites
  skip when their data is missing; make `test-golden` report it.
- **Paths.** The default reference and golden paths use `/scratch/$USER`, which does not exist on
  Sherlock (`$SCRATCH` is `/scratch/users/$USER`): `src/sce2g/reference.py`,
  `tests/golden/legacy.py`, `tests/abc/golden/legacy.py`, `validation/` (also the `#SBATCH -o`
  lines).
- **Reference data.** A script that builds the reference directory of `docs/install.md` and the
  converted v3 models (`legacy.convert_model` reads the pickles); `docs/install.md` promises it.
  Then drop `validation/export_models.py`, whose output lacks the models' `params`.
- **CI.** Remove the abc-model deploy key (`.github/workflows/ci.yml`; nothing depends on abc-model).
  The test job fails the 17 tests above; the docs job executes `docs/abc/tutorials/bulk.md`, which
  needs the reference files; Read the Docs installs `--no-deps` without numba and pyarrow.
- **Docs.** Migration notes from 0.1 (reference directory `sce2g-0.1` to `sce2g` with new file
  names, `predict.Result` and `reference.Reference` changes), `docs/abc/development.md` (still
  abc-model's), `docs/install.md` (which files can be given: only `sce2g abc run` takes them all),
  `performance.md` and `docs/abc/performance.md` (old numbers), `api.md` (abc submodules,
  `legacy`, `export`, `outputs`; references to them render without links).
- **Validation scripts.** `validation/abc/bench_genome.sh` writes a legacy config that
  `sce2g abc run` rejects (convert it); `validation/abc/conventions.py` reads a candidate-region
  BED that `sce2g abc run` no longer writes, scores inactive self-promoters 1 and matches genes by
  name.
- **Test data.** `tests/abc/data/mini/` (32 files, 2.4 MB) keeps data in git; generate or fetch
  it instead.
