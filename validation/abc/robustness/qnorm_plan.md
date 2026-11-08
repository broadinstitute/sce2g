# How much the quantile normalization of activity costs (plan, written 2026-11-08 before running)

ABC rank-maps each element's ATAC RPM onto a K562 DHS reference distribution (`qnorm_K562.tsv`)
before computing activity x contact. Within a sample the map keeps the order of the elements, and a
pure rescaling would cancel in ABC's per-gene sum, so it acts only through the shape of the
distribution. Round 1 measured it in K562 only (ABC alone +0.002 / +0.008* / +0.003 without it;
ARC in v3 -0.003 / +0.005 / -0.001; validation -0.012 to -0.019 for ABC alone). The question here
is the full models, and the other cell types, where a K562 shape is imposed on another sample.

Method (`noq_features.py`): from each store's `element_atac_rpm`, ABC and ARC-E2G recomputed without
the map (`abc_score_noq`, `arc_e2g_score_noq`, table `no_qnorm`); recomputed from the stored
activity they must equal the stored scores (checked: max |diff| 0 on K562 Xu). Stores: the phase 2
power-law stores of K562 Xu, Wang, IGVF and of the lines GM12878, HCT116, Jurkat, WTC11 c5 and d0.

Sets, models refitted on each (so no model is used on features it was not trained on):
`v3_multiome` against `v3_noq` (`arc_e2g_score_noq` in place of `arc_e2g_score`), and `v3_atac`
against `v3_atac_noq` (`abc_score_noq`). Scored held out on the K562 datasets (`accuracy.py`), on
the K562 validation screens (`validation.py`) and on the lines (`celltypes.py`, K562-trained).

Reading: a paired Δ below 0 for the `_noq` set means the map helps; above 0, that it costs. Within
K562 the map should matter little (K562 onto K562); a cost, if any, should show on the lines, most
on those least like K562 (WTC11, GM12878). The lines have 7-40 positives, so only large changes are
readable. The score map (`e2g_score_qnorm`) is monotone within a sample and cannot change AUPRC;
its effect is on which links a fixed threshold calls, measured separately if wanted.
