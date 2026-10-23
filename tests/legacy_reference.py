"""Legacy scE2G and ENCODE_rE2G functions, verbatim (scE2G b76d206, ENCODE_rE2G 5930e746)."""

import numpy as np
import pandas as pd
from scipy import interpolate

SCORE_COL_BASE = "E2G.Score"


def calculate_quantiles(score_column):
    score_column_zero_replaced = score_column.replace(0, np.nan)
    ranks = score_column_zero_replaced.rank(
        method="average", na_option="top"
    )  # Calculate the rank, treating NaNs as the lowest possible ranks
    quantiles = (ranks - 1) / (len(score_column) - 1)  # Calculate the quantiles
    quantiles[score_column == 0] = 0  # Replace NaN ranks (original 0 values) with 0th quantile
    return quantiles


def qnorm_scores(df_enhancers, qnorm_ref, crispr_benchmarking):
    # generate reference
    # ref_quantiles = np.linspace(0.01, 0.99, 99, endpoint=True) # [0.01, 0.02, ... , 0.99]
    # n_unique_scores = len(np.unique(qnorm_ref))
    ref_quantiles = qnorm_ref["quantile"].to_numpy()
    ref_scores = qnorm_ref["reference_score"].to_numpy()
    interpfunc = interpolate.interp1d(
        ref_quantiles, ref_scores, kind="linear", fill_value="extrapolate"
    )

    # qnorm regular score
    # score_quantile = df_enhancers[SCORE_COL_BASE + '.Score'].rank() / float(len(df_enhancers))
    score_quantile = calculate_quantiles(df_enhancers[SCORE_COL_BASE])
    df_enhancers[SCORE_COL_BASE + ".qnorm"] = interpfunc(score_quantile).clip(0)
    print(df_enhancers[SCORE_COL_BASE].describe())
    print(df_enhancers[SCORE_COL_BASE + ".qnorm"].describe())

    # qnorm cv score
    if str(crispr_benchmarking) == "True":
        cv_score_quantile = calculate_quantiles(df_enhancers[SCORE_COL_BASE + ".cv"])
        df_enhancers[SCORE_COL_BASE + ".cv.qnorm"] = interpfunc(cv_score_quantile).clip(0)

    return df_enhancers


def filter_by_tpm(df_enhancers, tpm_threshold, crispr_benchmarking):
    if ("RNA_pseudobulkTPM" not in df_enhancers.columns) or (tpm_threshold == 0):
        return df_enhancers  # don't filter

    df_enhancers[SCORE_COL_BASE + ".qnorm.ignoreTPM"] = df_enhancers[SCORE_COL_BASE + ".qnorm"]
    df_enhancers[SCORE_COL_BASE + ".qnorm"] = [
        score if tpm >= tpm_threshold else 0
        for (score, tpm) in zip(
            df_enhancers[SCORE_COL_BASE + ".qnorm.ignoreTPM"],
            df_enhancers["RNA_pseudobulkTPM"],
        )
    ]

    if str(crispr_benchmarking) == "True":
        df_enhancers[SCORE_COL_BASE + ".cv.qnorm.ignoreTPM"] = df_enhancers[
            SCORE_COL_BASE + ".cv.qnorm"
        ]
        df_enhancers[SCORE_COL_BASE + ".cv.qnorm"] = [
            score if tpm >= tpm_threshold else 0
            for (score, tpm) in zip(
                df_enhancers[SCORE_COL_BASE + ".cv.qnorm.ignoreTPM"],
                df_enhancers["RNA_pseudobulkTPM"],
            )
        ]

    return df_enhancers


def threshold_predictions(all_putative, threshold, score_column, include_self_promoter):
    # filter by threshold and promoter category
    filtered_predictions = all_putative[all_putative[score_column] >= threshold]

    # process promoters & self-promoters
    if include_self_promoter:
        return filtered_predictions[
            (filtered_predictions["class"] != "promoter") | filtered_predictions["isSelfPromoter"]
        ]
    else:
        return filtered_predictions[filtered_predictions["class"] != "promoter"]


def write_connections_bedpe_format(pred, outfile, score_column):
    # Output a 2d annotation file with EP connections in bedpe format for loading into IGV
    pred = pred.drop_duplicates()

    towrite = pd.DataFrame()

    towrite["chr1"] = pred["chr"]
    towrite["x1"] = pred["start"]
    towrite["x2"] = pred["end"]
    towrite["chr2"] = pred["chr"]
    towrite["y1"] = pred["TargetGeneTSS"]
    towrite["y2"] = pred["TargetGeneTSS"]
    towrite["name"] = pred["TargetGene"] + "_" + pred["name"]
    towrite["score"] = pred[score_column]
    towrite["strand1"] = "."
    towrite["strand2"] = "."

    towrite.to_csv(outfile, header=False, index=False, sep="\t")
