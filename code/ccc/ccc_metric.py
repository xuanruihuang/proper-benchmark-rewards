"""Exact port of OP v1 (commit 65efdc87 == tag v1.0.0) ligand-target metric code.

Source: openproblems/tasks/_cell_cell_communication/_common/{utils.py,metrics/auprc.py,metrics/odds_ratio.py}
Only the decorators were dropped. merge_keys = ["ligand", "target"].
"""
import numpy as np
import pandas as pd

MERGE_KEYS = ["ligand", "target"]


def join_truth_and_pred(ccc_target, ccc_pred, merge_keys=MERGE_KEYS):
    gt = ccc_target.merge(ccc_pred, on=merge_keys, how="left")
    gt.loc[gt["response"].isna(), "response"] = 0
    gt.loc[gt["score"].isna(), "score"] = np.nanmin(gt["score"]) - np.finfo(float).eps
    return gt


def auprc_gt(gt):
    from sklearn.metrics import auc, precision_recall_curve
    precision, recall, _ = precision_recall_curve(gt["response"], gt["score"], pos_label=1)
    return auc(recall, precision)


def _sigmoid_transform(x):
    return 1 - 1 / (1 + x / 2)


def odds_ratio_gt(gt, n_target, top_prop=0.05, return_hits=False):
    gt = gt.sort_values("score", ascending=False)
    top_n = int(n_target * top_prop)
    a = np.zeros(len(gt["score"]))
    a[0:top_n] = 1
    gt.loc[:, ["top_n"]] = a
    top = gt[gt["top_n"] == 1]
    tp = np.sum(top.response == 1)
    fp = np.sum(top.response == 0)
    bot = gt[gt["top_n"] == 0]
    fn = np.sum(bot.response == 1)
    tn = np.sum(bot.response == 0)
    numerator = tp * tn
    denominator = fp * fn
    if denominator == 0:
        oddsratio = np.nan if numerator == 0 else np.inf
    else:
        oddsratio = numerator / denominator
    out = _sigmoid_transform(oddsratio)
    return (out, int(tp)) if return_hits else out


def score_all(ccc_target, ccc_pred):
    gt = join_truth_and_pred(ccc_target, ccc_pred)
    a = auprc_gt(gt)
    o, hits = odds_ratio_gt(gt, ccc_target.shape[0], return_hits=True)
    return a, o, hits


def aggregate_method_scores(ccc_pred, how, merge_keys=MERGE_KEYS):
    return ccc_pred.groupby(merge_keys).agg(score=("score", how)).reset_index()
