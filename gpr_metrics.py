"""
Metrics for GPR-based active learning evaluation.

Includes regression metrics (NRMSE, log-likelihood) and
classification metrics (Precision, Recall, F1, MCC) for
feasibility prediction.
"""

import numpy as np
from scipy.stats import norm


def nrmse(y_pred, y_true):
    """
    Normalized Root Mean Squared Error.

    Normalizes by the total variance of the true values.

    Args:
        y_pred: (N,) predicted values
        y_true: (N,) true values

    Returns:
        NRMSE value (0 = perfect, 1 = mean predictor)
    """
    y_pred = y_pred.flatten()
    y_true = y_true.flatten()
    y_mean = np.mean(y_true)
    ss_res = np.sum((y_pred - y_true)**2)
    ss_tot = np.sum((y_mean - y_true)**2)
    return np.sqrt(ss_res / ss_tot) if ss_tot > 0 else 0.0


def sum_log_likelihood_norm(y_true, y_pred, scale):
    """
    Sum of log likelihoods for normal distribution.

    An error metric that accounts for model uncertainty.

    Args:
        y_true: (N,) true values
        y_pred: (N,) predicted means
        scale: (N,) predicted standard deviations

    Returns:
        Sum of log-likelihood values (higher = better fit)
    """
    return np.sum(norm.logpdf(y_true, loc=y_pred, scale=scale))


def classification_metrics(y_true_feasible, y_pred_feasible):
    """
    Compute classification metrics for feasibility prediction.

    Args:
        y_true_feasible: (N,) boolean array, True if truly feasible
        y_pred_feasible: (N,) boolean array, True if predicted feasible

    Returns:
        dict with keys: TP, FP, TN, FN, Precision, Recall, F1, MCC
    """
    TP = np.sum(y_true_feasible & y_pred_feasible)
    FP = np.sum(~y_true_feasible & y_pred_feasible)
    FN = np.sum(y_true_feasible & ~y_pred_feasible)
    TN = np.sum(~y_true_feasible & ~y_pred_feasible)

    # Precision: TP / (TP + FP)
    if TP + FP > 0:
        Precision = TP / (TP + FP)
    else:
        Precision = 0.0

    # Recall: TP / (TP + FN)
    if TP + FN > 0:
        Recall = TP / (TP + FN)
    else:
        Recall = 0.0

    # F1 score: harmonic mean of Precision and Recall
    if Precision + Recall > 0:
        F1 = 2 * Precision * Recall / (Precision + Recall)
    else:
        F1 = 0.0

    # Matthews Correlation Coefficient
    denom = (TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)
    if denom > 0:
        MCC = (TP * TN - FP * FN) / np.sqrt(denom)
    else:
        MCC = 0.0

    return {
        "TP": int(TP),
        "FP": int(FP),
        "TN": int(TN),
        "FN": int(FN),
        "Precision": Precision,
        "Recall": Recall,
        "F1": F1,
        "MCC": MCC,
    }


def compute_feasibility(Y_constraints):
    """
    Determine feasibility from constraint values.

    Args:
        Y_constraints: list of (N,) arrays, one per constraint
                       Feasible when all constraints <= 0

    Returns:
        (N,) boolean array, True if feasible
    """
    Y_stacked = np.vstack(Y_constraints)
    return np.all(Y_stacked <= 0, axis=0)
