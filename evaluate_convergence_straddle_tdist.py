"""
Straddle-based convergence evaluation for t-distribution models (NN ensembles).

This is analogous to evaluate_convergence_straddle.py but uses t-distributions
instead of normal distributions, appropriate for neural network ensembles.
"""

from scipy.stats import t, beta
import numpy as np
from pyDOE3 import lhs

from predict_ensemble_transform import predict_ensemble_transform


def evaluate_convergence_straddle_tdist(e2nn_ensembles, emulator_function_lists,
                                        x_scale_objs, y_scale_objs, transform_fns,
                                        lb, ub, tolerance, alpha=0.05, tau=0.025,
                                        batch_size=10_000, max_samples=1_000_000):
    """
    Generate MCS samples until bounds resolve convergence status (t-distribution version).

    Samples the domain, predicts all constraints using NN ensembles, selects the worst
    (highest failure probability) per point, and checks if the straddle/rare ratio
    is confidently below tolerance.

    Args:
        e2nn_ensembles: list of NN ensemble models (one per constraint)
        emulator_function_lists: list of emulator function lists (one per constraint)
        x_scale_objs: list of input scalers
        y_scale_objs: list of output scalers
        transform_fns: list of output transform functions
        lb, ub: (D,) bounds for sampling
        tolerance: convergence threshold for straddle/rare ratio
        alpha: confidence level (default 0.05)
        tau: probability threshold for straddle region (default 0.025)
        batch_size: samples per iteration (default 10_000)
        max_samples: maximum total samples (default 1_000_000)

    Returns:
        converged: bool (True if confidently converged)
        n_samples: int (total samples used)
        bounds: tuple (lower, upper, point) of straddle/rare ratio
    """
    D = len(lb)

    # Cache mu/sig/df instead of x_raw to avoid re-predicting all samples
    mu_all = np.array([])
    sig_all = np.array([])
    df_all = np.array([])
    n_samples = 0

    while n_samples < max_samples:
        # Generate new samples in [0,1]^D, scale to [lb, ub]
        x_unit = lhs(D, samples=batch_size, iterations=0)
        x_new = lb + (ub - lb) * x_unit

        # Predict worst constraint only for new samples
        mu_new, sig_new, df_new = _predict_worst_constraint_tdist(
            x_new, e2nn_ensembles, emulator_function_lists,
            x_scale_objs, y_scale_objs, transform_fns)

        # Append to cached predictions
        mu_all = np.concatenate([mu_all, mu_new])
        sig_all = np.concatenate([sig_all, sig_new])
        df_all = np.concatenate([df_all, df_new])
        n_samples = len(mu_all)

        sufficient, converged, bounds = check_convergence_straddle_tdist(
            mu_all, sig_all, df_all, tolerance, alpha, tau)

        if sufficient:
            return converged, n_samples, bounds

    # Hit max samples without resolving
    _, converged, bounds = check_convergence_straddle_tdist(
        mu_all, sig_all, df_all, tolerance, alpha, tau)
    lower, upper, point = bounds
    print(f"Warning: reached max_samples ({max_samples}) without confident answer. "
          f"Bounds: [{lower:.4f}, {upper:.4f}], tolerance: {tolerance}")

    return converged, n_samples, bounds


def _predict_worst_constraint_tdist(x_raw, e2nn_ensembles, emulator_function_lists,
                                    x_scale_objs, y_scale_objs, transform_fns):
    """
    Predict all constraints and return (mu, sig, df) for worst constraint per point.

    Worst = highest probability of failure = highest t-distribution failure probability.
    """
    eps = np.finfo("float64").eps
    N_constr = len(e2nn_ensembles)
    N_pts = x_raw.shape[0]

    mus = np.zeros((N_pts, N_constr))
    sigs = np.zeros((N_pts, N_constr))
    dfs = np.zeros(N_constr)

    for c in range(N_constr):
        mu_c, sig_c, df_c = predict_ensemble_transform(
            x_raw, e2nn_ensembles[c], emulator_function_lists[c],
            x_scale_objs[c], y_scale_objs[c], transform_fns[c])
        mus[:, c] = mu_c.flatten()
        sigs[:, c] = sig_c.flatten() + eps
        dfs[c] = df_c

    # Select constraint with highest failure probability per point
    # For t-distribution: P(Y > 0) = 1 - t.cdf(0, df, loc=mu, scale=sig) = 1 - t.cdf(-mu/sig, df)
    # Higher mu/sig means higher failure probability (same as normal case for selection)
    p_fail = np.zeros((N_pts, N_constr))
    for c in range(N_constr):
        p_fail[:, c] = 1 - t.cdf(-mus[:, c] / sigs[:, c], dfs[c])

    c_idx = np.argmax(p_fail, axis=1)
    pt_idx = np.arange(N_pts)

    # Get df for each selected constraint
    df_selected = dfs[c_idx]

    return mus[pt_idx, c_idx], sigs[pt_idx, c_idx], df_selected


def check_convergence_straddle_tdist(mu, sig, df, tolerance, alpha=0.05, tau=0.025):
    """
    Check data sufficiency and convergence status (t-distribution version).

    Args:
        mu: (N,) mean predictions
        sig: (N,) std predictions
        df: (N,) degrees of freedom for each point
        tolerance: threshold for straddle/rare ratio
        alpha: confidence level for bounds
        tau: probability threshold for straddle region

    Returns:
        sufficient: bool (bounds are tight enough to determine convergence)
        converged: bool (conservative estimate; True only if confidently converged)
        bounds: tuple (lower, upper, point)
    """
    lower, upper, point = get_normalized_straddle_bounds_tdist(mu, sig, df, alpha, tau)

    # Sufficient if tolerance is outside the confidence interval
    sufficient = (upper < tolerance) or (lower > tolerance)

    # Conservative: only claim convergence if upper bound is below tolerance
    converged = upper < tolerance

    return sufficient, converged, (lower, upper, point)


def get_normalized_straddle_bounds_tdist(mu, sig, df, alpha=0.05, tau=0.025):
    """
    Compute confidence bounds on straddle volume / rare class volume (t-distribution).

    Args:
        mu: (N,) mean predictions
        sig: (N,) std predictions
        df: (N,) degrees of freedom for each point
        alpha: confidence level for bounds
        tau: probability threshold for straddle region

    Returns:
        lower: float (lower bound at 1-alpha confidence)
        upper: float (upper bound at 1-alpha confidence)
        point: float (point estimate)
    """
    # For t-distribution: P(|Y| < threshold) uses t.cdf
    # P_err = P(sign is wrong) = t.cdf(-|mu|/sig, df)
    P_err = t.cdf(-np.abs(mu) / sig, df)

    n = len(mu)
    n_neg = (mu < 0).sum()
    n_pos = n - n_neg
    rare_mask = (mu < 0) if n_neg < n_pos else (mu >= 0)
    n_R = rare_mask.sum()

    straddle = P_err > tau
    k = straddle.sum()

    # Handle edge case: no rare class points
    if n_R == 0:
        return 0.0, np.inf, np.inf

    # Straddle fraction bounds (Clopper-Pearson)
    L_straddle = beta.ppf(alpha/2, k, n - k + 1) if k > 0 else 0.0
    U_straddle = beta.ppf(1 - alpha/2, k + 1, n - k)

    # Rare class fraction bounds (Clopper-Pearson)
    L_rare = beta.ppf(alpha/2, n_R, n - n_R + 1) if n_R > 0 else 0.0
    U_rare = beta.ppf(1 - alpha/2, n_R + 1, n - n_R) if n_R < n else 1.0

    # Normalized bounds (conservative combination)
    lower = L_straddle / U_rare if U_rare > 0 else 0.0
    upper = U_straddle / L_rare if L_rare > 0 else np.inf
    point = (k / n) / (n_R / n) if n_R > 0 else np.inf

    return lower, upper, point
