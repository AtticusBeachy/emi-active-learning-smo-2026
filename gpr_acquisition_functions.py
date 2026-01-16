"""
Acquisition functions for GPR-based active learning.

This module provides acquisition functions for constraint boundary identification.
All core functions operate on (mu, sig) arrays and return acquisition values.
The factory function creates closures with precomputed parameters.
"""

import numpy as np
from scipy.stats import norm


# =============================================================================
# Core Acquisition Functions
# =============================================================================

def egra_core(mu, sig, alpha=2):
    """
    Bichon's Expected Feasibility Function (EGRA).

    Reference: Bichon et al., "Efficient Global Reliability Analysis for
    Nonlinear Implicit Performance Functions" (2008)

    Args:
        mu: (N,) mean predictions
        sig: (N,) standard deviation predictions
        alpha: width parameter (default 2)

    Returns:
        (N,) acquisition values (higher = more informative)
    """
    eps = np.finfo("float64").eps
    zp = alpha * sig
    zm = -alpha * sig

    u1 = -mu / (sig + eps)
    u2 = (zp - mu) / (sig + eps)
    u3 = (zm - mu) / (sig + eps)

    cls = (mu * (2*norm.cdf(u1) - norm.cdf(u2) - norm.cdf(u3))
           - sig * (2*norm.pdf(u1) - norm.pdf(u2) - norm.pdf(u3))
           + alpha*sig * (norm.cdf(u2) - norm.cdf(u3)))
    return cls


def emi_core(mu, sig):
    """
    Expected Magnitude of Incorrectness (EMI).

    Measures expected magnitude of misclassification error.

    Args:
        mu: (N,) mean predictions
        sig: (N,) standard deviation predictions

    Returns:
        (N,) acquisition values (higher = more informative)
    """
    eps = np.finfo("float64").eps
    sig = sig + eps
    emi = -np.abs(mu)*norm.cdf(-np.abs(mu/sig)) + sig*norm.pdf(mu/sig)
    return emi


def negative_u_squared_core(mu, sig):
    """
    Negative U-function squared.

    Simple uncertainty-based acquisition: targets points where |mu|/sig is small.

    Args:
        mu: (N,) mean predictions
        sig: (N,) standard deviation predictions

    Returns:
        (N,) acquisition values (less negative = more informative)
    """
    eps = np.finfo("float64").eps
    U = np.abs(mu) / (sig + eps)
    return -U**2


def ranjan_ei_core(mu, sig, alpha=1.0):
    """
    Ranjan's contour-focused expected improvement.

    Reference: Ranjan et al., "Sequential Experiment Design for Contour
    Estimation from Complex Computer Codes" (2008)

    Args:
        mu: (N,) mean predictions
        sig: (N,) standard deviation predictions
        alpha: width parameter (default 1.0)

    Returns:
        (N,) acquisition values
    """
    u = -mu / sig
    u_plus, u_minus = u + alpha, u - alpha
    Phi_plus, Phi_minus = norm.cdf(u_plus), norm.cdf(u_minus)
    phi_plus, phi_minus = norm.pdf(u_plus), norm.pdf(u_minus)
    delta_Phi = Phi_plus - Phi_minus

    term1 = (alpha**2 * sig**2 - mu**2) * delta_Phi
    term2 = 2 * mu * sig**2 * (phi_plus - phi_minus)
    z2_integral = delta_Phi - u_plus * phi_plus + u_minus * phi_minus
    term3 = -sig**2 * z2_integral

    return term1 + term2 + term3


def picheny_core(mu, sig, y_range, alpha=0.05):
    """
    Picheny's weighted variance heuristic.

    Reference: Picheny et al., "Adaptive Designs of Experiments for
    Accurate Approximation of a Target Region" (2010)

    Args:
        mu: (N,) mean predictions
        sig: (N,) standard deviation predictions
        y_range: range of training Y values
        alpha: fraction parameter (default 0.05)

    Returns:
        (N,) acquisition values
    """
    sig_eps = alpha * y_range
    total_var = sig_eps**2 + sig**2
    weighted_var = sig**2 * np.exp(-0.5 * mu**2 / total_var) / np.sqrt(2 * np.pi * total_var)
    return weighted_var


def entropy_misclass_core(mu, sig):
    """
    Entropy of misclassification (ECL).

    Measures binary entropy of failure probability.

    Args:
        mu: (N,) mean predictions
        sig: (N,) standard deviation predictions

    Returns:
        (N,) acquisition values
    """
    p_fail = norm.cdf(-mu / sig)
    p_fail = np.clip(p_fail, 1e-15, 1 - 1e-15)
    return -p_fail * np.log(p_fail) - (1 - p_fail) * np.log(1 - p_fail)


def lv_h_core(mu, sig):
    """
    Entropy-based learning function from Lv et al.

    Reference: Lv et al. (2015)

    Args:
        mu: (N,) mean predictions
        sig: (N,) standard deviation predictions

    Returns:
        (N,) acquisition values
    """
    z_plus = 2 - mu/sig
    z_minus = -2 - mu/sig
    cdf_diff = norm.cdf(z_plus) - norm.cdf(z_minus)
    log_term = (np.log(np.sqrt(2*np.pi)*sig) + 0.5) * cdf_diff
    pdf_term = (sig - mu/2)*norm.pdf(z_plus) + (sig + mu/2)*norm.pdf(z_minus)
    return np.abs(log_term - pdf_term)


def straddle_core(mu, sig, z=1.96):
    """
    Straddle acquisition function.

    Measures the width of the confidence interval that straddles zero.
    Higher values indicate points likely near the constraint boundary.

    Args:
        mu: (N,) mean predictions
        sig: (N,) standard deviation predictions
        z: z-score for confidence interval (default 1.96 for 95%)

    Returns:
        (N,) acquisition values
    """
    return z * sig - np.abs(mu)


def entropy_times_variance_core(mu, sig):
    """
    Entropy of misclassification times variance.

    Combines classification uncertainty (entropy) with prediction
    uncertainty (variance) for balanced exploration.

    Args:
        mu: (N,) mean predictions
        sig: (N,) standard deviation predictions

    Returns:
        (N,) acquisition values
    """
    # Entropy of misclassification
    p_fail = norm.cdf(-mu / sig)
    p_fail = np.clip(p_fail, 1e-15, 1 - 1e-15)
    entropy = -p_fail * np.log(p_fail) - (1 - p_fail) * np.log(1 - p_fail)
    return entropy * sig**2


def prob_misclass_times_sig_core(mu, sig):
    """
    Probability of misclassification times standard deviation.

    Weights misclassification probability by uncertainty, encouraging
    sampling where both classification is uncertain and predictions vary.

    Args:
        mu: (N,) mean predictions
        sig: (N,) standard deviation predictions

    Returns:
        (N,) acquisition values
    """
    eps = np.finfo("float64").eps
    prob_misclass = norm.cdf(-np.abs(mu) / (sig + eps))
    return prob_misclass * sig


def entropy_bits(mu, sig, g=0):
    """Binary entropy in bits for threshold g."""
    z = (g - mu) / np.maximum(sig, 1e-10)
    p = np.clip(1 - norm.cdf(z), 1e-10, 1 - 1e-10)
    return (-p * np.log(p) - (1 - p) * np.log(1 - p)) / np.log(2)


def chebyshev_pareto_core(mu, sig, w, sig_log_min, sig_log_max, rho=0.02):
    """
    Chebyshev scalarization for Pareto front.

    Balances entropy-based exploration with uncertainty reduction.

    Args:
        mu: (N,) mean predictions
        sig: (N,) standard deviation predictions
        w: weight parameter in [0, 1]
        sig_log_min: minimum log-sigma for scaling
        sig_log_max: maximum log-sigma for scaling
        rho: augmentation parameter (default 0.02)

    Returns:
        (N,) acquisition values
    """
    H = entropy_bits(mu, sig)

    log_sig = np.log(sig + 1e-6)
    sig_scaled = (log_sig - sig_log_min) / (sig_log_max - sig_log_min + 1e-10)
    sig_scaled = np.clip(sig_scaled, 0, 1)

    chebyshev = np.minimum(w * H, (1 - w) * sig_scaled)
    augmentation = rho * (w * H + (1 - w) * sig_scaled)

    return chebyshev + augmentation


def compute_sig_scale(sig_candidates):
    """Compute sigma bounds for Chebyshev Pareto scalarization."""
    log_sig = np.log(sig_candidates + 1e-6)
    return log_sig.min(), log_sig.max()


# =============================================================================
# Constraint Selection Functions
# =============================================================================

def select_constraint_argmax_mean(ys, sigs):
    """
    Select constraint with highest mean (closest to feasible boundary).

    Args:
        ys: (N, C) mean predictions for each constraint
        sigs: (N, C) standard deviations (unused)

    Returns:
        (N,) constraint indices
    """
    return np.argmax(ys, axis=1)


def select_constraint_argmax_prob(ys, sigs):
    """
    Select constraint with highest probability of failure.

    Args:
        ys: (N, C) mean predictions for each constraint
        sigs: (N, C) standard deviations

    Returns:
        (N,) constraint indices
    """
    eps = np.finfo("float64").eps
    return np.argmax(ys / (sigs + eps), axis=1)


# =============================================================================
# Factory Function
# =============================================================================

def create_acquisition_fn(name, y_train=None, sig_candidates=None):
    """
    Create acquisition function with precomputed parameters.

    This factory returns a closure that captures any required precomputed
    parameters (y_range, w, sig bounds), so the returned function has a
    uniform (mu, sig) -> value signature.

    Args:
        name: acquisition function identifier
            - "EGRA" / "GPR-EGRA": Bichon's Expected Feasibility Function
            - "EMI" / "GPR-EMI": Expected Magnitude of Incorrectness
            - "U": Negative U-function squared
            - "ranjan": Ranjan's expected improvement
            - "picheny": Picheny's weighted variance (requires y_train)
            - "entropy": Entropy of misclassification
            - "lv_h": Lv entropy-based function
            - "straddle": 1.96*sig - |mu|
            - "entropy_times_variance": entropy * sig^2
            - "prob_misclass_times_sig": P(misclass) * sig
            - "chebyshev_pareto": Chebyshev Pareto scalarization
        y_train: training Y values (for computing y_range, needed for picheny)
        sig_candidates: candidate sigma values (for chebyshev sig bounds)

    Returns:
        fn: callable (mu, sig) -> acquisition_value
    """
    y_range = 1.0
    if y_train is not None and len(y_train) > 0:
        y_range = np.max(y_train) - np.min(y_train)

    if name in ("EGRA", "GPR-EGRA"):
        fn = lambda mu, sig: egra_core(mu, sig)

    elif name in ("EMI", "GPR-EMI"):
        fn = lambda mu, sig: emi_core(mu, sig)

    elif name == "U":
        fn = lambda mu, sig: negative_u_squared_core(mu, sig)

    elif name == "ranjan":
        fn = lambda mu, sig: ranjan_ei_core(mu, sig)

    elif name == "picheny":
        fn = lambda mu, sig: picheny_core(mu, sig, y_range)

    elif name == "entropy":
        fn = lambda mu, sig: entropy_misclass_core(mu, sig)

    elif name == "lv_h":
        fn = lambda mu, sig: lv_h_core(mu, sig)

    elif name == "straddle":
        fn = lambda mu, sig: straddle_core(mu, sig)

    elif name == "entropy_times_variance":
        fn = lambda mu, sig: entropy_times_variance_core(mu, sig)

    elif name == "prob_misclass_times_sig":
        fn = lambda mu, sig: prob_misclass_times_sig_core(mu, sig)

    elif name == "chebyshev_pareto":
        w = np.random.uniform(0.001, 0.999)
        if sig_candidates is None:
            sig_log_min, sig_log_max = -10, 10  # fallback bounds
        else:
            sig_log_min, sig_log_max = compute_sig_scale(sig_candidates)
        fn = lambda mu, sig: chebyshev_pareto_core(mu, sig, w, sig_log_min, sig_log_max)

    else:
        raise ValueError(f"Unknown acquisition function: {name}")

    return fn


# =============================================================================
# Full Acquisition Wrappers (for backward compatibility)
# =============================================================================

def EGRA(x, GPR_models, x_stand_objs, transform_fns):
    """
    EGRA acquisition with constraint selection.

    This is a backward-compatible wrapper that matches the original interface.
    For new code, prefer using create_acquisition_fn() with separate constraint selection.
    """
    from predict_gpr_transform import predict_gpr_transform

    ys, sigs = [], []
    for GPR_model, x_stand_obj, transform_fn in zip(GPR_models, x_stand_objs, transform_fns):
        y_c, sig_c = predict_gpr_transform(GPR_model, x, x_stand_obj, transform_fn)
        ys.append(y_c.reshape(-1, 1))
        sigs.append(sig_c.reshape(-1, 1))

    ys = np.hstack(ys)
    sigs = np.hstack(sigs)

    c_idx = np.argmax(ys, axis=1)
    pt_idx = np.arange(ys.shape[0])
    mu = ys[pt_idx, c_idx]
    sig = sigs[pt_idx, c_idx]

    return egra_core(mu, sig), c_idx


def EMI(x, GPR_models, x_stand_objs, transform_fns):
    """
    EMI acquisition with constraint selection.

    This is a backward-compatible wrapper that matches the original interface.
    For new code, prefer using create_acquisition_fn() with separate constraint selection.
    """
    from predict_gpr_transform import predict_gpr_transform

    eps = np.finfo("float64").eps
    ys, sigs = [], []
    for GPR_model, x_stand_obj, transform_fn in zip(GPR_models, x_stand_objs, transform_fns):
        y_c, sig_c = predict_gpr_transform(GPR_model, x, x_stand_obj, transform_fn)
        ys.append(y_c.reshape(-1, 1))
        sigs.append((sig_c + eps).reshape(-1, 1))

    ys = np.hstack(ys)
    sigs = np.hstack(sigs)

    # Select constraint with highest probability of failure
    c_idx = np.argmax(ys / sigs, axis=1)
    pt_idx = np.arange(ys.shape[0])
    mu = ys[pt_idx, c_idx]
    sig = sigs[pt_idx, c_idx]

    return emi_core(mu, sig), c_idx


def NU2(x, GPR_models, x_stand_objs, transform_fns):
    """
    Negative U-function squared with constraint selection.

    Backward-compatible wrapper.
    """
    from predict_gpr_transform import predict_gpr_transform

    ys, sigs = [], []
    for GPR_model, x_stand_obj, transform_fn in zip(GPR_models, x_stand_objs, transform_fns):
        y_c, sig_c = predict_gpr_transform(GPR_model, x, x_stand_obj, transform_fn)
        ys.append(y_c.reshape(-1, 1))
        sigs.append(sig_c.reshape(-1, 1))

    ys = np.hstack(ys)
    sigs = np.hstack(sigs)

    c_idx = np.argmax(ys, axis=1)
    pt_idx = np.arange(ys.shape[0])
    mu = ys[pt_idx, c_idx]
    sig = sigs[pt_idx, c_idx]

    return negative_u_squared_core(mu, sig), c_idx
