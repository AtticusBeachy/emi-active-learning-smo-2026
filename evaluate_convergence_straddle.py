from scipy.stats import norm, beta
import numpy as np
from pyDOE3 import lhs


def evaluate_convergence_straddle(predict_gpr, D, tolerance, alpha=0.05,
                                  batch_size=10_000, max_samples=10_000_000):
    """
    Generate MCS samples until bounds resolve convergence status.
    
    Returns:
        converged: bool (conservative estimate)
        n_samples: int (total samples used)
    """
    x = np.empty((0, D))
    
    while x.shape[0] < max_samples:
        x_new = lhs(D, samples=batch_size, criterion="maximin", iterations=5)
        x = np.vstack([x, x_new])
        
        mu, sig = predict_gpr(x)
        sufficient, converged, (lower, upper, point) = check_convergence_straddle(
            mu, sig, tolerance, alpha
        )
        
        if sufficient:
            return converged, x.shape[0]
    
    # Hit max samples without resolving
    _, converged, (lower, upper, point) = check_convergence_straddle(
        mu, sig, tolerance, alpha
    )
    print(f"Warning: reached max_samples ({max_samples}) without confident answer. "
          f"Bounds: [{lower:.4f}, {upper:.4f}], tolerance: {tolerance}")
    
    return converged, x.shape[0]


def check_convergence_straddle(mu, sig, tolerance, alpha=0.05):
    """
    Check data sufficiency and convergence status.
    
    Returns:
        sufficient: bool (bounds are tight enough to determine convergence)
        converged: bool (conservative estimate; True only if confidently converged)
        bounds: tuple (lower, upper, point)
    """
    lower, upper, point = get_normalized_straddle_bounds(mu, sig, alpha)
    
    # Sufficient if tolerance is outside the confidence interval
    sufficient = (upper < tolerance) or (lower > tolerance)
    
    # Conservative: only claim convergence if upper bound is below tolerance
    converged = upper < tolerance
    
    return sufficient, converged, (lower, upper, point)


def get_normalized_straddle_bounds(mu, sig, alpha=0.05):
    """
    Compute confidence bounds on straddle volume / rare class volume.
    
    Returns:
        lower: float (lower bound at 1-alpha confidence)
        upper: float (upper bound at 1-alpha confidence)
        point: float (point estimate)
    """
    P_err = norm.cdf(-np.abs(mu) / sig)
    tau = 0.025
    
    n = len(mu)
    rare_mask = (mu < 0) if (mu < 0).sum() < (mu >= 0).sum() else (mu >= 0)
    n_R = rare_mask.sum()
    
    straddle = P_err > tau
    k = straddle.sum()
    
    # Straddle fraction bounds
    L_straddle = beta.ppf(alpha/2, k, n - k + 1) if k > 0 else 0.0
    U_straddle = beta.ppf(1 - alpha/2, k + 1, n - k)
    
    # Rare class fraction bounds
    L_rare = beta.ppf(alpha/2, n_R, n - n_R + 1)
    U_rare = beta.ppf(1 - alpha/2, n_R + 1, n - n_R)
    
    # Normalized bounds (conservative combination)
    lower = L_straddle / U_rare
    upper = U_straddle / L_rare
    point = k / n_R if n_R > 0 else np.inf
    
    return lower, upper, point


