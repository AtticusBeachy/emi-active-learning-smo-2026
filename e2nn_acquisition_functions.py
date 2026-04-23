"""
Acquisition functions for E2NN-based active learning.

This module provides the EMI acquisition function for neural network ensemble
surrogates with t-distribution uncertainty quantification.
"""

import numpy as np
from scipy.stats import t

from predict_ensemble_transform import predict_ensemble_transform


def EMI(X_unscaled, e2nn_ensembles, emulator_function_lists, x_scale_objs,
        y_scale_objs, transform_fns, analytical_constraint_fns=None):
    """
    Expected Magnitude of Incorrectness (EMI) acquisition function.

    Uses t-distribution for uncertainty quantification from NN ensembles.
    Points that violate analytical constraints are masked to have zero
    acquisition value.

    Args:
        X_unscaled: (N, D) input points in original scale
        e2nn_ensembles: list of NN ensembles, one per constraint
        emulator_function_lists: list of emulator function lists
        x_scale_objs: list of input scalers
        y_scale_objs: list of output scalers
        transform_fns: list of output transform functions
        analytical_constraint_fns: list of callable constraints that return
            positive values when violated (default None)

    Returns:
        emi: (N,) acquisition values
        c_idx: (N,) selected constraint indices
    """
    X_unscaled = np.atleast_2d(X_unscaled)
    eps = np.finfo("float64").eps
    N_constr = len(e2nn_ensembles)

    ys = []
    sigs = []
    dfs = []
    for c in range(N_constr):
        y_c, sig_c, df = predict_ensemble_transform(
            X_unscaled, e2nn_ensembles[c], emulator_function_lists[c],
            x_scale_objs[c], y_scale_objs[c], transform_fns[c])
        ys.append(y_c.reshape(-1, 1))
        sigs.append(sig_c.reshape(-1, 1) + eps)
        dfs.append(df)

    ys = np.hstack(ys)
    sigs = np.hstack(sigs)
    dfs = np.array(dfs)
    dfs_tiled = np.tile(dfs, [ys.shape[0], 1])

    # Choose constraint with highest probability of failure
    p_fails = 1 - t.cdf((0 - ys) / sigs, dfs_tiled)
    c_idx = np.argmax(p_fails, axis=1)
    pt_idx = np.arange(ys.shape[0])
    mu = ys[pt_idx, c_idx]
    sig = sigs[pt_idx, c_idx]
    df = dfs_tiled[pt_idx, c_idx]

    # Calculate EMI using t-distribution
    z = mu / sig
    emi = -np.abs(mu) * t.cdf(-np.abs(z), df) + df / (df - 1) * (1 + z**2 / df) * sig * t.pdf(z, df)

    # Mask out points that violate analytical constraints
    if analytical_constraint_fns:
        for constraint_fn in analytical_constraint_fns:
            violation = constraint_fn(X_unscaled) > 0  # True where violated
            emi = np.where(violation.flatten(), 0.0, emi)

    return emi, c_idx
