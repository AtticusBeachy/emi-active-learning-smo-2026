"""
GPR-based active learning for constraint boundary identification.

This script runs adaptive sampling experiments using Gaussian Process
Regression surrogates with various acquisition functions.
"""

import numpy as np
from numpy.random import default_rng
import pickle
import os

from pyDOE3 import lhs
from matplotlib import pyplot as plt
import matplotlib as mpl
import matplotlib.tri as mtri

from fit_gpr import fit_gpr
from predict_gpr_transform import predict_gpr_transform
from global_optimization import global_optimization
from evaluate_convergence_straddle import evaluate_convergence_straddle
from example_problems import get_problem
from gpr_acquisition_functions import (
    create_acquisition_fn,
    select_constraint_argmax_mean,
    select_constraint_argmax_prob,
)
from gpr_metrics import nrmse, classification_metrics, compute_feasibility

rng = default_rng()

# Configure matplotlib
mpl.rc("axes", labelsize=14)
mpl.rc("xtick", labelsize=12)
mpl.rc("ytick", labelsize=12)


# =============================================================================
# Configuration
# =============================================================================

# What to run
EXPERIMENTS = {
    "problems": ["multimodal"], #["vehicle_side_impact"], #["rosenbrock_10d"], #["rosenbrock_20d"], #["aircraft_lift"], #["ten_bar_truss"], #["rosenbrock_2d"],  #
    "acquisition_functions": [
        "GPR-EGRA", 
        "GPR-EMI", 
        "U", 
        "ranjan", 
        "picheny",
        "entropy",
        "lv_h",
        "straddle",
        "entropy_times_variance",
        "prob_misclass_times_sig",
        "chebyshev_pareto",
    ],
    "problem_iters": list(range(3, 17)),   #[1, 2],   #list(range(1, 17)),   #
}

# Algorithm parameters (shared across all experiments)
ALGORITHM_CONFIG = {
    "n_scatter_gauss": 128,
    "max_steps": 300,
    "straddle_tolerance": 0.05,  # convergence threshold for straddle/rare ratio
    "steps_to_converge": 3,      # require N consecutive converged steps before stopping
    "mcc_stability_threshold": 0.99,  # MCC between consecutive iterations for stability
}

# Per-acquisition-function settings
# - constraint_selector: how to choose the primary constraint to sample
#     "argmax_mean" = highest mean (closest to boundary)
#     "argmax_prob" = highest failure probability (mean/sig)
# - min_acquisition_fraction: also sample other constraints whose acquisition
#     value is >= this fraction of the primary constraint's value

egra_acquis_settings = {
    "constraint_selector": "argmax_mean",
    "min_acquisition_fraction": 0.0001,
}

common_acquis_settings = {
    "constraint_selector": "argmax_prob",
    "min_acquisition_fraction": 0.25,
}

ACQUISITION_SETTINGS = {
    "GPR-EGRA": {
        "constraint_selector": "argmax_mean",
        "min_acquisition_fraction": 0.0001,
    },
    "GPR-EMI": {
        "constraint_selector": "argmax_prob",
        "min_acquisition_fraction": 0.25,
    },
    "U": common_acquis_settings,
    "ranjan":  common_acquis_settings,
    "picheny": common_acquis_settings,
    "entropy": common_acquis_settings,
    "lv_h": common_acquis_settings,
    "straddle": common_acquis_settings,
    "entropy_times_variance": common_acquis_settings,
    "prob_misclass_times_sig": common_acquis_settings,
    "chebyshev_pareto": common_acquis_settings,
}


# =============================================================================
# Data Loading/Generation
# =============================================================================

def load_or_generate_training_data(Ndim, Nsamp, problem_iter):
    """Generate or load LHS training points in [0,1]^D."""
    filename = f"x_train_{Nsamp}_pts_{Ndim}D_{problem_iter}.pkl"

    if Ndim == 1:
        X_train = np.linspace(0, 1, Nsamp).reshape(-1, 1)
    else:
        try:
            with open(filename, "rb") as f:
                X_train = pickle.load(f)
        except FileNotFoundError:
            print("Generating training samples using LHS")
            X_train = lhs(Ndim, samples=Nsamp, criterion="maximin", iterations=1_000)
            with open(filename, "wb") as f:
                pickle.dump(X_train, f)
            print("DOE of training points complete")

    return X_train


def load_or_generate_test_data(problem):
    """Generate or load test points."""
    Ndim = problem.Ndim
    Ntest = problem.Ntest
    lb, ub = problem.lb, problem.ub

    if Ndim == 1:
        X_test = np.linspace(0, 1, 201).reshape(-1, 1)
        X_test_raw = (ub - lb) * X_test + lb
        test_plot_shape = None

    elif Ndim == 2:
        X1 = np.linspace(lb[0], ub[0], 129)
        X2 = np.linspace(lb[1], ub[1], 129)
        X1_grid, X2_grid = np.meshgrid(X1, X2)
        test_plot_shape = X1_grid.shape
        X_test_raw = np.column_stack([X1_grid.flatten(), X2_grid.flatten()])

    else:
        filename = f"X_test_E2NN_{Ntest}_{Ndim}D_samples"
        try:
            with open(filename, "rb") as f:
                X_test = pickle.load(f)
        except FileNotFoundError:
            print("Generating test samples using LHS")
            X_test = lhs(Ndim, samples=Ntest, criterion="maximin", iterations=1000)
            with open(filename, "wb") as f:
                pickle.dump(X_test, f)
            print("DOE of test points complete")
        X_test_raw = (ub - lb) * X_test + lb
        test_plot_shape = None

    return X_test_raw, test_plot_shape


def evaluate_test_data(problem, X_test_raw):
    """Evaluate true constraint values on test data."""
    N_constr = len(problem.constraint_fns)

    if not problem.hf_expensive:
        Ys_test = [problem.constraint_fns[c](X_test_raw) for c in range(N_constr)]
        Ys_test = [problem.transform_fns[c](Ys_test[c]) for c in range(N_constr)]
    else:
        filename = f"Y_test_E2NN_{problem.Ntest}_{problem.Ndim}D_samples"
        try:
            with open(filename, "rb") as f:
                Ys_test = pickle.load(f)
                Ys_test = [val.flatten() for val in Ys_test]
        except FileNotFoundError:
            Ys_test = [problem.constraint_fns[c](X_test_raw) for c in range(N_constr)]
            with open(filename, "wb") as f:
                pickle.dump(Ys_test, f)

    return Ys_test


# =============================================================================
# Metrics Computation
# =============================================================================

def compute_all_metrics(GPR_models, x_stand_objs, transform_fns,
                        Xs_test_raw, Ys_test_raw, N_constr):
    """Compute classification metrics for feasibility prediction."""
    Yc_preds = []
    for c in range(N_constr):
        Yc_pred, _ = predict_gpr_transform(
            GPR_models[c], Xs_test_raw[c], x_stand_objs[c])
        Yc_preds.append(Yc_pred)

    Y_true_feasible = compute_feasibility(Ys_test_raw)
    Y_pred_feasible = compute_feasibility(Yc_preds)

    return classification_metrics(Y_true_feasible, Y_pred_feasible), Yc_preds


# =============================================================================
# Plotting Functions
# =============================================================================

def plot_actual_vs_predicted(Y_test, Y_pred, Sig_pred, folder, c, step):
    """Plot actual vs predicted with error bars."""
    test_nrmse = nrmse(Y_pred, Y_test)

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.errorbar(Y_test.flatten(), Y_pred.flatten(), yerr=2*Sig_pred.flatten(),
                fmt="none", color="g", capsize=4, elinewidth=0.5, alpha=0.2,
                label="$\\pm 2\\sigma$ error bars", zorder=1)
    ax.scatter(Y_test, Y_pred, c="b", marker=".", label="test predictions", zorder=2)
    ax.plot(Y_test, Y_test, "k-", linewidth=1, label="true", zorder=3)
    ax.set_title(f"GPR fit (Test NRMSE={test_nrmse:.4f})")
    ax.set_xlabel("Actual", fontsize=18)
    ax.set_ylabel("Predicted", fontsize=18)
    ax.legend(loc="lower right")
    plt.savefig(f"{folder}/Actual vs Predicted GPR for constraint {c} (step {step}).png", dpi=300)
    plt.close(fig)


def plot_acquisition_2d(X_test_raw, acq_values, x_opt, acq_opt, X_train_raw,
                        folder, step, acq_name):
    """Plot 2D acquisition function surface."""
    X1 = X_test_raw[:, 0]
    X2 = X_test_raw[:, 1]
    tri = mtri.Triangulation(X1, X2)

    fig = plt.figure(figsize=(6.4, 4.8))
    ax = fig.add_subplot(111, projection="3d")
    ax.grid(False)

    surf = ax.plot_trisurf(X1, X2, acq_values, triangles=tri.triangles,
                           color="k", alpha=0.5, linewidth=0.2, label=acq_name)
    surf._facecolors2d = surf._facecolor3d
    surf._edgecolors2d = surf._edgecolor3d

    ax.scatter(x_opt[:, 0], x_opt[:, 1], acq_opt, c="r", marker="o", label="optimum")
    ax.scatter(X_train_raw[:, 0], X_train_raw[:, 1], np.zeros(len(X_train_raw)),
               c="gray", marker="o", label="data locations")

    ax.set_title(f"Acquisition Function (step {step})")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_zlabel(acq_name)
    ax.legend(loc="upper right")

    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.fill = False
        pane.set_edgecolor("w")

    plt.savefig(f"{folder}/Acquisition ({step} steps).png", dpi=300)
    plt.close(fig)


def plot_constraints_2d(X_test_raw, test_plot_shape, Ys_test_raw, Yc_preds,
                        Xs_train_raw, new_X, lb, ub, folder, step, N_constr):
    """Plot 2D constraint contours with predicted vs true boundaries."""
    from numpy import ma

    X_plot1 = X_test_raw[:, 0].reshape(test_plot_shape)
    X_plot2 = X_test_raw[:, 1].reshape(test_plot_shape)

    Yc_plot = [Yc.reshape(test_plot_shape) for Yc in Yc_preds]

    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.spines.top"] = False

    fig = plt.figure()
    plt.axis("square")

    pad = 0.2
    plt.xlim([lb[0] - pad, ub[0] + pad])
    plt.ylim([lb[1] - pad, ub[1] + pad])

    colors = ["r", "b", "g"]
    markers = [mpl.markers.MarkerStyle("o", fillstyle="none"), "x", "+"]

    # Shade predicted infeasible
    shader = np.zeros(test_plot_shape)
    for Yc in Yc_plot:
        Gshade = ma.masked_where(Yc < 0, shader)
        plt.contourf(X_plot1, X_plot2, Gshade, alpha=0.5, colors="gray")

    # True contour (black)
    for Y_test in Ys_test_raw:
        plt.contour(X_plot1, X_plot2, Y_test.reshape(test_plot_shape),
                    [0], linewidths=2, colors="k")

    # Predicted constraints (color)
    for c, Yc in enumerate(Yc_plot):
        plt.contour(X_plot1, X_plot2, Yc, [0], linewidths=2, colors=colors[c % 3])

    # Current and acquisition points
    for c in range(N_constr):
        plt.scatter(Xs_train_raw[c][:, 0], Xs_train_raw[c][:, 1],
                    c="k", marker=markers[c % 3])
        if len(new_X[c]):
            plt.scatter(new_X[c][:, 0], new_X[c][:, 1],
                        c=colors[c % 3], marker=markers[c % 3], zorder=100 + c)

    plt.xlabel("$x_1$")
    plt.ylabel("$x_2$")
    plt.savefig(f"{folder}/Constraint plottings (step {step}).png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    plt.rcParams["axes.spines.right"] = True
    plt.rcParams["axes.spines.top"] = True


def plot_history(data, folder, acq_name):
    """Plot convergence history figures."""
    iters = data["iters"]
    EFFs = data["EFFs"]
    total_samples = data["total_samples"]
    straddle_ratios = data["straddle_ratios"]
    straddle_lower = data.get("straddle_lower", straddle_ratios)
    straddle_upper = data.get("straddle_upper", straddle_ratios)
    straddle_tolerance = data.get("straddle_tolerance", None)
    Precisions = data["Precisions"]
    Recalls = data["Recalls"]
    F1_scores = data["F1_scores"]
    MCCs = data["MCCs"]

    # Acquisition value history
    for log_scale in [False, True]:
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        ax.plot(iters, EFFs, "r.-", linewidth=2, label=acq_name)
        ax.set_title(f"{acq_name} history")
        ax.set_xlabel("iteration")
        ax.set_ylabel(acq_name)
        ax.legend(loc="upper right")
        if log_scale:
            plt.yscale("log")
        suffix = " log" if log_scale else ""
        plt.savefig(f"{folder}/History {acq_name}{suffix}.png", dpi=300)
        plt.close(fig)

    # Straddle ratio history with bounds
    fig, ax = plt.subplots(figsize=(6.4, 4.8))

    # Plot bounds with shading
    ax.fill_between(iters, straddle_lower, straddle_ratios,
                    alpha=0.3, color="b", linewidth=0)
    ax.fill_between(iters, straddle_ratios, straddle_upper,
                    alpha=0.3, color="b", linewidth=0)
    ax.plot(iters, straddle_lower, "b-", linewidth=1, label="bounds")
    ax.plot(iters, straddle_upper, "b-", linewidth=1)
    ax.plot(iters, straddle_ratios, "b.-", linewidth=2, label="straddle/rare")

    # Convergence tolerance line
    if straddle_tolerance is not None:
        ax.axhline(y=straddle_tolerance, color="r", linestyle="--",
                   linewidth=1, label=f"tolerance ({straddle_tolerance})")

    ax.set_title("Straddle ratio history")
    ax.set_xlabel("iteration")
    ax.set_ylabel("straddle/rare ratio")
    ax.legend(loc="upper right")
    plt.yscale("log")
    plt.savefig(f"{folder}/History straddle ratio.png", dpi=300)
    plt.close(fig)

    # Classification metrics
    metrics_to_plot = [
        ("Precisions", Precisions, "r"),
        ("Recalls", Recalls, "g"),
        ("F1_scores", F1_scores, "k"),
        ("MCCs", MCCs, "k"),
    ]
    for name, values, color in metrics_to_plot:
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        ax.plot(total_samples, values, f"{color}.-", linewidth=2, label=name.rstrip("s"))
        ax.set_title(f"{name.rstrip('s')} history")
        ax.set_xlabel("constraint evaluations")
        ax.set_ylabel(name.rstrip("s"))
        ax.legend(loc="lower right")
        plt.savefig(f"{folder}/History {name.rstrip('s')}.png", dpi=300)
        plt.close(fig)


# =============================================================================
# Acquisition Computation
# =============================================================================

def compute_acquisition(x, GPR_models, x_stand_objs, transform_fns,
                        acq_fn, constraint_selector):
    """
    Compute acquisition value using factory-created acquisition function.

    Predicts all constraints, selects the worst constraint per point using
    the provided selector, then computes acquisition values.

    Args:
        x: (N, D) input points
        GPR_models: list of fitted GPR models
        x_stand_objs: list of StandardScaler objects
        transform_fns: list of output transform functions
        acq_fn: callable (mu, sig) -> acquisition_value (from create_acquisition_fn)
        constraint_selector: callable (mus, sigs) -> constraint_indices

    Returns:
        acq_values: (N,) acquisition values
        c_idx: (N,) selected constraint indices
    """
    x = np.atleast_2d(x)
    N = x.shape[0]
    N_constr = len(GPR_models)
    eps = np.finfo("float64").eps

    mus = np.zeros((N, N_constr))
    sigs = np.zeros((N, N_constr))

    for c in range(N_constr):
        mu_c, sig_c = predict_gpr_transform(
            GPR_models[c], x, x_stand_objs[c], transform_fns[c])
        mus[:, c] = mu_c.flatten()
        sigs[:, c] = sig_c.flatten() + eps

    c_idx = constraint_selector(mus, sigs)
    pt_idx = np.arange(N)
    mu = mus[pt_idx, c_idx]
    sig = sigs[pt_idx, c_idx]

    return acq_fn(mu, sig), c_idx


# =============================================================================
# Batch Selection
# =============================================================================

def select_constraints_to_sample(acquisition_values, primary_constraint, min_fraction):
    """
    Select which constraints to sample based on acquisition values.

    The primary constraint (selected by constraint_selector) is always sampled.
    Other constraints are also sampled if their acquisition value is within
    min_fraction of the primary constraint's value.

    Args:
        acquisition_values: (N_constr,) acquisition value for each constraint
        primary_constraint: index of the primary constraint (always sampled)
        min_fraction: threshold fraction - also sample constraints with
                      acquisition >= primary_value * min_fraction

    Returns:
        List of constraint indices to sample (always includes primary_constraint)

    Example:
        If acquisition_values = [0.8, 0.3, 0.1], primary_constraint = 0,
        and min_fraction = 0.25:
        - Primary value is 0.8, threshold is 0.8 * 0.25 = 0.2
        - Constraint 0 (primary, always included)
        - Constraint 1 (0.3 >= 0.2, included)
        - Constraint 2 (0.1 < 0.2, not included)
        - Returns [0, 1]
    """
    primary_value = acquisition_values[primary_constraint]
    threshold = primary_value * min_fraction
    selected = [primary_constraint]  # always include primary
    for c, val in enumerate(acquisition_values):
        if c != primary_constraint and val >= threshold:
            selected.append(c)
    return sorted(selected)


# =============================================================================
# Main Adaptive Sampling Loop
# =============================================================================

def run_adaptive_sampling(problem_name, acquisition_fn_name, problem_iter,
                          algorithm_config, acquisition_settings):
    """Run adaptive sampling experiment."""

    # Load problem configuration
    problem = get_problem(problem_name)
    Ndim = problem.Ndim
    Nsamp = problem.Nsamp
    lb, ub = problem.lb, problem.ub
    N_constr = len(problem.constraint_fns)
    transform_fns = problem.transform_fns

    # Create output folder
    folder_name = f"{acquisition_fn_name}_example_{problem_iter}"
    os.makedirs(folder_name, exist_ok=True)

    # Load/generate data
    X_train = load_or_generate_training_data(Ndim, Nsamp, problem_iter)
    X_train_raw = (ub - lb) * X_train + lb

    X_test_raw, test_plot_shape = load_or_generate_test_data(problem)
    Ys_test_raw = evaluate_test_data(problem, X_test_raw)

    # Initialize training data storage
    Xs_train_raw = [np.zeros([0, Ndim]) for _ in range(N_constr)]
    Ys_train_raw = [np.array([]) for _ in range(N_constr)]
    Xs_test_raw_list = [X_test_raw for _ in range(N_constr)]

    # Initialize with training data for all constraints
    new_X = [X_train_raw.copy() for _ in range(N_constr)]

    GPR_models = [None] * N_constr
    x_stand_objs = [None] * N_constr

    # Algorithm parameters
    MAX_STEP = algorithm_config.get("max_steps", 300)
    straddle_tolerance = algorithm_config.get("straddle_tolerance", 0.05)
    steps_to_converge = algorithm_config.get("steps_to_converge", 3)
    mcc_stability_threshold = algorithm_config.get("mcc_stability_threshold", 0.99)
    n_scatter_gauss = algorithm_config.get("n_scatter_gauss", 128)

    # Per-acquisition-function parameters
    min_acquisition_fraction = acquisition_settings.get("min_acquisition_fraction", 0.25)

    N_STEP = 1
    consecutive_converged_steps = 0

    # History storage
    EFFs = []
    straddle_ratios = []
    straddle_lower = []
    straddle_upper = []
    Precisions, Recalls, F1_scores, MCCs, total_samples = [], [], [], [], []

    # Create acquisition function and constraint selector
    acq_fn = create_acquisition_fn(acquisition_fn_name)

    selector_name = acquisition_settings.get("constraint_selector", "argmax_prob")
    if selector_name == "argmax_mean":
        constraint_selector = select_constraint_argmax_mean
    else:
        constraint_selector = select_constraint_argmax_prob

    fully_converged = False
    prev_Y_pred_feasible = None  # For MCC stability check

    while not fully_converged and N_STEP <= MAX_STEP:

        # Evaluate new points and update models
        for c in range(N_constr):
            if new_X[c].size:
                new_Yc = problem.constraint_fns[c](new_X[c])
                Xs_train_raw[c] = np.vstack([Xs_train_raw[c], new_X[c]])
                Ys_train_raw[c] = np.hstack([Ys_train_raw[c], new_Yc])
                GPR_models[c], x_stand_objs[c] = fit_gpr(
                    Xs_train_raw[c], Ys_train_raw[c])

        # Plot actual vs predicted for each constraint
        for c in range(N_constr):
            Y_gpr_test, Sig_gpr_test = predict_gpr_transform(
                GPR_models[c], Xs_test_raw_list[c], x_stand_objs[c], transform_fns[c])
            plot_actual_vs_predicted(Ys_test_raw[c], Y_gpr_test, Sig_gpr_test,
                                     folder_name, c, N_STEP)

        # Compute classification metrics
        metrics, Yc_preds = compute_all_metrics(
            GPR_models, x_stand_objs, transform_fns,
            Xs_test_raw_list, Ys_test_raw, N_constr)

        Precisions.append(metrics["Precision"])
        Recalls.append(metrics["Recall"])
        F1_scores.append(metrics["F1"])
        MCCs.append(metrics["MCC"])

        Nsamps = [Ys_train_raw[c].size for c in range(N_constr)]
        total_samples.append(int(np.sum(Nsamps)))

        # Compute current feasibility predictions for stability check
        Y_pred_feasible = compute_feasibility(Yc_preds)

        # Check MCC stability with previous iteration
        if prev_Y_pred_feasible is not None:
            mcc_vs_prev = classification_metrics(
                prev_Y_pred_feasible, Y_pred_feasible)["MCC"]
            mcc_stable = mcc_vs_prev >= mcc_stability_threshold
        else:
            mcc_vs_prev = np.nan
            mcc_stable = False  # First iteration cannot be stable

        # Check convergence using straddle volume
        print(f"Step {N_STEP}: Checking convergence...")
        straddle_converged, n_conv_samples, bounds = evaluate_convergence_straddle(
            GPR_models, x_stand_objs, transform_fns,
            lb, ub, straddle_tolerance)
        lower, upper, point = bounds
        straddle_ratios.append(point)
        straddle_lower.append(lower)
        straddle_upper.append(upper)

        # Track consecutive converged steps (both criteria must be met)
        step_converged = straddle_converged and mcc_stable
        if step_converged:
            consecutive_converged_steps += 1
        else:
            consecutive_converged_steps = 0

        fully_converged = consecutive_converged_steps >= steps_to_converge

        print(f"  Straddle ratio: {point:.4f} (bounds: [{lower:.4f}, {upper:.4f}]), "
              f"tolerance: {straddle_tolerance}")
        print(f"  MCC vs prev: {mcc_vs_prev:.4f}, stable: {mcc_stable}")
        print(f"  Converged this step: {step_converged}, "
              f"consecutive: {consecutive_converged_steps}/{steps_to_converge}")

        # Store current predictions for next iteration's stability check
        prev_Y_pred_feasible = Y_pred_feasible

        if fully_converged:
            print(f"Fully converged at step {N_STEP} "
                  f"({steps_to_converge} consecutive steps below tolerance)!")
            # Still do one more acquisition optimization to record final EFF
            obj_fn = lambda x: -compute_acquisition(
                x, GPR_models, x_stand_objs, transform_fns, acq_fn, constraint_selector)[0]
            x_opt, f_opt, *_ = global_optimization(
                obj_fn, lb, ub, Ndim,
                n_scatter_init=1_000, n_local_opts=10,
                previous_local_xopt=np.array([]), n_scatter_gauss=n_scatter_gauss)
            x_opt = x_opt.reshape(1, -1)
            EFF_opt, c_idx = compute_acquisition(
                x_opt, GPR_models, x_stand_objs, transform_fns, acq_fn, constraint_selector)
            EFFs.append(float(EFF_opt[0]))
            break

        # Optimize acquisition function
        print("Beginning acquisition optimization")
        obj_fn = lambda x: -compute_acquisition(
            x, GPR_models, x_stand_objs, transform_fns, acq_fn, constraint_selector)[0]

        x_opt, f_opt, *_ = global_optimization(
            obj_fn, lb, ub, Ndim,
            n_scatter_init=1_000, n_local_opts=10,
            previous_local_xopt=np.array([]), n_scatter_gauss=n_scatter_gauss)
        x_opt = x_opt.reshape(1, -1)

        EFF_opt, c_idx = compute_acquisition(
            x_opt, GPR_models, x_stand_objs, transform_fns, acq_fn, constraint_selector)
        EFFs.append(float(EFF_opt[0]))

        # Plot acquisition (2D only)
        if Ndim == 2:
            EFF_plot = -obj_fn(X_test_raw)
            plot_acquisition_2d(X_test_raw, EFF_plot, x_opt, EFF_opt,
                                X_train_raw, folder_name, N_STEP, acquisition_fn_name)

        # Save iteration data
        with open(f"{folder_name}/sample_data_step_{N_STEP}.txt", "w") as f:
            f.write(f"step: {N_STEP}\n")
            f.write(f"EFF_opt: {EFF_opt[0]}\n")
            f.write(f"straddle_ratio: {point}\n")
            f.write(f"straddle_bounds: [{lower}, {upper}]\n")
            f.write(f"total_samples: {total_samples[-1]}\n")
            f.write(f"Precision: {Precisions[-1]}\n")
            f.write(f"Recall: {Recalls[-1]}\n")
            f.write(f"F1: {F1_scores[-1]}\n")
            f.write(f"MCC: {MCCs[-1]}\n")

        # Compute acquisition value for each constraint at optimal point
        # Primary constraint (c_idx) is always sampled; others are sampled if
        # their acquisition value is within min_acquisition_fraction of primary
        constraint_acq_values = []
        for c in range(N_constr):
            mu_c, sig_c = predict_gpr_transform(
                GPR_models[c], x_opt, x_stand_objs[c], transform_fns[c])
            acq_c = acq_fn(mu_c.flatten(), sig_c.flatten())[0]
            constraint_acq_values.append(acq_c)

        primary_constraint = int(c_idx[0])  # c_idx is from compute_acquisition
        constraints_to_sample = select_constraints_to_sample(
            constraint_acq_values, primary_constraint, min_acquisition_fraction)

        # Add new sample only to selected constraints
        for c in range(N_constr):
            if c in constraints_to_sample:
                new_X[c] = x_opt
            else:
                new_X[c] = np.zeros((0, Ndim))  # empty array

        print(f"  Sampling constraints: {constraints_to_sample} "
              f"(acquisition values: {[f'{v:.4f}' for v in constraint_acq_values]})")

        # Plot constraints (2D only)
        if Ndim == 2:
            fig = plt.figure()
            plt.close(fig)
            plot_constraints_2d(X_test_raw, test_plot_shape, Ys_test_raw, Yc_preds,
                                Xs_train_raw, new_X, lb, ub, folder_name, N_STEP, N_constr)

        N_STEP += 1

    # Save final results
    data = {
        "EFFs": np.array(EFFs),
        "iters": np.arange(1, len(EFFs) + 1),
        "total_samples": np.array(total_samples),
        "straddle_ratios": np.array(straddle_ratios),
        "straddle_lower": np.array(straddle_lower),
        "straddle_upper": np.array(straddle_upper),
        "straddle_tolerance": straddle_tolerance,
        "Precisions": np.array(Precisions),
        "Recalls": np.array(Recalls),
        "F1_scores": np.array(F1_scores),
        "MCCs": np.array(MCCs),
    }

    filename = f"{folder_name}/plotting_data_{acquisition_fn_name}_iter_{problem_iter}.pkl"
    with open(filename, "wb") as f:
        pickle.dump(data, f)

    # Plot history
    plot_history(data, folder_name, acquisition_fn_name)

    return data


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    for problem_name in EXPERIMENTS["problems"]:
        for acquisition_fn_name in EXPERIMENTS["acquisition_functions"]:
            for problem_iter in EXPERIMENTS["problem_iters"]:
                print(f"\n{'='*60}")
                print(f"Running {acquisition_fn_name} on {problem_name}, iter {problem_iter}")
                print(f"{'='*60}\n")

                acq_settings = ACQUISITION_SETTINGS.get(acquisition_fn_name, {})
                run_adaptive_sampling(problem_name, acquisition_fn_name, problem_iter,
                                      ALGORITHM_CONFIG, acq_settings)

    print("\nProgram completed successfully")
