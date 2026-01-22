"""
E2NN-based active learning for constraint boundary identification.

This script runs adaptive sampling experiments using Neural Network Ensemble
surrogates with the EMI (Expected Magnitude of Incorrectness) acquisition function.
"""

import numpy as np
from numpy.random import default_rng
import pickle
import os

from pyDOE3 import lhs
from matplotlib import pyplot as plt
import matplotlib as mpl
import matplotlib.tri as mtri
from scipy.stats import t

import torch

from build_ensemble import build_ensemble
from predict_ensemble_transform import predict_ensemble_transform
from global_optimization import global_optimization
from evaluate_convergence_straddle_tdist import evaluate_convergence_straddle_tdist
from example_problems import get_problem
from user_defined_test_functions import uninformative_nd_lf
from plot_ensemble_details_constraint import plot_ensemble_details_constraint
from gpr_metrics import classification_metrics


rng = default_rng()

# Configure matplotlib
mpl.rc("axes", labelsize=14)
mpl.rc("xtick", labelsize=12)
mpl.rc("ytick", labelsize=12)

# PyTorch dtype
chosen_dtype = torch.double  #torch.float  #


# =============================================================================
# Configuration
# =============================================================================

EXPERIMENTS = {
    "problems": ["multimodal"], #["rosenbrock_2d"],  #["vehicle_side_impact"], #["rosenbrock_10d"], #["rosenbrock_20d"], #["aircraft_lift"], #["ten_bar_truss"], #
    "acquisition_functions": ["E2NN-EMI-1L"],
    # "acquisition_functions": ["E2NN-EMI-2L"],
    # "acquisition_functions": ["E2NN-EMI"],
    # "acquisition_functions": ["E2NN-EMI-1L-small"],
    "problem_iters": [1, 2],
}
# (acquisition function name doesn't do anything. 
# Just use it for labels)

ALGORITHM_CONFIG = {
    "n_scatter_gauss": 128,
    "max_steps": 200,
    "straddle_tolerance": 0.05,
    "steps_to_converge": 3,
    "mcc_stability_threshold": 0.99,  # MCC between consecutive iterations for stability
    "eff_ratio": 4.0,  # sample all constraints within this factor of best
}

# Ensemble architecture settings
N_COPY_ARCH = 2  # number of copies of each NN architecture
ENSEMBLE_SETTINGS = N_COPY_ARCH * [
    {"n_layers": 1, "activation": "fourier", "freq_factor": 1.0},
    {"n_layers": 1, "activation": "fourier", "freq_factor": 1.1},
    {"n_layers": 1, "activation": "fourier", "freq_factor": 1.2},
    {"n_layers": 1, "activation": "swish", "freq_factor": np.nan},
    {"n_layers": 1, "activation": "fourier", "freq_factor": 1.0},
    {"n_layers": 1, "activation": "fourier", "freq_factor": 1.1},
    {"n_layers": 1, "activation": "fourier", "freq_factor": 1.2},
    {"n_layers": 1, "activation": "swish", "freq_factor": np.nan},
]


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
        X1 = np.linspace(lb[0], ub[0], 65)
        X2 = np.linspace(lb[1], ub[1], 65)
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


def evaluate_test_data(problem, X_test_raw, save_interval=10):
    """Evaluate true constraint values on test data.

    For expensive functions, prints progress and periodically saves intermediate
    results to allow resuming if the run is interrupted.

    Parameters
    ----------
    problem : Problem
        The problem object containing constraint functions.
    X_test_raw : ndarray
        Test points to evaluate.
    save_interval : int
        How often to save intermediate results (every N points).
    """
    N_constr = len(problem.constraint_fns)
    N_test = X_test_raw.shape[0]

    if not problem.hf_expensive:
        Ys_test = [problem.constraint_fns[c](X_test_raw) for c in range(N_constr)]
        Ys_test = [problem.transform_fns[c](Ys_test[c]) for c in range(N_constr)]
    else:
        filename = f"Y_test_E2NN_{problem.Ntest}_{problem.Ndim}D_samples"
        partial_filename = f"Y_test_E2NN_{problem.Ntest}_{problem.Ndim}D_samples_partial"

        # Check if complete file exists
        try:
            with open(filename, "rb") as f:
                Ys_test = pickle.load(f)
                Ys_test = [val.flatten() for val in Ys_test]
            print(f"Loaded complete test data from {filename}")
            return Ys_test
        except FileNotFoundError:
            pass

        # Check if partial file exists to resume from
        start_idx = 0
        Ys_test = [np.full(N_test, np.nan) for _ in range(N_constr)]

        try:
            with open(partial_filename, "rb") as f:
                partial_data = pickle.load(f)
                start_idx = partial_data["completed_idx"]
                for c in range(N_constr):
                    Ys_test[c][:start_idx] = partial_data["Ys_test"][c][:start_idx]
            print(f"Resuming from {partial_filename} at index {start_idx}/{N_test}")
        except FileNotFoundError:
            print(f"Generating test data ({N_test} points, {N_constr} constraints)")

        # Evaluate remaining points one at a time with progress
        for i in range(start_idx, N_test):
            X_i = X_test_raw[i:i+1, :]  # Keep 2D shape
            for c in range(N_constr):
                Ys_test[c][i] = float(problem.constraint_fns[c](X_i))

            # Print progress
            if (i + 1) % save_interval == 0 or i == N_test - 1:
                pct = 100.0 * (i + 1) / N_test
                print(f"  Progress: {i + 1}/{N_test} ({pct:.1f}%)")

            # Periodically save intermediate results
            if (i + 1) % save_interval == 0 and i < N_test - 1:
                partial_data = {
                    "completed_idx": i + 1,
                    "Ys_test": Ys_test,
                }
                with open(partial_filename, "wb") as f:
                    pickle.dump(partial_data, f)

        # Save complete file and remove partial file
        with open(filename, "wb") as f:
            pickle.dump(Ys_test, f)
        print(f"Saved complete test data to {filename}")

        if os.path.exists(partial_filename):
            os.remove(partial_filename)
            print(f"Removed partial file {partial_filename}")

    return Ys_test


# =============================================================================
# Metrics Computation
# =============================================================================

def compute_classification_metrics(Ys_test_raw, Yc_preds):
    """Compute classification metrics for feasibility prediction."""
    Ys_true = np.vstack(Ys_test_raw)
    Ys_feasible_true = np.all(Ys_true <= 0, axis=0)

    Ys_pred = np.vstack(Yc_preds)
    Ys_feasible_pred = np.all(Ys_pred <= 0, axis=0)

    TP = np.sum(Ys_feasible_true & Ys_feasible_pred)
    FP = np.sum(~Ys_feasible_true & Ys_feasible_pred)
    FN = np.sum(Ys_feasible_true & ~Ys_feasible_pred)
    TN = np.sum(~Ys_feasible_true & ~Ys_feasible_pred)

    if not TP:
        Precision, Recall, F1 = 0.0, 0.0, 0.0
    else:
        Precision = TP / (TP + FP)
        Recall = TP / (TP + FN)
        F1 = 2 * Precision * Recall / (Precision + Recall)

    if (TP + FP) * (TP + FN) * (TN + FP) * (TN + FN) == 0:
        MCC = 0.0
    else:
        MCC = (TP * TN - FP * FN) / ((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)) ** 0.5

    return {
        "Precision": Precision,
        "Recall": Recall,
        "F1": F1,
        "MCC": MCC,
        "TP": TP,
        "TN": TN,
        "FP": FP,
        "FN": FN,
    }


# =============================================================================
# Plotting Functions
# =============================================================================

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
    ax.fill_between(iters, straddle_lower, straddle_ratios,
                    alpha=0.3, color="b", linewidth=0)
    ax.fill_between(iters, straddle_ratios, straddle_upper,
                    alpha=0.3, color="b", linewidth=0)
    ax.plot(iters, straddle_lower, "b-", linewidth=1, label="bounds")
    ax.plot(iters, straddle_upper, "b-", linewidth=1)
    ax.plot(iters, straddle_ratios, "b.-", linewidth=2, label="straddle/rare")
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
# Acquisition Function
# =============================================================================

def EMI(X_unscaled, e2nn_ensembles, emulator_function_lists, x_scale_objs,
        y_scale_objs, transform_fns):
    """
    Expected Magnitude of Incorrectness (EMI) acquisition function.

    Uses t-distribution for uncertainty quantification from NN ensembles.
    """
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

    return emi, c_idx


# =============================================================================
# Main Adaptive Sampling Loop
# =============================================================================

def run_adaptive_sampling(problem_name, acquisition_fn_name,
                          problem_iter, algorithm_config,
                          ensemble_settings,
                          plot_details=False):
    """Run adaptive sampling experiment with NN ensembles."""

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
    #Xs_test_raw_list = [X_test_raw for _ in range(N_constr)]

    # Initialize with training data for all constraints
    new_X = [X_train_raw.copy() for _ in range(N_constr)]

    # Ensemble model storage
    e2nn_ensembles = [None] * N_constr
    x_scale_objs = [None] * N_constr
    y_scale_objs = [None] * N_constr
    emulator_function_lists = [[uninformative_nd_lf] for _ in range(N_constr)]
    # For plotting ensmeble details
    e2nn_ensembles_all = [None] * N_constr
    bad_model_idx_lists = [None] * N_constr

    # Fourier frequency factors (adaptively increased if training fails)
    fourier_factors_1L = [1.0] * N_constr
    fourier_factors_2L = [1.0] * N_constr

    # Algorithm parameters
    MAX_STEP = algorithm_config.get("max_steps", 300)
    straddle_tolerance = algorithm_config.get("straddle_tolerance", 0.05)
    steps_to_converge = algorithm_config.get("steps_to_converge", 3)
    mcc_stability_threshold = algorithm_config.get("mcc_stability_threshold", 0.99)
    n_scatter_gauss = algorithm_config.get("n_scatter_gauss", 128)
    eff_ratio = algorithm_config.get("eff_ratio", 4.0)

    N_STEP = 1
    consecutive_converged_steps = 0

    # History storage
    EFFs = []
    straddle_ratios = []
    straddle_lower = []
    straddle_upper = []
    Precisions, Recalls, F1_scores, MCCs, total_samples = [], [], [], [], []

    fully_converged = False
    prev_Y_pred_feasible = None  # For MCC stability check

    while not fully_converged and N_STEP <= MAX_STEP:

        # Evaluate new points and update models
        for c in range(N_constr):
            if new_X[c].size:
                new_Yc = problem.constraint_fns[c](new_X[c])
                Xs_train_raw[c] = np.vstack([Xs_train_raw[c], new_X[c]])
                Ys_train_raw[c] = np.hstack([Ys_train_raw[c], new_Yc])

                # Build ensemble with adaptive frequency tuning
                frequencies_good = False
                while not frequencies_good:
                    (e2nn_ensembles[c], x_scale_objs[c], y_scale_objs[c],
                     fail_1L, fail_2L, e2nn_ensembles_all[c],
                     bad_model_idx_lists[c]) = build_ensemble(
                        emulator_function_lists[c], Xs_train_raw[c],
                        Ys_train_raw[c].reshape(-1, 1), lb, ub,
                        ensemble_settings=ensemble_settings,
                        fourier_factor_1L=fourier_factors_1L[c],
                        fourier_factor_2L=fourier_factors_2L[c],
                        dtype=chosen_dtype)

                    if fail_1L:
                        fourier_factors_1L[c] *= 1.2
                    if fail_2L:
                        fourier_factors_2L[c] *= 1.2
                    if not (fail_1L or fail_2L):
                        frequencies_good = True

                if plot_details:
                    # Detailed plotting
                    print("Plotting ensemble details")
                    plot_ensemble_details_constraint(
                        e2nn_ensembles[c], c,
                        e2nn_ensembles_all[c],
                        bad_model_idx_lists[c],
                        emulator_function_lists[c],
                        lb, ub, x_scale_objs[c], y_scale_objs[c], 
                        Xs_train_raw[c], Ys_train_raw[c], 
                        X_test_raw, Ys_test_raw[c], 
                        fourier_factors_1L[c], fourier_factors_2L[c], 
                        folder_name,
                    )
                    print("Done plotting ensemble details")

        # Get predictions for metrics
        Yc_preds = []
        for c in range(N_constr):
            Yc_pred, *_ = predict_ensemble_transform(
                X_test_raw, e2nn_ensembles[c], emulator_function_lists[c],
                x_scale_objs[c], y_scale_objs[c], transform_fns[c])
            Yc_preds.append(Yc_pred.flatten())

        # Compute classification metrics
        metrics = compute_classification_metrics(Ys_test_raw, Yc_preds)
        Precisions.append(metrics["Precision"])
        Recalls.append(metrics["Recall"])
        F1_scores.append(metrics["F1"])
        MCCs.append(metrics["MCC"])

        Nsamps = [Ys_train_raw[c].size for c in range(N_constr)]
        total_samples.append(int(np.sum(Nsamps)))

        # Compute current feasibility predictions for stability check
        Y_pred_feasible = np.all(np.vstack(Yc_preds) <= 0, axis=0)

        # Check MCC stability with previous iteration
        if prev_Y_pred_feasible is not None:
            mcc_vs_prev = classification_metrics(
                prev_Y_pred_feasible, Y_pred_feasible)["MCC"]
            mcc_stable = mcc_vs_prev >= mcc_stability_threshold
        else:
            mcc_vs_prev = np.nan
            mcc_stable = False  # First iteration cannot be stable

        # Check convergence using straddle volume (t-distribution)
        print(f"Step {N_STEP}: Checking convergence...")
        straddle_converged, n_conv_samples, bounds = evaluate_convergence_straddle_tdist(
            e2nn_ensembles, emulator_function_lists, x_scale_objs, y_scale_objs,
            transform_fns, lb, ub, straddle_tolerance)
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
            # Record final EFF
            obj_fn = lambda x: -EMI(x, e2nn_ensembles, emulator_function_lists,
                                    x_scale_objs, y_scale_objs, transform_fns)[0]
            x_opt, f_opt, *_ = global_optimization(
                obj_fn, lb, ub, Ndim,
                n_scatter_init=1_000, n_local_opts=10,
                previous_local_xopt=np.array([]), n_scatter_gauss=n_scatter_gauss)
            x_opt = x_opt.reshape(1, -1)
            EFF_opt, c_idx = EMI(x_opt, e2nn_ensembles, emulator_function_lists,
                                 x_scale_objs, y_scale_objs, transform_fns)
            EFFs.append(float(EFF_opt[0]))
            break

        # Optimize acquisition function
        print("Beginning acquisition optimization")
        obj_fn = lambda x: -EMI(x, e2nn_ensembles, emulator_function_lists,
                                x_scale_objs, y_scale_objs, transform_fns)[0]

        x_opt, f_opt, *_ = global_optimization(
            obj_fn, lb, ub, Ndim,
            n_scatter_init=1_000, n_local_opts=10,
            previous_local_xopt=np.array([]), n_scatter_gauss=n_scatter_gauss)
        x_opt = x_opt.reshape(1, -1)

        EFF_opt, c_idx = EMI(x_opt, e2nn_ensembles, emulator_function_lists,
                             x_scale_objs, y_scale_objs, transform_fns)
        EFFs.append(float(EFF_opt[0]))

        # Plot acquisition (2D only)
        if Ndim == 2:
            EFF_plot = -obj_fn(X_test_raw)
            plot_acquisition_2d(X_test_raw, EFF_plot, x_opt, EFF_opt,
                                X_train_raw, folder_name, N_STEP, acquisition_fn_name)

        # Compute acquisition value for each constraint at optimal point
        eff_vals = np.zeros(N_constr)
        for c in range(N_constr):
            eff_val_c, _ = EMI(
                x_opt, [e2nn_ensembles[c]], [emulator_function_lists[c]],
                [x_scale_objs[c]], [y_scale_objs[c]], [transform_fns[c]])
            eff_vals[c] = eff_val_c[0]  # convert array to float

        # Select constraints to sample based on EFF ratio
        for c in range(N_constr):
            if eff_ratio * eff_vals[c] < EFF_opt:
                new_X[c] = np.zeros((0, Ndim))
            else:
                new_X[c] = x_opt

        print(f"  Sampling constraints: {[c for c in range(N_constr) if new_X[c].size > 0]} "
              f"(acquisition values: {[f'{v:.4f}' for v in eff_vals]})")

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

def run_all(experiments=EXPERIMENTS, algorithm_config=ALGORITHM_CONFIG,
            ensemble_settings=ENSEMBLE_SETTINGS):
    """Run all experiments specified in the configuration."""
    for problem_name in experiments["problems"]:
        for acquisition_fn_name in experiments["acquisition_functions"]:
            for problem_iter in experiments["problem_iters"]:
                print(f"\n{'='*60}")
                print(f"Running {acquisition_fn_name} on {problem_name}, iter {problem_iter}")
                print(f"{'='*60}\n")

                run_adaptive_sampling(problem_name, acquisition_fn_name, problem_iter,
                                      algorithm_config, ensemble_settings)

    print("\nProgram completed successfully")


if __name__ == "__main__":
    run_all()
