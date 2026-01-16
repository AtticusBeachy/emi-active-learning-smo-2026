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
from gpr_acquisition_functions import EGRA, EMI, create_acquisition_fn
from gpr_metrics import nrmse, classification_metrics, compute_feasibility

rng = default_rng()

# Configure matplotlib
mpl.rc("axes", labelsize=14)
mpl.rc("xtick", labelsize=12)
mpl.rc("ytick", labelsize=12)


# =============================================================================
# Configuration
# =============================================================================

CONFIG = {
    "problem": "rosenbrock_2d",
    "acquisition_functions": ["GPR-EGRA", "GPR-EMI"],
    "problem_iters": list(range(1, 17)),
    "ratios": [np.inf, 4.0],
    "n_scatter_gauss": 128,
    "max_steps": 300,
    "steps_to_converge": 3,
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
    """Generate or load test points"""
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
# Model Training and Prediction
# =============================================================================

def train_models(Xs_train_raw, Ys_train_raw, N_constr):
    """Fit GPR models for each constraint."""
    GPR_models = [None] * N_constr
    x_stand_objs = [None] * N_constr

    for c in range(N_constr):
        if len(Ys_train_raw[c]) > 0:
            GPR_models[c], x_stand_objs[c] = fit_gpr(
                Xs_train_raw[c], Ys_train_raw[c])

    return GPR_models, x_stand_objs


def predict_all_constraints(x, GPR_models, x_stand_objs, transform_fns):
    """Get predictions for all constraints at points x."""
    N_constr = len(GPR_models)
    ys, sigs = [], []

    for c in range(N_constr):
        y_c, sig_c = predict_gpr_transform(
            GPR_models[c], x, x_stand_objs[c], transform_fns[c])
        ys.append(y_c.reshape(-1, 1))
        sigs.append(sig_c.reshape(-1, 1))

    return np.hstack(ys), np.hstack(sigs)


# =============================================================================
# Metrics Computation
# =============================================================================

def compute_all_metrics(GPR_models, x_stand_objs, transform_fns,
                        Xs_test_raw, Ys_test_raw, N_constr):
    """Compute classification metrics for feasibility prediction."""
    # Get predictions for each constraint
    Yc_preds = []
    for c in range(N_constr):
        Yc_pred, _ = predict_gpr_transform(
            GPR_models[c], Xs_test_raw[c], x_stand_objs[c])
        Yc_preds.append(Yc_pred)

    # Compute feasibility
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
                label="$\pm 2\sigma$ error bars", zorder=1)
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
        plt.savefig(f"{folder}/History {acq_name}{suffix}.png")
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
        plt.savefig(f"{folder}/History {name.rstrip('s')}.png")
        plt.close(fig)


# =============================================================================
# Main Adaptive Sampling Loop
# =============================================================================

def run_adaptive_sampling(problem_name, acquisition_fn_name, problem_iter, ratio, config):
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

    # Convergence tracking
    if acquisition_fn_name == "U":
        EFF_tol = -2
    elif "EGRA" in acquisition_fn_name:
        EFF_tol = 1e-5
    else:
        EFF_tol = 1e-6

    MAX_STEP = config.get("max_steps", 300)
    STEPS_TO_CONVERGE = config.get("steps_to_converge", 3)
    n_scatter_gauss = config.get("n_scatter_gauss", 128)

    N_STEP = 1
    converged_steps = 0

    # History storage
    EFFs, Precisions, Recalls, F1_scores, MCCs, total_samples = [], [], [], [], [], []

    # Select acquisition function wrapper
    if acquisition_fn_name == "GPR-EGRA" or acquisition_fn_name == "EGRA":
        EFF = EGRA
    elif acquisition_fn_name == "GPR-EMI" or acquisition_fn_name == "EMI":
        EFF = EMI
    else:
        raise ValueError(f"Unknown acquisition function: {acquisition_fn_name}")

    adaptive_sampling_converged = False

    while not adaptive_sampling_converged:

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

        # Compute metrics
        metrics, Yc_preds = compute_all_metrics(
            GPR_models, x_stand_objs, transform_fns,
            Xs_test_raw_list, Ys_test_raw, N_constr)

        Precisions.append(metrics["Precision"])
        Recalls.append(metrics["Recall"])
        F1_scores.append(metrics["F1"])
        MCCs.append(metrics["MCC"])

        Nsamps = [Ys_train_raw[c].size for c in range(N_constr)]
        total_samples.append(int(np.sum(Nsamps)))

        # Optimize acquisition function
        print("Beginning acquisition optimization")

        obj_fn = lambda x: -EFF(x, GPR_models, x_stand_objs, transform_fns)[0]

        x_opt, f_opt, *_ = global_optimization(
            obj_fn, lb, ub, Ndim,
            n_scatter_init=1_000, n_local_opts=10,
            previous_local_xopt=np.array([]), n_scatter_gauss=n_scatter_gauss)
        x_opt = x_opt.reshape(1, -1)

        EFF_opt, c_idx = EFF(x_opt, GPR_models, x_stand_objs, transform_fns)
        EFFs.append(float(EFF_opt[0]))

        # Compute per-constraint acquisition values
        eff_vals = np.zeros(N_constr)
        for c in range(N_constr):
            eff_vals[c], _ = EFF(x_opt, [GPR_models[c]], [x_stand_objs[c]],
                                 [transform_fns[c]])

        # Plot acquisition (2D only)
        if Ndim == 2:
            EFF_plot = -obj_fn(X_test_raw)
            plot_acquisition_2d(X_test_raw, EFF_plot, x_opt, EFF_opt,
                                X_train_raw, folder_name, N_STEP, acquisition_fn_name)

        # Save iteration data
        for c in range(N_constr):
            with open(f"{folder_name}/sample data step {N_STEP} constr{c}.txt", "w") as f:
                f.write(f"EFFs: {EFFs}\n")
                f.write(f"Precisions: {Precisions}\n")
                f.write(f"Recalls: {Recalls}\n")
                f.write(f"F1_scores: {F1_scores}\n")
                f.write(f"MCCs: {MCCs}\n")
                f.write(f"total_samples: {total_samples}\n")

        # Check convergence
        c_idx = int(c_idx[0])
        if acquisition_fn_name == "U":
            data_range = 1
        else:
            data_range = np.max(Ys_train_raw[c_idx]) - np.min(Ys_train_raw[c_idx])

        with open(f"{folder_name}/sample data step {N_STEP} constr{c}.txt", "a") as f:
            f.write(f"data_range: {data_range}\n")

        if EFF_opt < EFF_tol * data_range:
            converged_steps += 1
        else:
            converged_steps = 0

        if converged_steps >= STEPS_TO_CONVERGE or N_STEP >= MAX_STEP:
            adaptive_sampling_converged = True
        else:
            N_STEP += 1

        # Select new points for each constraint
        for c, eff_val in enumerate(eff_vals):
            c_data_range = np.max(Ys_train_raw[c]) - np.min(Ys_train_raw[c])
            if eff_val < EFF_tol * c_data_range or ratio * eff_val < EFF_opt:
                new_X[c] = np.array([])
            else:
                new_X[c] = x_opt

        # Plot constraints (2D only)
        if Ndim == 2:
            # Warm-start matplotlib spine removal
            fig = plt.figure()
            plt.close(fig)

            plot_constraints_2d(X_test_raw, test_plot_shape, Ys_test_raw, Yc_preds,
                                Xs_train_raw, new_X, lb, ub, folder_name, N_STEP, N_constr)

    # Save final results
    data = {
        "EFFs": np.array(EFFs),
        "iters": np.arange(1, len(EFFs) + 1),
        "total_samples": np.array(total_samples),
        "Precisions": np.array(Precisions),
        "Recalls": np.array(Recalls),
        "F1_scores": np.array(F1_scores),
        "MCCs": np.array(MCCs),
    }

    filename = f"plotting_data_{acquisition_fn_name}_iter_{problem_iter}.pkl"
    with open(filename, "wb") as f:
        pickle.dump(data, f)

    # Plot history
    plot_history(data, folder_name, acquisition_fn_name)

    return data


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    problem_iters = CONFIG["problem_iters"]
    acquisition_functions = CONFIG["acquisition_functions"]
    ratios = CONFIG["ratios"]
    problem_name = CONFIG["problem"]

    for problem_iter in problem_iters:
        for ratio, acquisition_fn_name in zip(ratios, acquisition_functions):
            print(f"\n{'='*60}")
            print(f"Running {acquisition_fn_name} on {problem_name}, iter {problem_iter}")
            print(f"{'='*60}\n")
            run_adaptive_sampling(problem_name, acquisition_fn_name, problem_iter, ratio, CONFIG)

    print("\nProgram completed successfully")
