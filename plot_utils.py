"""
Utility functions for plotting acquisition functions, constraints, and history.
"""

import numpy as np
from numpy import ma
from matplotlib import pyplot as plt
import matplotlib as mpl
import matplotlib.tri as mtri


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
