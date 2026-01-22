"""
Utility functions for loading and generating training/test data.
"""

import numpy as np
import pickle
import os

from pyDOE3 import lhs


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
