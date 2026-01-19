import matplotlib.pyplot as plt
import numpy as np
import pickle
from compute_pareto_front import compute_pareto_front
from generate_benchmark_summary import generate_benchmark_summary
from find_threshold_crossing import find_threshold_crossing
from make_filename import make_filename

# Decide what to plot
#problem_iters = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]
problem_iters = [1,2]

inter_comparison = True

if inter_comparison:
    acquisition_function_names = {
        "GPR-EGRA": True,
        "GPR-EMI": True,
        "U": True,
        "straddle": True,
        "ranjan": True,
        "picheny": False,
        "entropy": False,
        "lv_h": False,
        "entropy_times_variance": False,
        "prob_misclass_times_sig": False,
        "chebyshev_pareto": True,
        "E2NN-EMI": False,
        "E2NN-EMI-1L": False,
        "E2NN-EMI-2L": True,
    }
else:
    acquisition_function_names = {
        "GPR-EGRA": True,
        "GPR-EMI": True,
        "U": False,
        "ranjan": False,
        "picheny": False,
        "entropy": False,
        "lv_h": False,
        "straddle": False,
        "entropy_times_variance": False,
        "prob_misclass_times_sig": False,
        "chebyshev_pareto": False,
        "E2NN-EMI": True,
        "E2NN-EMI-1L": True,
        "E2NN-EMI-2L": True,
    }


acquisition_function_names = [k for k, v in acquisition_function_names.items() if v]


# problem_iters = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,\
#                  21,22,23,24,25,26,27,28,29,30,31,32]
# acquisition_function_names = ["EGRA", "EMI", "EMRI", "EMI4", "EGRA4", "EMRI4"] #, "sEMI"] #  "sALT", "sEGRA", "sEMRI", "ALT"

# acquisition_function_names = ["EGRA", "sEGRA"] #  "sALT", "sEGRA", "sEMI", "sEMRI"
# acquisition_function_names = ["EMI", "sEMI"] #  "sALT", "sEGRA", "sEMI", "sEMRI"
# acquisition_function_names = ["EMRI", "sEMRI"] #  "sALT", "sEGRA", "sEMI", "sEMRI"
# acquisition_function_names = ["sEGRA", "sEMI", "sEMRI"] #  "sALT", "sEGRA", "sEMI", "sEMRI", "ALT"
# problem_iters = [1,2,3,4,5,6,7,8,9,10]
# problem_iters = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,\
#                  21,22,23,24,25,26,27,28,29,30,31,32]
# problem_iters = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]
# problem_iters = [1,2]


# Decide colors

RED = '#D7191C'
BLUE = '#2C7BB6'

colors = {
    "GPR-EGRA": "r",
    "GPR-EMI": "g",
    "U": "c",
    "ranjan": "tab:gray",
    "picheny": "tab:orange",
    "entropy":  "tab:gray",
    "lv_h": "tab:gray",
    "straddle": "k",
    "entropy_times_variance": "tab:gray",
    "prob_misclass_times_sig": "tab:gray",
    "chebyshev_pareto": "b",
    "E2NN-EMI": "darkviolet",
    "E2NN-EMI-1L": "c",
    "E2NN-EMI-2L": "tab:orange",
}

linestyles = {
    "GPR-EGRA": "-",
    "GPR-EMI": "-",
    "U": "-",
    "ranjan": "-",
    "picheny": "-",
    "entropy": "-",
    "lv_h": "-",
    "straddle": "-",
    "entropy_times_variance": "--",
    "prob_misclass_times_sig": ":",
    "chebyshev_pareto": "-",
    "E2NN-EMI": "-",
    "E2NN-EMI-1L": "-",
    "E2NN-EMI-2L": "-",
}


plot_names = {
    "GPR-EGRA": "GPR-EGRA",
    "GPR-EMI": "GPR-EMI",
    "U": "U",
    "ranjan": "ranjan",
    "picheny": "picheny",
    "entropy":  "entropy",
    "lv_h": "lv_h",
    "straddle": "straddle",
    "entropy_times_variance": "entropy_times_variance",
    "prob_misclass_times_sig": "prob_misclass_times_sig",
    "chebyshev_pareto": "Booth",
    "E2NN-EMI": "E2NN-EMI",
    "E2NN-EMI-1L": "E2NN-EMI-1L",
    "E2NN-EMI-2L": "E2NN-EMI-2L",
}

# Extract pickled results

iters_dict = {}
total_samples_dict = {}
mccs_dict = {}


for acquisition_function_name in acquisition_function_names:
    
    iters_list = []
    total_samples_list = []
    mccs_list = []

    for problem_iter in problem_iters:
        folder_name = f"{acquisition_function_name}_example_{problem_iter}"
        filename = f"{folder_name}/plotting_data_{acquisition_function_name}_iter_{problem_iter}.pkl"

        # during plotting
        with open(filename, "rb") as infile:
            #print(f"{type(infile)=}")
            #print(f"{infile=}")
            data = pickle.load(infile)
            #print(f"{type(data)=}")
            #print(f"{data=}")
        EFFs = data["EFFs"]
        iters = data["iters"]
        total_samples = data["total_samples"]
        Precisions = data["Precisions"]
        Recalls = data["Recalls"]
        F1_scores = data["F1_scores"]
        MCCs = data["MCCs"]

        iters_list.append(iters)
        total_samples_list.append(total_samples)
        mccs_list.append(MCCs)

    iters_dict[acquisition_function_name] = iters_list
    total_samples_dict[acquisition_function_name] = total_samples_list
    mccs_dict[acquisition_function_name] = mccs_list





############################################################################
""" Individual runs only """

plt.figure()

for acquisition_function_name in acquisition_function_names:

    iters_list = iters_dict[acquisition_function_name]
    total_samples_list = total_samples_dict[acquisition_function_name]
    mccs_list = mccs_dict[acquisition_function_name]

    color = colors[acquisition_function_name]
    linestyle = linestyles[acquisition_function_name]

    first_iter = True

    for problem_iter in problem_iters:

        plt.plot(total_samples_list[problem_iter-1], 
                 mccs_list[problem_iter-1], 
                 color=color, linestyle=linestyle,
                 linewidth=1, alpha=0.5, 
                 label=f"{acquisition_function_name}" if first_iter else None
        )
        first_iter = False

plt.xlabel("Total samples")
plt.ylabel("MCC")
plt.legend()

plt.savefig(make_filename(acquisition_function_names, "_all_runs.png"), dpi=300)
# plt.show()
plt.close()


############################################################################
""" Individual runs only (1-MCC, log scale) """

plt.figure()

for acquisition_function_name in acquisition_function_names:

    iters_list = iters_dict[acquisition_function_name]
    total_samples_list = total_samples_dict[acquisition_function_name]
    mccs_list = mccs_dict[acquisition_function_name]

    color = colors[acquisition_function_name]
    linestyle = linestyles[acquisition_function_name]

    first_iter = True

    for problem_iter in problem_iters:

        plt.plot(total_samples_list[problem_iter-1],
                 1 - np.array(mccs_list[problem_iter-1]),
                 color=color, linestyle=linestyle,
                 linewidth=1, alpha=0.5,
                 label=f"{acquisition_function_name}" if first_iter else None
        )
        first_iter = False

plt.xlabel("Total samples")
plt.ylabel("1 - MCC")
plt.yscale("log")
plt.legend()

plt.savefig(make_filename(acquisition_function_names, "_all_runs_1-MCC_log.png"), dpi=300)
# plt.show()
plt.close()


############################################################################
""" Individual runs and bounds """


def get_between_values(desired_idx, idx_vals, y_vals):
    """
    returns desired values at desired_idxs
    if the information doesn't exist in idx_vals, returns the y_vals value for the next smallest idx
    """
    y_desired = np.zeros(desired_idx.shape)
    for ii, d_idx in enumerate(desired_idx):
        for jj, idx in enumerate(idx_vals):
            if idx == d_idx:
                val = y_vals[jj]
                break
            elif idx>d_idx:
                break
            else: 
                val = y_vals[jj]
        y_desired[ii] = val
    return(y_desired)




plt.figure()

for acquisition_function_name in acquisition_function_names:

    iters_list = iters_dict[acquisition_function_name]
    total_samples_list = total_samples_dict[acquisition_function_name]
    mccs_list = mccs_dict[acquisition_function_name]

    color = colors[acquisition_function_name]
    linestyle = linestyles[acquisition_function_name]

    first_iter = True

    for problem_iter in problem_iters:

        plt.plot(total_samples_list[problem_iter-1], 
                 mccs_list[problem_iter-1], 
                 color=color, linestyle=linestyle,
                 linewidth=1, alpha=0.5, 
                 label=f"{acquisition_function_name}" if first_iter else None
        )
        first_iter = False


# Plot mean value
for acquisition_function_name in acquisition_function_names:

    iters_list = iters_dict[acquisition_function_name]
    total_samples_list = total_samples_dict[acquisition_function_name]
    mccs_list = mccs_dict[acquisition_function_name]

    color = colors[acquisition_function_name]
    linestyle = linestyles[acquisition_function_name]

    min_samp = np.max([np.min(total_samples) for total_samples in total_samples_list])
    max_samp = np.max([np.max(total_samples) for total_samples in total_samples_list])

    total_samples_plot = np.arange(min_samp, max_samp+1)
    mccs_plot = [get_between_values(total_samples_plot, total_samples, mccs) for total_samples, mccs in zip(total_samples_list, mccs_list)]
    print(f"{mccs_plot=}")
    mccs_mean = np.mean(np.vstack(mccs_plot), axis=0)
    mccs_std = np.std(np.vstack(mccs_plot), axis=0, ddof=1)
    print(f"{total_samples_plot=}")
    plt.plot(total_samples_plot, mccs_mean + mccs_std, 
             color=color, #marker="o", 
             linestyle=linestyle, 
             linewidth=3)#, label=f"{acquisition_function_name}")
    plt.plot(total_samples_plot, mccs_mean - mccs_std, 
             color=color, #marker="o", 
             linestyle=linestyle, 
             linewidth=3)#, label=f"{acquisition_function_name}")


plt.xlabel("Total samples")
plt.ylabel("MCC")
plt.legend()

plt.savefig(make_filename(acquisition_function_names, "_all_runs_w_bounds.png"), dpi=300)
# plt.show()
plt.close()


############################################################################
""" Individual runs and the average """

plt.figure()

# Plot individual values
for acquisition_function_name in acquisition_function_names:

    iters_list = iters_dict[acquisition_function_name]
    total_samples_list = total_samples_dict[acquisition_function_name]
    mccs_list = mccs_dict[acquisition_function_name]

    color = colors[acquisition_function_name]
    linestyle = linestyles[acquisition_function_name]

    first_iter = True

    for problem_iter in problem_iters:

        plt.plot(total_samples_list[problem_iter-1], 
                 mccs_list[problem_iter-1], 
                 color=color, linestyle=linestyle, 
                 linewidth=1, alpha=0.5, 
                 #label=f"{acquisition_function_name}" if first_iter else None
        )
        first_iter = False


# Plot mean value
for acquisition_function_name in acquisition_function_names:

    iters_list = iters_dict[acquisition_function_name]
    total_samples_list = total_samples_dict[acquisition_function_name]
    mccs_list = mccs_dict[acquisition_function_name]

    color = colors[acquisition_function_name]
    linestyle = linestyles[acquisition_function_name]

    min_samp = np.max([np.min(total_samples) for total_samples in total_samples_list])
    max_samp = np.max([np.max(total_samples) for total_samples in total_samples_list])

    total_samples_plot = np.arange(min_samp, max_samp+1)
    mccs_plot = [get_between_values(total_samples_plot, total_samples, mccs) for total_samples, mccs in zip(total_samples_list, mccs_list)]
    print(f"{mccs_plot=}")
    mccs_plot = np.mean(np.vstack(mccs_plot), axis=0)
    print(f"{mccs_plot=}")
    print(f"{total_samples_plot=}")
    plt.plot(total_samples_plot, mccs_plot, 
             color=color, marker="o", linestyle=linestyle, 
             linewidth=3, label=f"{acquisition_function_name}")


plt.xlabel("Total samples")
plt.ylabel("MCC")
plt.legend()

plt.savefig(make_filename(acquisition_function_names, "_all_runs_and_average.png"), dpi=300)
# plt.show()
plt.close()





############################################################################
""" Average only """



plt.figure()


# Plot mean value
for acquisition_function_name in acquisition_function_names:

    iters_list = iters_dict[acquisition_function_name]
    total_samples_list = total_samples_dict[acquisition_function_name]
    mccs_list = mccs_dict[acquisition_function_name]

    color = colors[acquisition_function_name]
    linestyle = linestyles[acquisition_function_name]

    min_samp = np.max([np.min(total_samples) for total_samples in total_samples_list])
    max_samp = np.max([np.max(total_samples) for total_samples in total_samples_list])

    total_samples_plot = np.arange(min_samp, max_samp+1)
    mccs_plot = [get_between_values(total_samples_plot, total_samples, mccs) for total_samples, mccs in zip(total_samples_list, mccs_list)]
    print(f"{mccs_plot=}")
    mccs_plot = np.mean(np.vstack(mccs_plot), axis=0)
    print(f"{mccs_plot=}")
    print(f"{total_samples_plot=}")
    plt.plot(total_samples_plot, mccs_plot, 
             color=color, 
             #marker="o", 
             linestyle=linestyle, 
             linewidth=5, label=f"{acquisition_function_name}")


plt.xlabel("Total samples")
plt.ylabel("MCC")
plt.legend()

plt.savefig(make_filename(acquisition_function_names, "_average.png"), dpi=300)
# plt.show()
plt.close()


############################################################################
""" Average only (1-MCC, log scale) """


plt.figure()


# Plot mean value
for acquisition_function_name in acquisition_function_names:

    iters_list = iters_dict[acquisition_function_name]
    total_samples_list = total_samples_dict[acquisition_function_name]
    mccs_list = mccs_dict[acquisition_function_name]

    color = colors[acquisition_function_name]
    linestyle = linestyles[acquisition_function_name]

    min_samp = np.max([np.min(total_samples) for total_samples in total_samples_list])
    max_samp = np.max([np.max(total_samples) for total_samples in total_samples_list])

    total_samples_plot = np.arange(min_samp, max_samp+1)
    mccs_plot = [get_between_values(total_samples_plot, total_samples, mccs) for total_samples, mccs in zip(total_samples_list, mccs_list)]
    mccs_plot = np.mean(np.vstack(mccs_plot), axis=0)
    plt.plot(total_samples_plot, 1 - mccs_plot,
             color=color,
             linestyle=linestyle,
             linewidth=1.5, label=f"{acquisition_function_name}")


plt.xlabel("Total samples")
plt.ylabel("1 - MCC")
plt.yscale("log")
plt.legend()

plt.savefig(make_filename(acquisition_function_names, "_average_1-MCC_log.png"), dpi=300)
# plt.show()
plt.close()


############################################################################
""" Iterations to reach MCC thresholds """

thresholds = [0.9, 0.99, 0.997]

for threshold in thresholds:
    # Compute crossing points for each acquisition function and run
    crossing_data = {}

    for acquisition_function_name in acquisition_function_names:
        total_samples_list = total_samples_dict[acquisition_function_name]
        mccs_list = mccs_dict[acquisition_function_name]

        crossings = []
        for total_samples, mccs in zip(total_samples_list, mccs_list):
            crossing = find_threshold_crossing(total_samples, mccs, threshold)
            crossings.append(crossing)

        crossing_data[acquisition_function_name] = np.array(crossings)

    # Create bar chart
    fig, ax = plt.subplots(figsize=(10, 6))

    x_positions = np.arange(len(acquisition_function_names))
    bar_width = 0.6

    means = []
    stds = []
    all_points = []

    for acq_name in acquisition_function_names:
        data = crossing_data[acq_name]
        valid_data = data[~np.isnan(data)]

        if len(valid_data) > 0:
            means.append(np.mean(valid_data))
            stds.append(np.std(valid_data, ddof=1) if len(valid_data) > 1 else 0)
        else:
            means.append(np.nan)
            stds.append(0)
        all_points.append(data)

    # Plot bars with error bars
    bar_colors = [colors[name] for name in acquisition_function_names]
    bars = ax.bar(x_positions, means, bar_width, yerr=stds, capsize=5,
                  color=bar_colors, alpha=0.7, edgecolor='black')

    # Overlay individual data points (shows outliers)
    for i, (acq_name, points) in enumerate(zip(acquisition_function_names, all_points)):
        valid_points = points[~np.isnan(points)]
        # Jitter x positions slightly for visibility
        jittered_x = np.full(len(valid_points), i) + np.random.uniform(-0.15, 0.15, len(valid_points))
        ax.scatter(jittered_x, valid_points, color='black', s=30, zorder=5, alpha=0.7)

        # Mark runs that never reached threshold
        n_failed = np.sum(np.isnan(points))
        if n_failed > 0:
            ax.annotate(f'({n_failed} failed)', (i, ax.get_ylim()[1] * 0.95),
                       ha='center', fontsize=8, color='red')

    ax.set_xlabel("Acquisition Function")
    ax.set_ylabel("Total samples to reach threshold")
    ax.set_title(f"Samples to reach MCC ≥ {threshold}")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(acquisition_function_names, rotation=45, ha='right')

    plt.tight_layout()
    plt.savefig(make_filename(acquisition_function_names, f"_threshold_{threshold}.png"), dpi=300)
    plt.close()


############################################################################
""" Generate benchmark summary text file """

generate_benchmark_summary(
    acquisition_function_names, problem_iters,
    total_samples_dict, mccs_dict,
    thresholds=[0.9, 0.99, 0.997]
)

