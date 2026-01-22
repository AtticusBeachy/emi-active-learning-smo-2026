import numpy as np
from main_e2nn_example import run_all


PROBLEM_LIST = ["aircraft_lift"] #["vehicle_side_impact"] #["rosenbrock_10d"] #["rosenbrock_2d"]  #["multimodal"] #["rosenbrock_20d"] #["ten_bar_truss"] #

ALGORITHM_CONFIG = {
    "n_scatter_gauss": 128,
    "max_steps": 100,
    "straddle_tolerance": 0.05,
    "steps_to_converge": 3,
    "mcc_stability_threshold": 0.99,  # MCC between consecutive iterations for stability
    "eff_ratio": 4.0,  # sample all constraints within this factor of best
}


#############################
# run 1
EXPERIMENTS1 = {
    "problems": PROBLEM_LIST,
    "acquisition_functions": ["E2NN-EMI-1L"],
    # "acquisition_functions": ["E2NN-EMI-2L"],
    # "acquisition_functions": ["E2NN-EMI"],
    "problem_iters": list(range(1, 6)),  #[1, 2],  #
}


# Ensemble architecture settings
N_COPY_ARCH = 2  # number of copies of each NN architecture
ENSEMBLE_SETTINGS1 = N_COPY_ARCH * [
    {"n_layers": 1, "activation": "fourier", "freq_factor": 1.0},
    {"n_layers": 1, "activation": "fourier", "freq_factor": 1.1},
    {"n_layers": 1, "activation": "fourier", "freq_factor": 1.2},
    {"n_layers": 1, "activation": "swish", "freq_factor": np.nan},
    {"n_layers": 1, "activation": "fourier", "freq_factor": 1.0},
    {"n_layers": 1, "activation": "fourier", "freq_factor": 1.1},
    {"n_layers": 1, "activation": "fourier", "freq_factor": 1.2},
    {"n_layers": 1, "activation": "swish", "freq_factor": np.nan},
]

#############################
# run 2

EXPERIMENTS2 = {
    "problems": PROBLEM_LIST,
    # "acquisition_functions": ["E2NN-EMI-1L"],
    "acquisition_functions": ["E2NN-EMI-2L"],
    # "acquisition_functions": ["E2NN-EMI"],
    # "problem_iters": [1, 2],
    "problem_iters": list(range(1, 6)),
}


# Ensemble architecture settings
N_COPY_ARCH = 2  # number of copies of each NN architecture
ENSEMBLE_SETTINGS2 = N_COPY_ARCH * [
    {"n_layers": 2, "activation": "fourier", "freq_factor": 1.0},
    {"n_layers": 2, "activation": "fourier", "freq_factor": 1.1},
    {"n_layers": 2, "activation": "fourier", "freq_factor": 1.2},
    {"n_layers": 2, "activation": "swish", "freq_factor": np.nan},
    {"n_layers": 2, "activation": "fourier", "freq_factor": 1.0},
    {"n_layers": 2, "activation": "fourier", "freq_factor": 1.1},
    {"n_layers": 2, "activation": "fourier", "freq_factor": 1.2},
    {"n_layers": 2, "activation": "swish", "freq_factor": np.nan},
]

#############################
# run 3

EXPERIMENTS3 = {
    "problems": PROBLEM_LIST,
    # "acquisition_functions": ["E2NN-EMI-1L"],
    # "acquisition_functions": ["E2NN-EMI-2L"],
    "acquisition_functions": ["E2NN-EMI"],
    "problem_iters": list(range(1, 6)),  #[1, 2],
}


# Ensemble architecture settings
N_COPY_ARCH = 2  # number of copies of each NN architecture
ENSEMBLE_SETTINGS3 = N_COPY_ARCH * [
    {"n_layers": 1, "activation": "fourier", "freq_factor": 1.0},
    {"n_layers": 1, "activation": "fourier", "freq_factor": 1.1},
    {"n_layers": 1, "activation": "fourier", "freq_factor": 1.2},
    {"n_layers": 1, "activation": "swish", "freq_factor": np.nan},
    {"n_layers": 2, "activation": "fourier", "freq_factor": 1.0},
    {"n_layers": 2, "activation": "fourier", "freq_factor": 1.1},
    {"n_layers": 2, "activation": "fourier", "freq_factor": 1.2},
    {"n_layers": 2, "activation": "swish", "freq_factor": np.nan},
]


# EXPERIMENTSs = [EXPERIMENTS1, EXPERIMENTS2, EXPERIMENTS3]
# ENSEMBLE_SETTINGSs = [
#     ENSEMBLE_SETTINGS1, ENSEMBLE_SETTINGS2, ENSEMBLE_SETTINGS3
# ]


EXPERIMENTSs = [EXPERIMENTS2]
ENSEMBLE_SETTINGSs = [ENSEMBLE_SETTINGS2]


for EXPERIMENTS, ENSEMBLE_SETTINGS in zip(EXPERIMENTSs,
                                          ENSEMBLE_SETTINGSs):
    run_all(EXPERIMENTS, ALGORITHM_CONFIG, ENSEMBLE_SETTINGS)

