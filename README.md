# active-learning-emi

This code can be used to replicate the numerical examples in the 2026 SMO Journal paper: https://link-tbd

The main file for the Neural Network examples is main_e2nn_example.py. Select desired settings in the Configuration block (starting on line 46). Options include:
1. The desired example problem
2. The E2NN architecture
3. Which case number or numbers to run (the same case number shares the same initial design of experiments across E2NN and GPR examples).

The main file for the Gaussian Process Regression example is main_gpr_example.py. Select desired settings in the Configuration block (starting on line 15). Options include:
1. The desired example problem
2. Which acquisition function or functions to run
3. Which case number or numbers to run

