################################################################################
################################################################################
"""                          (0) PRELIMINARY SETUP                           """
################################################################################
################################################################################

################################################################################
"""IMPORT PACKAGES"""
import numpy as np

from numpy.random import default_rng
rng = default_rng()

from scipy.stats import norm

from pyDOE3 import lhs, ff2n

import pickle
import os  # for making folders to put plots in

from fit_gpr import fit_gpr
from predict_gpr_transform import predict_gpr_transform
from global_optimization import global_optimization
from user_defined_test_functions import fun3d_simulation_lift_force

################################################################################
"""HANDLING FIGURES"""

# enable plotting
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.tri as mtri

# Improve figure appearence
import matplotlib as mpl
mpl.rc("axes", labelsize=14)
mpl.rc("xtick", labelsize=12)
mpl.rc("ytick", labelsize=12)


global global_parallel_acquisitions
global_parallel_acquisitions = 0

################################################################################
""" What to run """
problem_iters = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]
ratios = [4.0]  #[np.inf, 4.0]  #
acquisition_function_names = ["GPR-EGRA", "GPR-EMI"]


def run_egra_problem(acquisition_function_name, problem_iter, ratio):


    ################################################################################
    """Make folder for plots"""

    folder_name = f"{acquisition_function_name}_example_{problem_iter}"
    os.makedirs(folder_name, exist_ok=True)

    ################################################################################
    """GET FUNCTIONS"""

    # Ntest = 4000 #200 #10_000  #1000  # use fewer when plotting test error convergence
    n_scatter_gauss = 128  #32  #64  #256 #

    # # F = nonstationary_1d_hf
    # # # Fe = [nonstationary_1d_lf]
    # # # Fe = [uninformative_1d]
    # # lb = np.zeros([Ndim]) #0.0 # -2 + np.zeros([Ndim]) #np.array([-2, -2])
    # # ub = np.ones([Ndim]) #1.0 #  2 + np.zeros([Ndim]) #np.array([ 2,  2])
    # # 
    # # # Rosenbrock (nd)
    # # Ndim = 2 #1 #10 
    # # Nsamp = 8 #(Ndim+1)*(Ndim+2)//2 #20 #1000
    # # F = rosenbrock
    # # # Fe = [uninformative_nd_lf]
    # # lb = -2*np.ones([Ndim]) #0.0 # -2 + np.zeros([Ndim]) #np.array([-2, -2])
    # # ub = 2*np.ones([Ndim]) #1.0 #  2 + np.zeros([Ndim]) #np.array([ 2,  2])

    # Nemulator = len(Fe)

    # (1) 2D rosenbrock
    Ndim = 2 #1 #10 #3 #2 #3 #1 #2
    Nsamp = 8 #(Ndim+1)*(Ndim+2)//2 #8 #20 #3000 #2000 #1500 #1000 #500 #300 #200 #10*Ndim #6 #20 #8
    Fs = [constr_rosen_2d]
    lb = -2*np.ones([Ndim])
    ub = 2*np.ones([Ndim])
    N_constr = len(Fs)
    Ntest = 10_000
    HF_EXPENSIVE = False
    transform_fns = [lambda x: x for i in range(N_constr)]


    # # (2) multimodal system
    # Ndim = 2 #1 #10 #3 #2 #3 #1 #2
    # Nsamp = 8 #(Ndim+1)*(Ndim+2)//2 #8 #20 #3000 #2000 #1500 #1000 #500 #300 #200 #10*Ndim #6 #20 #8
    # Fs = [g1, g2, g3]
    # lb = np.array([-3., 0.])
    # ub = np.array([7., 10.])
    # N_constr = len(Fs)
    # Ntest = 10_000
    # HF_EXPENSIVE = False
    # transform_fns = [lambda x: x for i in range(N_constr)]


    # # (3) vehicle side impact
    # #Fs = [lambda x: vehicle_side_impact(x, idx) for idx in range(10)]
    # Fs = [constr1, constr2, constr3, constr4, constr5, constr6, constr7, constr8, constr9, constr10]
    # x_mu = np.array([0.5, 1.31, 0.5, 1.395, 0.875, 1.2, 0.4, 0.345, 0.192, 0.0, 0.0])
    # x_sig = np.array([0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.006, 0.006, 10.0, 10.0])
    # lb = x_mu - 5*x_sig
    # ub = x_mu + 5*x_sig
    # N_constr = len(Fs)
    # Ndim = 11
    # Nsamp = (Ndim+1)*(Ndim+2)//2 #8 #20  #1000 #
    # Ntest = 10_000
    # HF_EXPENSIVE = False
    # transform_fns = [lambda x: x for i in range(N_constr)]


    # # (4) D-dim Rosenbrock
    # Ndim = 10  #20  #1  #
    # Nsamp = (Ndim+1)*(Ndim+2)//2 #20 #1000
    # Fs = [rosenbrock]
    # # Fe = [uninformative_nd_lf]
    # lb = -2*np.ones([Ndim]) #0.0 # -2 + np.zeros([Ndim]) #np.array([-2, -2])
    # ub = 2*np.ones([Ndim]) #1.0 #  2 + np.zeros([Ndim]) #np.array([ 2,  2])
    # N_constr = len(Fs)
    # Ntest = 10_000
    # HF_EXPENSIVE = False
    # transform_fns = [lambda x: x for i in range(N_constr)]
    
    # # (5) Aircraft lift force
    # Ndim = 3
    # Nsamp = (Ndim+1)*(Ndim+2)//2
    # Ntest = 4000
    # subfolder2 = "GHV_34k_i_CGNS"  #"GHV_300k_i_CGNS"   #
    # out_name2  = "GHV_fgrid_coarse01"  #"GHV02_300k"   #

    # MINIMUM_LIFT = 1e4  #25e6  #N
    # lift_constr = lambda x: fun3d_simulation_lift_force(
    #     x, out_name2, subfolder2).flatten() - MINIMUM_LIFT
    # Fs = [lift_constr]
    # lb = np.zeros(Ndim)
    # ub = np.ones(Ndim)
    # N_constr = len(Fs)
    # HF_EXPENSIVE = True
    # transform_fns = [lambda x: x for i in range(N_constr)]


    # # (6) Ten bar truss problem
    # #Fs = [truss1, truss2, truss3, truss4, truss5, truss6, truss7, truss8,
    # #      truss9, truss10, truss11, truss12, truss13, truss14]
    # #MAX_ABS_VALS = 4*[2] + 10*[25]  # 4 displacement, 10 stress constraints

    # #Fs = [truss2, truss5, truss6, truss7, truss8,
    # #      truss9, truss10, truss11, truss12, truss13, truss14]
    # #MAX_ABS_VALS = 1*[4] + 10*[25]  # 1 displacement, 10 stress constraints

    # #Fs = [truss5, truss6, truss7, truss8, truss9, 
    # #      truss10, truss11, truss12, truss13, truss14]
    # #MAX_ABS_VALS = 10*[25]  # 10 stress constraints

    # Fs = [truss5, truss6, truss7, truss8]
    # MAX_ABS_VALS = 4*[25]  # 4 stress constraints

    # transform_fns = [lambda y: np.abs(y) - max_val for max_val in MAX_ABS_VALS]
    # Ndim = 10
    # lb = 0.1*np.ones([Ndim])
    # ub = 35*np.ones([Ndim])
    # N_constr = len(Fs)
    # Nsamp = (Ndim+1)*(Ndim+2)//2 #8 #20  #1000 #
    # Ntest = 10_000
    # HF_EXPENSIVE = False  #True  #
    # emulator_function_lists = N_constr*[[uninformative_nd_lf]]











    azim_2d = -120 #-150 #-60 # -60 (default) #
    elev_2d = 20 # 30 (default) #
    # ax.azim = -60
    # ax.dist = 10
    # ax.elev = 30

    ################################################################################
    """GET TRAINING DATA"""

    if Ndim == 1:
        X_train = np.linspace(0, 1, Nsamp)  #np.array([0, 0.5, 1]) # this should be 2D
        X_train = X_train.reshape(-1, 1)  # make 2D
    else:
        # X_train = lhs(Ndim, samples=Nsamp, criterion="maximin", iterations=1_000)#100_000)#20_000)#20)
        # outfile_name = f"x_train_{Nsamp}_pts_{Ndim}D.pkl"
        # with open(outfile_name, "wb") as outfile:
        #     pickle.dump(X_train, outfile)

        filename_train = f"x_train_{Nsamp}_pts_{Ndim}D_{problem_iter}.pkl" #f"x_train_{Nsamp}_pts_{Ndim}D.pkl" #
        try:
            # load X
            with open(filename_train, "rb") as infile:
                X_train = pickle.load(infile)
        except:
            # Get samples using LHS
            print("Generating training samples using LHS")
            X_train = lhs(Ndim, samples=Nsamp, criterion="maximin", iterations=1_000) 
            #100_000) #
            print("DOE of training points complete")

            # save X
            with open(filename_train, "wb") as outfile:
                pickle.dump(X_train, outfile)
            # END Get samples using LHS

    X_train_raw = (ub-lb)*X_train + lb
    # Y_train_raw = F(X_train_raw)
    # # reshape to 2D for scaling
    # Y_train_raw = Y_train_raw.reshape(-1, 1)



    ################################################################################
    """GET TEST DATA"""

    if Ndim == 1:
        X_test = np.linspace(0, 1, 201)
        X_test = X_test.reshape(-1, 1) # make 2D
        X_test_raw = (ub-lb)*X_test + lb
        # Y_test_raw = F(X_test_raw)

    elif Ndim == 2:
        X1_test_unscaled = np.linspace(lb[0], ub[0], 65)#33)#17)
        X2_test_unscaled = np.linspace(lb[1], ub[1], 65)#33)#17)
        (X1_test_unscaled, X2_test_unscaled) = np.meshgrid(X1_test_unscaled, X2_test_unscaled)

        test_plot_shape = X1_test_unscaled.shape

        X1_test_unscaled = np.reshape(X1_test_unscaled, (-1, 1)) # 2D column
        X2_test_unscaled = np.reshape(X2_test_unscaled, (-1, 1)) # 2D column

        X_test_raw = np.concatenate( ( X1_test_unscaled, X2_test_unscaled ), axis=1) # fuse
        X1_test_unscaled, X2_test_unscaled = X1_test_unscaled.flatten(), X2_test_unscaled.flatten() # 1D

        # Y_test_raw = F(X_test_raw)

    else:
        # X_test = lhs(Ndim, samples=Ntest, criterion="maximin", iterations=1000) #10_000)
        # X_test_raw = (ub-lb)*X_test + lb
        # Y_test_raw = F(X_test_raw)

        filename_test = f"X_test_E2NN_{Ntest}_{Ndim}D_samples"
        try:
            # load X test
            with open(filename_test, "rb") as infile:
                X_test = pickle.load(infile)
        except:
            # Get samples using LHS
            print("Generating test samples using LHS")
            X_test = lhs(Ndim, samples=Ntest, criterion="maximin", iterations=1000)#20000)#20)
            print("DOE of test points complete")

            # save X test
            with open(filename_test, "wb") as outfile:
                pickle.dump(X_test, outfile)
            # END Get samples using LHS
        X_test_raw = (ub-lb)*X_test + lb
        # Y_test_raw = F(X_test_raw)


    # if Ndim==1:
    #     # Make prediction with GPR model
    #     X_gpr = X_test_raw.copy()
    #     gpr_model, x_stand_obj = fit_gpr(X_train_raw, Y_train_raw)
    #     Y_gpr, Sig_gpr = predict_gpr(gpr_model, X_gpr, x_stand_obj)

    #     plt.figure()
    #     plt.plot(X_test_raw, Y_test_raw, "k-", linewidth=1.5, label="true")
    #     plt.scatter(X_train_raw, Y_train_raw, c="k", label="data")
    #     plt.plot(X_gpr, Y_gpr, "b-", linewidth=1.5, label="GPR prediction")
    #     plt.fill_between(
    #         X_gpr.flatten(), 
    #         Y_gpr-1.96*Sig_gpr, 
    #         Y_gpr+1.96*Sig_gpr, 
    #         alpha=0.5, 
    #         label="95% confidence prediction")
    #     plt.legend()
    #     plt.title("GPR model trained on data")
    #     plt.savefig("basic_gpr_example.png", dpi=300)
    #     plt.show()
    #     plt.close()



    ################################################################################
    ################################################################################
    """                           DO EGRA OPTIMIZATION                           """
    ################################################################################
    ################################################################################


    Xs_train_raw = N_constr*[np.zeros([0, Ndim])]
    Ys_train_raw = N_constr*[np.array([])]

    Xs_test_raw = N_constr*[X_test_raw]

    if not HF_EXPENSIVE:
        Ys_test_raw = [Fs[ii](Xs_test_raw[ii]) for ii in range(N_constr)]
        Ys_test_raw = [transform_fns[ii](Ys_test_raw[ii]) for ii in range(N_constr)]
    else:
        filename_test = f"Y_test_E2NN_{Ntest}_{Ndim}D_samples"
        try:
            # load values
            with open(filename_test, "rb") as infile:
                Ys_test_raw = pickle.load(infile)
                Ys_test_raw = [val.flatten() for val in Ys_test_raw]
        except:
            Ys_test_raw = [Fs[ii](Xs_test_raw[ii]) for ii in range(N_constr)]
            # save Y test
            with open(filename_test, "wb") as outfile:
                pickle.dump(Ys_test_raw, outfile)

    # EMI is 2e-6. I think EGRA is 1e-5. The Alt method may have been 1e-7 (using 1e-5 instead for examples 7+)
    if acquisition_function_name=="U":
        EFF_tol = -2
    elif "EGRA" in acquisition_function_name:
        EFF_tol = 1e-5  #1e-2  #
    else:
        EFF_tol = 1e-6  #1e-3  # This depends on the data scale
    N_STEP = 1
    MAX_STEP = 300 #np.inf
    STEPS_TO_CONVERGE = 3 #1 #
    converged_steps = 0

    new_X = N_constr*[X_train_raw]


    GPR_models = N_constr*[None]
    x_stand_objs = N_constr*[None]



    EFFs = []
    NRMSEs = []
    SumLogLikelihoods = []
    Precisions = [] # TP/(TP+FP)
    Recalls = [] # TP/(TP+FN)
    F1_scores = [] # 2*P*R/(P+R)
    MCCs = []
    total_samples = []
    # min_idx = np.argmin(Y_train_raw)
    # Yopts = [np.min(Y_train_raw)]
    # Xopts = [X_train_raw[min_idx,:]]

    adaptive_sampling_converged = False

    while not adaptive_sampling_converged:

        # for each constraint
        for c in range(N_constr):
            # evaluate new point(s) for constraint
            if new_X[c].size: # if array of new points not empty
                new_Yc = Fs[c](new_X[c])
                Xs_train_raw[c] = np.vstack([Xs_train_raw[c], new_X[c]])
                Ys_train_raw[c] = np.hstack([Ys_train_raw[c], new_Yc])
                # new_X[c] = np.array([]) # replace with empty array

                # build meta-model for constraint
                GPR_models[c], x_stand_objs[c] = fit_gpr(Xs_train_raw[c], Ys_train_raw[c])
                #Y_gpr, Sig_gpr = predict_gpr(GPR_models[c], X_pred, x_stand_objs[c])

        
        # plot actual vs predicted for each constraint
        for c in range(N_constr):
            
            Y_gpr_test, Sig_gpr_test = predict_gpr_transform(
                GPR_models[c], Xs_test_raw[c], x_stand_objs[c],
                transform_fns[c]
            )
            Y_test_raw = Ys_test_raw[c]
            gpr_test_nrmse = NRMSE(Y_gpr_test, Y_test_raw)
            # gpr_test_sum_log_likelihood = sum_log_likelihood_norm(Y_test_raw, Y_gpr_test, Sig_gpr_test)

            yerr=2*Sig_gpr_test
            fig = plt.figure(figsize=(6.4, 4.8))
            ax = fig.add_subplot(111)
            ax.errorbar(Y_test_raw.flatten(), Y_gpr_test.flatten(), yerr=yerr.flatten(), fmt = "none", color = "g", marker=None, capsize = 4, elinewidth=0.5, alpha = 0.2, label="$\pm\sigma$ error bars", zorder=1) #capthick= , elinewidth=
            ax.scatter(Y_test_raw, Y_gpr_test, c="b", marker=".", label="test predictions", zorder=2)
            ax.plot(Y_test_raw, Y_test_raw, "k-", linewidth=1, label = "true", zorder=3)
            ax.set_title(f"GPR fit (Test NRMSE={gpr_test_nrmse})")
            ax.set_xlabel("Actual", fontsize=18)
            ax.set_ylabel("Predicted", fontsize=18)
            ax.legend(loc="lower right")
            plt.savefig(f"{folder_name}/Actual vs Predicted GPR for constraint {c} (step {N_STEP}).png", dpi=300)
            # plt.show()
            plt.close(fig)

        # GET OTHER ERROR METRICS

        # get predictions
        Yc_preds = N_constr*[None]
        for c in range(N_constr):
            Yc_pred, __ = predict_gpr_transform(GPR_models[c], Xs_test_raw[c], x_stand_objs[c])
            Yc_preds[c] = Yc_pred
        # 
        


        print("Ys_test_raw[0].shape: ", Ys_test_raw[0].shape)
        print("Yc_preds[0].shape: ", Yc_preds[0].shape)

        Ys_true = np.vstack(Ys_test_raw)
        Ys_feasible_true = Ys_true<=0
        Ys_feasible_true = np.all(Ys_feasible_true, axis=0)

        Ys_pred = np.vstack(Yc_preds)
        Ys_feasible_pred = Ys_pred<=0
        Ys_feasible_pred = np.all(Ys_feasible_pred, axis=0)

        TP = np.sum(Ys_feasible_true & Ys_feasible_pred)
        FP = np.sum(~Ys_feasible_true & Ys_feasible_pred)
        FN = np.sum(Ys_feasible_true & ~Ys_feasible_pred)
        TN = np.sum(~Ys_feasible_true & ~Ys_feasible_pred)
        
        Precision = TP/(TP+FP)
        Recall = TP/(TP+FN)
        # Calculate F1 score
        if not TP: # avoid NaN from division by 0
            F1_score = 0.0
            Precision = 0.0
            Recall = 0.0
        else:
            F1_score = 2*Precision*Recall/(Precision+Recall)
        # Calculate MCC
        if (TP+FP)*(TP+FN)*(TN+FP)*(TN+FN) == 0:
            MCC = 0.0
        else:
            MCC = (TP*TN - FP*FN)/((TP+FP)*(TP+FN)*(TN+FP)*(TN+FN))**0.5

        Precisions.append(Precision) # TP/(TP+FP)
        Recalls.append(Recall) # TP/(TP+FN)
        F1_scores.append(F1_score) # 2*P*R/(P+R)
        MCCs.append(MCC)
        
        Nsamp = [Ys_train_raw[c].size for c in range(N_constr)]
        net_samp = int(np.sum(Nsamp))
        total_samples.append(net_samp)

        ################################################################################
        """ ACQUISITION TO GET NEW SAMPLE for each constraint """

        print("Beginning acquisition optimization")

        # EFF ACQUISITION
        if acquisition_function_name == "GPR-EGRA":
            EFF = EGRA
        elif acquisition_function_name == "GPR-EMI":
            EFF = EMI
        # elif acquisition_function_name == "EMI":
        #     EFF = EMI
        # elif acquisition_function_name == "EMI4":
        #     EFF = EMI
        # elif acquisition_function_name == "EMRI":
        #     EFF = EMRI
        # elif acquisition_function_name == "EMRI4":
        #     EFF = EMRI
        # elif acquisition_function_name == "U":
        #     EFF = NU
        else:
            raise ValueError(f"Unknown acquisition function name: {acquisition_function_name}")

        obj_fn = lambda x : -EFF(
            x, GPR_models, x_stand_objs, transform_fns)[0]

        x_opt, f_opt, *__ = global_optimization(obj_fn, lb, ub, Ndim, n_scatter_init = 1_000,  n_local_opts = 10, previous_local_xopt = np.array([]), n_scatter_gauss = n_scatter_gauss)
        x_opt = x_opt.reshape(1, -1) # make x_new 2D

        EFF_opt, c_idx = EFF(
            x_opt, GPR_models, x_stand_objs, transform_fns
        )
        EFFs.append(float(EFF_opt[0])) # sometimes EFF_opt is a numpy array, sometimes it is a float
        # (probably caused issues with other optimizer, might want to fix underlying issue)
        # (probably an issue of dimensionality)


        eff_vals = np.zeros(N_constr)
        for c in range(N_constr):
            eff_vals[c], __ = EFF(
                x_opt, [GPR_models[c]], [x_stand_objs[c]], 
                [transform_fns[c]]
            )

        

        # # EI ACQUISITION (REQUIRES SINGLE GPR_MODEL)
        # obj_fn = lambda x: - EI_acquisition(x, GPR_MODEL, x_stand_obj)
        # x_opt, f_opt, *__ = global_optimization(obj_fn, lb, ub, Ndim, n_scatter_init = 1_000,  n_local_opts = 10, previous_local_xopt = np.array([]), n_scatter_gauss = n_scatter_gauss)


        # # UNCERTAINTY ACQUISITION (CAN SAMPLE MULTIPLE)
        # def get_uncertainty(X_unscaled, GPR_MODEL, x_stand_obj):
        #     __, Sig_gpr_test = predict_gpr(GPR_MODEL, X_unscaled, x_stand_obj)
        #     return(Sig_gpr_test)
        # obj_fn = lambda x : -get_uncertainty(x, GPR_MODEL, x_stand_obj)
        # 
        # x_opts = np.zeros(N_constr)
        # f_opts = np.zeros(N_constr)
        # for c in range(N_constr):
        #     x_opts[c], f_opts[c], *__ = global_optimization(obj_fn, lb, ub, Ndim, n_scatter_init = 1_000,  n_local_opts = 10, previous_local_xopt = np.array([]), n_scatter_gauss = n_scatter_gauss)
        # opt_idx = np.argmin(f_opts)
        # x_opt = x_opts[opt_idx]
        # f_opt = f_opts[opt_idx]


        # # NEED CHANGES BECAUSE 3 DIFFERENT NRMSES AND SUMLOGLIKELIHOODS
        # NRMSEs.append(gpr_test_nrmse)
        # # np array when 1D, scalar otherwise
        # SumLogLikelihoods.append(float(gpr_test_sum_log_likelihood))

        ################################################################################
        """ PLOTTING ACQUISITION """

        # 2d plots
        if Ndim == 2:

            X_plot = X_test_raw
            EFF_plot = -obj_fn(X_plot)

            def fix_legend_crash(surf):
                # Fixes a bug where the legend tries to call the surface color and crashes
                surf._facecolors2d=surf._facecolor3d
                surf._edgecolors2d=surf._edgecolor3d
                return(surf)

            X1_test_unscaled = X_test_raw[:,0]#.flatten()
            X2_test_unscaled = X_test_raw[:,1]#.flatten()
            tri = mtri.Triangulation(X1_test_unscaled, X2_test_unscaled)

            # plot acquisition
            fig = plt.figure(figsize=(6.4, 4.8))
            ax = fig.add_subplot(111, projection="3d")
            ax.grid(False)
            surf = ax.plot_trisurf(X1_test_unscaled, X2_test_unscaled, EFF_plot, \
                            triangles=tri.triangles, color="k", alpha = 0.5, linewidth=0.2, label = f"{acquisition_function_name}")
            surf = fix_legend_crash(surf)

            ax.scatter(x_opt[:,0], x_opt[:,1], EFF_opt, c="r", marker="o", label="optimum")
            # ax.scatter(X_EFF_opts[:,0], X_EFF_opts[:,1], EFF_local_opts, c="g", marker="x", label="opts final")
            ax.scatter(X_train_raw[:,0], X_train_raw[:,1], np.zeros(np.shape(X_train_raw[:,0])), c="gray", marker="o", label="data locations")

            ax.set_title(f"Expected Improvement (step {N_STEP})")
            ax.set_xlabel("$x_1$")
            ax.set_ylabel("$x_2$")
            ax.set_zlabel(f"{acquisition_function_name}")
            ax.legend(loc="upper right")
            # ax.azim = azim_2d
            # ax.elev = elev_2d

            ax.xaxis.pane.fill = False
            ax.yaxis.pane.fill = False
            ax.zaxis.pane.fill = False
            ax.xaxis.pane.set_edgecolor("w")
            ax.yaxis.pane.set_edgecolor("w")
            ax.zaxis.pane.set_edgecolor("w")

            plt.savefig(f"{folder_name}/Acquisition ({N_STEP} steps).png", dpi=300)
            # plt.show()
            plt.close(fig)


        # SAVE DATA
        for c in range(N_constr):
            doc1 = open(f"{folder_name}/sample data step {N_STEP} constr{c}.txt","w")
            # doc1.write(f"Xs_train_raw[c]: {Xs_train_raw[c]}\n")
            # doc1.write(f"Ys_train_raw[c]: {Ys_train_raw[c]}\n")
            doc1.write(f"EFFs: {EFFs}\n")
            doc1.write(f"Precisions: {Precisions}\n")
            doc1.write(f"Recalls: {Recalls}\n")
            doc1.write(f"F1_scores: {F1_scores}\n")
            doc1.write(f"MCCs: {MCCs}\n")
            doc1.write(f"total_samples: {total_samples}\n")
            # doc1.write("Yopts: "+str(Yopts)+"\n")
            # doc1.write("NRMSEs: "+str(NRMSEs)+"\n")
            # doc1.write("SumLogLikelihoods: "+str(SumLogLikelihoods)+"\n")
            doc1.close()


        ################################################################################
        """ ADD NEW SAMPLE UNLESS CONVERGED"""
        c_idx = int(c_idx[0])  # was numpy array
        if acquisition_function_name=="U":
            data_range = 1
        else:
            data_range = np.max(Ys_train_raw[c_idx])-np.min(Ys_train_raw[c_idx])

        doc1 = open(f"{folder_name}/sample data step {N_STEP} constr{c}.txt","a")
        doc1.write(f"data_range: {data_range}\n")
        doc1.close()

        # Check tolerance
        if EFF_opt < EFF_tol*data_range:
            converged_steps += 1
        else:
            converged_steps = 0

        # Check convergence
        if converged_steps >= STEPS_TO_CONVERGE or N_STEP >= MAX_STEP:
            adaptive_sampling_converged = True
        else:
            N_STEP += 1

        # Select new evaluations
        for c, eff_val in enumerate(eff_vals):
            data_range = np.max(Ys_train_raw[c])-np.min(Ys_train_raw[c])
            if eff_val < EFF_tol*data_range or ratio*eff_val<EFF_opt:   #(second part removed for U)
                new_X[c] = np.array([])
            else:
                new_X[c] = x_opt

            # y_new = F(x_new)
            # X_train_raw = np.vstack([X_train_raw, x_new])
            # Y_train_raw = np.vstack([Y_train_raw, y_new])

            # min_idx = np.argmin(Y_train_raw)
            # Yopts.append(np.min(Y_train_raw))
            # Xopts.append(X_train_raw[min_idx,:])


        # plot constraints and new points

        # The first time spines are removed it doesn't work. Call to "warm-start"
        fig = plt.figure()
        
        plt.close(fig)

        if Ndim == 2:
            from numpy import ma

            X_plot1 = X_test_raw[:,0].reshape(test_plot_shape)
            X_plot2 = X_test_raw[:,1].reshape(test_plot_shape)

            Yc_preds = N_constr*[None]
            for c in range(N_constr):
                Yc_pred, __ = predict_gpr_transform(GPR_models[c], Xs_test_raw[c], x_stand_objs[c])
                Yc_pred = Yc_pred.reshape(test_plot_shape)
                Yc_preds[c] = Yc_pred

            plt.rcParams["axes.spines.right"] = False
            plt.rcParams["axes.spines.top"] = False
            # plt.rcParams["axes.spines.left"] = False
            # plt.rcParams["axes.spines.bottom"] = False

            fig = plt.figure()#figsize=(6.4, 4.8))
            
            # plt.axis("equal")
            plt.axis("square")

            pad = 0.2
            plt.xlim([lb[0]-pad, ub[0]+pad])
            plt.ylim([lb[1]-pad, ub[1]+pad])
            
            # plt.axis("off")

            # plt.grid(False)
            colors = ["r", "b", "g"]
            markers = [mpl.markers.MarkerStyle("o", fillstyle="none"),"x","+"] #["1","2","3"] #["x","+","."] #["o", "+", "x"] #["o","P","X"] #


            # shade predicted infeasible
            shader = np.zeros(test_plot_shape)
            for Yc_pred in Yc_preds:
                Gshade = ma.masked_where(Yc_pred<0, shader)
                plt.contourf(X_plot1, X_plot2, Gshade, alpha=0.5, colors="gray")

            # true contour (black) 
            for Y_test_raw in Ys_test_raw:
                plt.contour(X_plot1, X_plot2, Y_test_raw.reshape(test_plot_shape), [0], linewidths=2, colors="k")

            # predicted constraints (color)
            for c, Yc_pred in enumerate(Yc_preds):
                plt.contour(X_plot1, X_plot2, Yc_pred, [0], linewidths=2, colors=colors[c])

            # current and acquisition points
            for c in range(N_constr):

                plt.scatter(Xs_train_raw[c][:,0], Xs_train_raw[c][:,1], c="k", marker=markers[c])#, label="data locations") #
                
                if len(new_X[c]):
                    plt.scatter(new_X[c][:,0], new_X[c][:,1], c=colors[c], marker=markers[c], zorder=100+c)#, label="new") #


            # plt.title(f"Constraint contours (step {N_STEP})")
            plt.xlabel("$x_1$")
            plt.ylabel("$x_2$")
            # plt.legend(loc="upper right")
            plt.savefig(f"{folder_name}/Constraint plottings (step {N_STEP}).png", dpi=300, bbox_inches="tight")
            plt.close(fig)

            plt.rcParams["axes.spines.right"] = True
            plt.rcParams["axes.spines.top"] = True





    ################################################################################
    """ PLOT OPTIMIZATION RESULTS"""

    # Xopts = np.array(Xopts)
    # Yopts = np.array(Yopts)
    EFFs = np.array(EFFs)
    Niters = len(EFFs)
    iters = np.array(range(1, Niters+1))

    Precisions = np.array(Precisions)
    Recalls = np.array(Recalls)
    F1_scores = np.array(F1_scores)
    MCCs = np.array(MCCs)
    total_samples = np.array(total_samples)

    filename = f"plotting_data_{acquisition_function_name}_iter_{problem_iter}.pkl"

    data = {"EFFs": EFFs,
            "iters": iters,
            "total_samples": total_samples,
            "Precisions": Precisions,
            "Recalls": Recalls,
            "F1_scores": F1_scores,
            "MCCs": MCCs,
    }
    with open(filename, "wb") as outfile:
        pickle.dump(data, outfile)

    # # Optimal xs
    # fig1 = plt.figure(figsize=(6.4, 4.8))
    # ax = fig1.add_subplot(111)
    # for ii in range(Ndim):
    #     ax.plot(iters, Xopts[:,ii], "-", label = "Opt $X_"+str(ii)+"$", linewidth=2)
    # ax.set_title("X history")
    # ax.set_xlabel("iteration")
    # ax.set_ylabel("Optimums")
    # ax.legend(loc="upper left")
    # plt.savefig("History X.png", dpi=300)
    # plt.draw()


    # # Optimal ys
    # fig2 = plt.figure(figsize=(6.4, 4.8))
    # ax = fig2.add_subplot(111)
    # ax.plot(iters, Yopts, "k.-", label = "Yopt", linewidth=2)
    # ax.set_title("Y history")
    # ax.set_xlabel("iteration")
    # ax.set_ylabel("Optimums")
    # ax.legend(loc="upper right")
    # plt.savefig("History Y.png")
    # plt.draw()


    # # Optimal ys log
    # if np.all(Yopts>0):
    #     fig3 = plt.figure(figsize=(6.4, 4.8))
    #     ax = fig3.add_subplot(111)
    #     ax.plot(iters, Yopts, "k.-", label = "Yopt", linewidth=2)
    #     ax.set_title("Y history")
    #     ax.set_xlabel("iteration")
    #     ax.set_ylabel("Optimums")
    #     ax.legend(loc="upper right")
    #     plt.yscale("log")
    #     plt.savefig("History Y log.png")
    #     plt.draw()



    # EFF
    fig = plt.figure(figsize=(6.4, 4.8))
    ax = fig.add_subplot(111)
    ax.plot(iters, EFFs, "r.-", label = f"{acquisition_function_name}", linewidth=2)
    ax.set_title(f"{acquisition_function_name} history")
    ax.set_xlabel("iteration")
    ax.set_ylabel(f"{acquisition_function_name}")
    ax.legend(loc="upper right")
    plt.savefig(f"{folder_name}/History {acquisition_function_name}.png")
    plt.close(fig)


    # EFF log
    fig = plt.figure(figsize=(6.4, 4.8))
    ax = fig.add_subplot(111)
    ax.plot(iters, EFFs, "r.-", label = f"{acquisition_function_name}", linewidth=2)
    ax.set_title(f"{acquisition_function_name} history")
    ax.set_xlabel("iteration")
    ax.set_ylabel(f"{acquisition_function_name}")
    ax.legend(loc="upper right")
    plt.yscale("log")
    plt.savefig(f"{folder_name}/History {acquisition_function_name} log.png")
    plt.close(fig)



    # Precision
    fig = plt.figure(figsize=(6.4, 4.8))
    ax = fig.add_subplot(111)
    ax.plot(total_samples, Precisions, "r.-", label = "Precision", linewidth=2)
    ax.set_title("Precision history")
    ax.set_xlabel("constraint evaluations")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower right")
    plt.savefig(f"{folder_name}/History Precision.png")
    plt.close(fig)

    # Recall
    fig = plt.figure(figsize=(6.4, 4.8))
    ax = fig.add_subplot(111)
    ax.plot(total_samples, Recalls, "g.-", label = "Recall", linewidth=2)
    ax.set_title("Recall history")
    ax.set_xlabel("constraint evaluations")
    ax.set_ylabel("Recall")
    ax.legend(loc="lower right")
    plt.savefig(f"{folder_name}/History Recall.png")
    plt.close(fig)

    # F1 score
    fig = plt.figure(figsize=(6.4, 4.8))
    ax = fig.add_subplot(111)
    ax.plot(total_samples, F1_scores, "k.-", label = "F1 score", linewidth=2)
    ax.set_title("F1 score history")
    ax.set_xlabel("constraint evaluations")
    ax.set_ylabel("F1 score")
    ax.legend(loc="lower right")
    plt.savefig(f"{folder_name}/History F1 score.png")
    plt.close(fig)

    # Matthews Correlation Coefficient (MCC)
    fig = plt.figure(figsize=(6.4, 4.8))
    ax = fig.add_subplot(111)
    ax.plot(total_samples, MCCs, "k.-", label = "MCC", linewidth=2)
    ax.set_title("MCC history")
    ax.set_xlabel("constraint evaluations")
    ax.set_ylabel("MCC")
    ax.legend(loc="lower right")
    plt.savefig(f"{folder_name}/History MCC.png")
    plt.close(fig)


    # # NRMSE
    # fig6 = plt.figure(figsize=(6.4, 4.8))
    # ax = fig6.add_subplot(111)
    # ax.plot(iters, NRMSEs, "g.-", label = "NRMSE", linewidth=2)
    # ax.set_title("NRMSE history")
    # ax.set_xlabel("iteration")
    # ax.set_ylabel("NRMSE")
    # ax.legend(loc="upper right")
    # plt.savefig("History NRMSE.png")
    # plt.draw()


    # # NRMSE log
    # fig7 = plt.figure(figsize=(6.4, 4.8))
    # ax = fig7.add_subplot(111)
    # ax.plot(iters, NRMSEs, "g.-", label = "NRMSE", linewidth=2)
    # ax.set_title("NRMSE history")
    # ax.set_xlabel("iteration")
    # ax.set_ylabel("NRMSE")
    # ax.legend(loc="upper right")
    # plt.yscale("log")
    # plt.savefig("History NRMSE log.png")
    # plt.draw()

    return(None)



################################################################################
"""GAUSSIAN PROCESS MODELS"""

def EGRA(x, GPR_models, x_stand_objs, transform_fns):
    """ Original Bichon activation function """
    ys = [] #np.zeros(len(GPR_models))
    sigs = [] #np.zeros(len(GPR_models))
    for c, (GPR_model, x_stand_obj, transform_fn) in enumerate(
            zip(GPR_models, x_stand_objs, transform_fns)
        ):
        y_c, sig_c = predict_gpr_transform(
            GPR_model, x, x_stand_obj, transform_fn)
        y_c = y_c.reshape(-1, 1)
        sig_c = sig_c.reshape(-1, 1)
        ys.append(y_c)
        sigs.append(sig_c)
  
    ys = np.hstack(ys)
    sigs = np.hstack(sigs)
  
    c_idx = np.argmax(ys, axis=1)
    pt_idx = np.arange(ys.shape[0])
    mu = ys[pt_idx,c_idx]
    sig = sigs[pt_idx,c_idx]

    eps = np.finfo("float64").eps
    alpha = 2
    zbar = 0
    zp =  alpha*sig
    zm = -alpha*sig

    u1 = -mu/(sig+eps)
    u2 = (zp-mu)/(sig+eps)
    u3 = (zm-mu)/(sig+eps)

    CLS = mu*(2*norm.cdf(u1)-norm.cdf(u2)-norm.cdf(u3)) - sig*(2*norm.pdf(u1) - norm.pdf(u2)-norm.pdf(u3)) + alpha*sig*(norm.cdf(u2)-norm.cdf(u3))
  
    return(CLS, c_idx)


def NU2(x, GPR_models, x_stand_objs, transform_fns):
    """ Negative of U-function squared """
    ys = [] #np.zeros(len(GPR_models))
    sigs = [] #np.zeros(len(GPR_models))
    for c, (GPR_model, x_stand_obj, transform_fn) in enumerate(
            zip(GPR_models, x_stand_objs, transform_fns)):
        y_c, sig_c = predict_gpr_transform(
            GPR_model, x, x_stand_obj, transform_fn)
        y_c = y_c.reshape(-1, 1)
        sig_c = sig_c.reshape(-1, 1)
        ys.append(y_c)
        sigs.append(sig_c)
  
    ys = np.hstack(ys)
    sigs = np.hstack(sigs)
  
    c_idx = np.argmax(ys, axis=1)
    pt_idx = np.arange(ys.shape[0])
    mu = ys[pt_idx,c_idx]
    sig = sigs[pt_idx,c_idx]

    eps = np.finfo("float64").eps
    U = np.abs(mu)/(sig+eps)
  
    return(-U**2, c_idx)




def EMI(x, GPR_models, x_stand_objs, transform_fns):
    """Expected Magnitude of Incorrectness (EMI)"""
    eps = np.finfo("float64").eps

    ys = [] #np.zeros(len(GPR_models))
    sigs = [] #np.zeros(len(GPR_models))
    for c, (GPR_model, x_stand_obj, transform_fns) in enumerate(
            zip(GPR_models, x_stand_objs, transform_fn)):
        y_c, sig_c = predict_gpr_transform(
            GPR_model, x, x_stand_obj, transform_fn)
        y_c = y_c.reshape(-1, 1)
        sig_c = sig_c.reshape(-1, 1)
        ys.append(y_c)
        sigs.append(sig_c+eps)
  
    ys = np.hstack(ys)
    sigs = np.hstack(sigs)
  
    # choose index with highest probability of failure (not closest to failure)
    c_idx = np.argmax(ys/sigs, axis=1)
    pt_idx = np.arange(ys.shape[0])
    mu = ys[pt_idx,c_idx]
    sig = sigs[pt_idx,c_idx]
  
    # calculate EMI
    emi = -np.abs(mu)*norm.cdf(-np.abs(mu/sig))+sig*norm.pdf(mu/sig)
    return(emi, c_idx)


def EMI(mu, sig):
    emi = -np.abs(mu)*norm.cdf(-np.abs(mu/sig))+sig*norm.pdf(mu/sig)
    return emi

# looks sketchy (looks like weird units of L**2 and L**3 for terms 1 and 2)
def ranjan_ei(mu, sig, alpha=1.0):
    u = -mu / sig  # contour at a=0
    u_plus, u_minus = u + alpha, u - alpha
    Phi_plus, Phi_minus = norm.cdf(u_plus), norm.cdf(u_minus)
    phi_plus, phi_minus = norm.pdf(u_plus), norm.pdf(u_minus)
    delta_Phi = Phi_plus - Phi_minus
    term1 = (alpha**2 * sig**2 - mu**2) * delta_Phi
    term2 = 2 * mu * sig**2 * (phi_plus - phi_minus)
    z2_integral = delta_Phi - u_plus * phi_plus + u_minus * phi_minus
    term3 = -sig**2 * z2_integral
    return term1 + term2 + term3

def picheny_heuristic(mu, sig, y_range, alpha = 0.05):
    # mu: mean - threshold; sig: std dev; y_range: data range; alpha: fraction
    sig_eps = alpha*y_range  # contour focus width
    total_var = sig_eps**2 + sig**2
    weighted_var = sig**2 * np.exp(-0.5 * mu**2 / total_var) / \
                   np.sqrt(2 * np.pi * total_var)
    return weighted_var

def lv_h(mu, sig):
    """Entropy-based learning function from Lv et al. (2015)"""
    z_plus = 2 - mu/sig
    z_minus = -2 - mu/sig
    cdf_diff = norm.cdf(z_plus) - norm.cdf(z_minus)
    log_term = (np.log(np.sqrt(2*np.pi)*sig) + 0.5) * cdf_diff
    pdf_term = (sig - mu/2)*norm.pdf(z_plus) + (sig + mu/2)*norm.pdf(z_minus)
    return np.abs(log_term - pdf_term)

def entropy_cole(mu, sig):   # ECL
    p_fail = norm.cdf(-mu / sig)
    p_fail = np.clip(p_fail, 1e-15, 1 - 1e-15)
    return -p_fail * np.log(p_fail) - (1 - p_fail) * np.log(1 - p_fail)




def chebyshev_pareto_booth(mu, sig, g=0, w=None, sig_log_min=None, 
                           sig_log_max=None, rho=0.02):
    H = entropy_bits(mu, sig, g)
    
    log_sig = np.log(sig + 1e-6)
    sig_scaled = (log_sig - sig_log_min) / (sig_log_max - sig_log_min + 1e-10)
    sig_scaled = np.clip(sig_scaled, 0, 1)
    
    if w is None:
        w = np.random.uniform(0.1, 0.9)
    
    chebyshev = np.minimum(w * H, (1 - w) * sig_scaled)
    augmentation = rho * (w * H + (1 - w) * sig_scaled)
    
    return chebyshev + augmentation

def entropy_bits(mu, sig, g=0):
    z = (g - mu) / np.maximum(sig, 1e-10)
    p = np.clip(1 - norm.cdf(z), 1e-10, 1 - 1e-10)
    return (-p * np.log(p) - (1 - p) * np.log(1 - p)) / np.log(2)

# Scaling: compute once per iteration from candidates or grid
# (for chebyshev pareto)
def compute_sig_scale(sig_candidates):
    log_sig = np.log(sig_candidates + 1e-6)
    return log_sig.min(), log_sig.max()

# Weight: compute once per iteration
w = np.random.uniform(0.001, 0.999)



def NRMSE(y_pred, y_true):
    """
    Normalized root mean squared error
    """
    y_pred = y_pred.flatten()
    y_true = y_true.flatten()
    y_mean = np.mean(y_true)
    additive_NRMSE = np.sqrt(np.sum((y_pred-y_true)**2)/np.sum((y_mean-y_true)**2))
    return(additive_NRMSE)

def sum_log_likelihood_norm(y_true, y_pred, scale):
    """
    returns the sum of log likelihoods for a normal distribution
    an error metric that takes model uncertainty or PDF into account
    """
    SLL = np.sum(norm.logpdf(y_true, loc=y_pred, scale=scale))
    return(SLL)


################################################################################
"""USER-DEFINED SAMPLING AND FUNCTION"""

def rosenbrock(X, c1=100.0, c2=1.0):
    """
    Takes in a 2D matrix of samples and outputs 2D column matrix of
    Rosenbrock function responses
    The function must be 2D or higher
    """
    Y = np.sum(c1*(X[:,1:] - X[:,:-1]**2.0)**2.0 +c2* (1 - X[:,:-1])**2.0, axis=1)
    return(Y)

def constr_rosen_nd(X):
    d = X.shape[1]
    boundary = rosenbrock(-np.ones(d).reshape(1,-1))
    return rosenbrock(X)-boundary

def constr_rosen_2d(X):
    boundary = 10
    return rosenbrock(X) - boundary

# def nonstationary_1d_hf(X):
#     """
#     A nonstationary 1dim HF function commonly used as as example
#     X: A numpy array (I think it can be a 1D or 2D array, but not sure)
#     """
#     Y = (6*X-2)**2 * np.sin(12*X-4)
#     # Y = (6*X-2)**2 + 10*X**5
#     return(Y)


def g1(X):
    """ first constraint """
    if len(X.shape)==1: # single point
        x1 = X[0]
        x2 = X[1]
    else: 
        x1 = X[:,0]
        x2 = X[:,1]
    Y = (x1**2+4)*(x2-1)/20 - np.sin(5/2*x1) - 2
    return(Y)

def g2(X):
    """ second constraint """
    if len(X.shape)==1: # single point
        x1 = X[0]
        x2 = X[1]
    else: 
        x1 = X[:,0]
        x2 = X[:,1]
    Y = (x1+2)**4 - x2 + 4
    return(Y)

def g3(X):
    """ third constraint """
    if len(X.shape)==1: # single point
        x1 = X[0]
        x2 = X[1]
    else: 
        x1 = X[:,0]
        x2 = X[:,1]
    Y = (x1-4)**3 - x2 + 2
    return(Y)

def vehicle_side_impact(x, idx):
    """
    Failure modes:
    L: Abdomon load
    F: Pubic symphysis force
    Du: Rib deflection upper
    Dm: Rib deflection middle
    Dl: Rib deflection lower
    VCu: Viscous creiteria upper
    VCm: Viscous creiteria middle
    VCl:Viscous creiteria lower
    VB: Velocity at B-pillar
    VD: Velocity at door
    """
    x1 = x[:,0]
    x2 = x[:,1]
    x3 = x[:,2]
    x4 = x[:,3]
    x5 = x[:,4]
    x6 = x[:,5]
    x7 = x[:,6]
    x8 = x[:,7]
    x9 = x[:,8]
    x10 = x[:,9]
    x11 = x[:,10]
    L = 1.16-0.3717*x2*x4-0.00931*x2*x10-0.484*x3*x9+0.01343*x6*x10
    F = 4.72-0.5*x4-0.19*x2*x3-0.0122*x4*x10+0.009325*x6*x10+0.000191*x11**2
    Du = 28.98+3.818*x3-4.2*x1*x2+0.0207*x5*x10+6.63*x6*x9-7.7*x7*x8+0.32*x9*x10
    Dm = 33.86+2.95*x3+0.1792*x10-5.057*x1*x2-11.0*x2*x8-0.0215*x5*x10-9.98*x7*x8+22.0*x8*x9
    Dl=46.36-9.9*x2-12.9*x1*x8+0.1107*x3*x10
    VCu = 0.261-0.0159*x1*x2-0.188*x1*x8-0.019*x2*x7+0.0144*x3*x5+0.0008757*x5*x10+0.08045*x6*x9+0.00139*x8*x11+0.00001575*x10*x11
    VCm = 0.214+0.00817*x5-0.131*x1*x8-0.0704*x1*x9+0.03099*x2*x6-0.018*x2*x7+0.0208*x3*x8+0.121*x3*x9-0.00364*x5*x6+0.0007715*x5*x10-0.0005354*x6*x10+0.00121*x8*x11
    VCl = 0.74-0.61*x2-0.163*x3*x8+0.001232*x3*x10-0.166*x7*x9+0.227*x2**2
    VB = 10.58-0.674*x1*x2-1.95*x2*x8+0.02054*x3*x10-0.0198*x4*x10+0.028*x6*x10
    VD = 16.45-0.489*x3*x7-0.843*x5*x6+0.0432*x9*x10-0.0556*x9*x11-0.000786*x11**2
    vals = [L, F, Du, Dm, Dl, VCu, VCm, VCl, VB, VD]
    lims = [1.0, 4.01, 32.0, 32.0, 32.0, 0.32, 0.32, 0.32, 9.9, 15.69]
    g_constr = vals[idx] - lims[idx]
    return(g_constr)


def constr1(x):
    return vehicle_side_impact(x, 0)

def constr2(x):
    return vehicle_side_impact(x, 1)

def constr3(x):
    return vehicle_side_impact(x, 2)

def constr4(x):
    return vehicle_side_impact(x, 3)

def constr5(x):
    return vehicle_side_impact(x, 4)

def constr6(x):
    return vehicle_side_impact(x, 5)

def constr7(x):
    return vehicle_side_impact(x, 6)

def constr8(x):
    return vehicle_side_impact(x, 7)

def constr9(x):
    return vehicle_side_impact(x, 8)

def constr10(x):
    return vehicle_side_impact(x, 9)


class TrussProblem:
    def __init__(self):
        from ten_bar_truss import TenBarTrussFEA
        self.solver = TenBarTrussFEA()
    def get_results(self, cs_areas):
        """
        results = {
            "displacements": displacements,
            "stresses": stresses,
            "forces": forces,
            "mass": mass,
            "max_displacement": max_displacement,
            "max_stress": max_stress,
            "force_vector": force_vector
        }

        """
        results = self.solver.solve(cs_areas)
        # 12 displacements total, but last 4 are locked
        displacements = results["displacements"].detach().cpu().numpy().flatten()
        displacements = displacements[:8]
        disp_y = displacements[np.array([1,3,5,7])]
        # 10 stresses total
        stresses = results["stresses"].detach().cpu().numpy().flatten()
        
        # constraints
        constrained_values = np.concatenate([disp_y, stresses])
        return constrained_values
    def extract_results(self, X, idx):
        """ Get results """
        X = np.atleast_2d(X)
        ndat = X.shape[0]
        Y = np.zeros([ndat, 1])
        for i in range(ndat):
            x = X[i,:]
            constrained_values = self.get_results(x)
            Y[i] = constrained_values[idx]
        return Y.flatten()


# def truss1(x):
#     """ Node 1 y displacement """
#     truss = TrussProblem()
#     return truss.extract_results(x, 0)

def truss2(x):
    """ Node 2 y displacement """
    truss = TrussProblem()
    return truss.extract_results(x, 1)

# def truss3(x):
#     """ Node 3 y displacement """
#     truss = TrussProblem()
#     return truss.extract_results(x, 2)
# 
# def truss4(x):
#     """ Node 4 y displacement """
#     truss = TrussProblem()
#     return truss.extract_results(x, 3)

def truss5(x):
    """ Element 1 stress """
    truss = TrussProblem()
    return truss.extract_results(x, 4)

def truss6(x):
    """ Element 2 stress """
    truss = TrussProblem()
    return truss.extract_results(x, 5)

def truss7(x):
    """ Element 3 stress """
    truss = TrussProblem()
    return truss.extract_results(x, 6)

def truss8(x):
    """ Element 4 stress """
    truss = TrussProblem()
    return truss.extract_results(x, 7)

def truss9(x):
    """ Element 5 stress """
    truss = TrussProblem()
    return truss.extract_results(x, 8)

def truss10 (x):
    """ Element 6 stress """
    truss = TrussProblem()
    return truss.extract_results(x, 9)

def truss11 (x):
    """ Element 7 stress """
    truss = TrussProblem()
    return truss.extract_results(x, 10)

def truss12 (x):
    """ Element 8 stress """
    truss = TrussProblem()
    return truss.extract_results(x, 11)

def truss13 (x):
    """ Element 9 stress """
    truss = TrussProblem()
    return truss.extract_results(x, 12)

def truss14 (x):
    """ Element 10 stress """
    truss = TrussProblem()
    return truss.extract_results(x, 13)



# problem_iters = [1,2,3,4,5,6,7,8,9,10] #[6,7,8,9,10]
# problem_iters = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,\
#                  17,18,19,20,21,22,23,24,25,26,27,28,29,30,\
#                  31,32]
# problem_iters = [17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32]
#folder_name_root = "ALT_example" #"EGRA_example" #"EMI_example" #"EMI_adv_example" #
# acquisition_function_name = "EGRA"  #"EMRI"  #"EMI"  #"ALT"  #
# acquisition_function_names = ["EGRA4", "EMRI4"]  #["EMI4"] #["EGRA", "EMI", "EMRI"]

# ratio = np.inf
# acquisition_function_names = ["EGRA", "EMI", "EMRI"]
# for problem_iter in problem_iters:
#     for acquisition_function_name in acquisition_function_names:
#         run_egra_problem(acquisition_function_name, problem_iter, ratio)


# ratio = 4.0
# acquisition_function_names = ["EGRA4", "EMI4", "EMRI4"]
# for problem_iter in problem_iters:
#     for acquisition_function_name in acquisition_function_names:
#         run_egra_problem(acquisition_function_name, problem_iter, ratio)


# ratio = np.inf  #sample all nonconverged constraints
# ratio = 0.0  #only sample one constraint (or none?)

for problem_iter in problem_iters:
    for ratio, acquisition_function_name in zip(
        ratios, acquisition_function_names):
        # run
        run_egra_problem(acquisition_function_name, problem_iter, ratio)



print("\nProgram completed successfully")






#
