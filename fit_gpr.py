import scipy

def fit_gpr(X_train_raw, Y_train_raw):
    """

    """

    ################################################################################
    """STANDARDIZE TRAINING DATA"""

    # scale data to 0 mean and unit variance using sk-learn
    from sklearn.preprocessing import StandardScaler
    x_stand_obj = StandardScaler().fit(X_train_raw) 
    X_train = x_stand_obj.transform(X_train_raw)
    # (Y data is scaled internally, so it doesn't need to be changed)

    ################################################################################
    """FIT GAUSSIAN PROCESS REGRESSION MODEL TO DATA"""

    print("Building GPR model")

    # construct gpr model and train on data
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, RBF

    # # Version 1: default optimizer
    # GPR = GaussianProcessRegressor( # kernel = Matern()
    #         kernel=1.0*RBF(1.0), normalize_y=True, alpha=1e-10, optimizer="fmin_l_bfgs_b",
    #         n_restarts_optimizer=250) #25) #25
    # GPR.fit(X_train, Y_train_raw)

    # Version 2: default optimizer but with extra objective evaluations
    callable_opt = lambda obj_func, th0, bounds : scipy.optimize.fmin_l_bfgs_b(obj_func, x0=th0, bounds=bounds, factr=10000000.0, pgtol=1e-05, epsilon=1e-08, maxfun=150_000, maxiter=150_000)[0:2] # default: maxfun=15_000, maxiter=15_000
    GPR = GaussianProcessRegressor( # kernel = Matern()
            kernel=1.0*RBF(1.0), normalize_y=True, alpha=1e-10, optimizer=callable_opt,
            n_restarts_optimizer=250) #32) #25) #
    GPR.fit(X_train, Y_train_raw)

    # print("kernel theta value: ", np.exp(GPR.kernel_.theta))
    # print("log_marginal_likelihood_value_: ", GPR.log_marginal_likelihood_value_)

    print("Done building GPR model")

    return(GPR, x_stand_obj)
