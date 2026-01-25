"""
Example problems for active learning experiments.

This module contains test function definitions and problem configurations
for constraint-based active learning. Used by both GPR and NN examples.
"""

from dataclasses import dataclass, field
from typing import Callable, List
import numpy as np


@dataclass
class ProblemConfig:
    """Configuration for an active learning problem."""
    name: str
    Ndim: int
    Nsamp: int  # initial training samples
    lb: np.ndarray
    ub: np.ndarray
    constraint_fns: List[Callable]
    transform_fns: List[Callable] = field(default_factory=list)
    analytical_constraint_fns: List[Callable] = field(default_factory=list)
    Ntest: int = 10_000
    hf_expensive: bool = False

    def __post_init__(self):
        if not self.transform_fns:
            self.transform_fns = [lambda x: x for _ in self.constraint_fns]


# =============================================================================
# Test Functions: Rosenbrock
# =============================================================================

def rosenbrock(X, c1=100.0, c2=1.0):
    """
    Rosenbrock function for D >= 2 dimensions.

    Args:
        X: (N, D) array of sample points
        c1, c2: scaling coefficients

    Returns:
        (N,) array of function values
    """
    Y = np.sum(c1*(X[:,1:] - X[:,:-1]**2.0)**2.0 + c2*(1 - X[:,:-1])**2.0, axis=1)
    return Y


def constr_rosen_nd(X):
    """N-dimensional Rosenbrock constraint (boundary at corner value)."""
    d = X.shape[1]
    boundary = rosenbrock(-np.ones(d).reshape(1,-1))
    return rosenbrock(X) - boundary


def constr_rosen_2d(X):
    """2D Rosenbrock constraint with fixed boundary."""
    boundary = 10
    return rosenbrock(X) - boundary


# =============================================================================
# Test Functions: Multimodal System (g1, g2, g3)
# =============================================================================

def g1(X):
    """First constraint of multimodal system."""
    if len(X.shape) == 1:
        x1, x2 = X[0], X[1]
    else:
        x1, x2 = X[:,0], X[:,1]
    return (x1**2 + 4)*(x2 - 1)/20 - np.sin(5/2*x1) - 2


def g2(X):
    """Second constraint of multimodal system."""
    if len(X.shape) == 1:
        x1, x2 = X[0], X[1]
    else:
        x1, x2 = X[:,0], X[:,1]
    return (x1 + 2)**4 - x2 + 4


def g3(X):
    """Third constraint of multimodal system."""
    if len(X.shape) == 1:
        x1, x2 = X[0], X[1]
    else:
        x1, x2 = X[:,0], X[:,1]
    return (x1 - 4)**3 - x2 + 2


# =============================================================================
# Test Functions: Vehicle Side Impact
# =============================================================================

def vehicle_side_impact(x, idx):
    """
    Vehicle side impact problem with 10 failure modes.

    Failure modes:
        0: L   - Abdomen load
        1: F   - Pubic symphysis force
        2: Du  - Rib deflection upper
        3: Dm  - Rib deflection middle
        4: Dl  - Rib deflection lower
        5: VCu - Viscous criteria upper
        6: VCm - Viscous criteria middle
        7: VCl - Viscous criteria lower
        8: VB  - Velocity at B-pillar
        9: VD  - Velocity at door
    """
    x1, x2, x3, x4, x5 = x[:,0], x[:,1], x[:,2], x[:,3], x[:,4]
    x6, x7, x8, x9, x10, x11 = x[:,5], x[:,6], x[:,7], x[:,8], x[:,9], x[:,10]

    L = 1.16 - 0.3717*x2*x4 - 0.00931*x2*x10 - 0.484*x3*x9 + 0.01343*x6*x10
    F = 4.72 - 0.5*x4 - 0.19*x2*x3 - 0.0122*x4*x10 + 0.009325*x6*x10 + 0.000191*x11**2
    Du = 28.98 + 3.818*x3 - 4.2*x1*x2 + 0.0207*x5*x10 + 6.63*x6*x9 - 7.7*x7*x8 + 0.32*x9*x10
    Dm = 33.86 + 2.95*x3 + 0.1792*x10 - 5.057*x1*x2 - 11.0*x2*x8 - 0.0215*x5*x10 - 9.98*x7*x8 + 22.0*x8*x9
    Dl = 46.36 - 9.9*x2 - 12.9*x1*x8 + 0.1107*x3*x10
    VCu = 0.261 - 0.0159*x1*x2 - 0.188*x1*x8 - 0.019*x2*x7 + 0.0144*x3*x5 + 0.0008757*x5*x10 + 0.08045*x6*x9 + 0.00139*x8*x11 + 0.00001575*x10*x11
    VCm = 0.214 + 0.00817*x5 - 0.131*x1*x8 - 0.0704*x1*x9 + 0.03099*x2*x6 - 0.018*x2*x7 + 0.0208*x3*x8 + 0.121*x3*x9 - 0.00364*x5*x6 + 0.0007715*x5*x10 - 0.0005354*x6*x10 + 0.00121*x8*x11
    VCl = 0.74 - 0.61*x2 - 0.163*x3*x8 + 0.001232*x3*x10 - 0.166*x7*x9 + 0.227*x2**2
    VB = 10.58 - 0.674*x1*x2 - 1.95*x2*x8 + 0.02054*x3*x10 - 0.0198*x4*x10 + 0.028*x6*x10
    VD = 16.45 - 0.489*x3*x7 - 0.843*x5*x6 + 0.0432*x9*x10 - 0.0556*x9*x11 - 0.000786*x11**2

    vals = [L, F, Du, Dm, Dl, VCu, VCm, VCl, VB, VD]
    lims = [1.0, 4.01, 32.0, 32.0, 32.0, 0.32, 0.32, 0.32, 9.9, 15.69]
    return vals[idx] - lims[idx]


def constr1(x):  return vehicle_side_impact(x, 0)
def constr2(x):  return vehicle_side_impact(x, 1)
def constr3(x):  return vehicle_side_impact(x, 2)
def constr4(x):  return vehicle_side_impact(x, 3)
def constr5(x):  return vehicle_side_impact(x, 4)
def constr6(x):  return vehicle_side_impact(x, 5)
def constr7(x):  return vehicle_side_impact(x, 6)
def constr8(x):  return vehicle_side_impact(x, 7)
def constr9(x):  return vehicle_side_impact(x, 8)
def constr10(x): return vehicle_side_impact(x, 9)


# =============================================================================
# Test Functions: Ten Bar Truss
# =============================================================================

class TrussProblem:
    """Ten bar truss FEA problem wrapper."""

    def __init__(self):
        from ten_bar_truss import TenBarTrussFEA
        self.solver = TenBarTrussFEA()

    def get_results(self, cs_areas):
        """
        Solve truss problem and return constrained values.

        Returns array of [4 y-displacements, 10 stresses].
        """
        results = self.solver.solve(cs_areas)
        displacements = results["displacements"].detach().cpu().numpy().flatten()
        displacements = displacements[:8]
        disp_y = displacements[np.array([1, 3, 5, 7])]
        stresses = results["stresses"].detach().cpu().numpy().flatten()
        return np.concatenate([disp_y, stresses])

    def extract_results(self, X, idx):
        """Extract single constraint value for batch of inputs."""
        X = np.atleast_2d(X)
        ndat = X.shape[0]
        Y = np.zeros([ndat, 1])
        for i in range(ndat):
            Y[i] = self.get_results(X[i, :])[idx]
        return Y.flatten()


# Truss constraint functions

# def truss1(x):
#     """Node 1 y displacement."""
#     return TrussProblem().extract_results(x, 0)

def truss2(x):
    """Node 2 y displacement."""
    return TrussProblem().extract_results(x, 1)

# def truss3(x):
#     """Node 3 y displacement."""
#     return TrussProblem().extract_results(x, 2)

# def truss4(x):
#     """Node 4 y displacement."""
#     return TrussProblem().extract_results(x, 3)

def truss5(x):  return TrussProblem().extract_results(x, 4)   # Element 1 stress
def truss6(x):  return TrussProblem().extract_results(x, 5)   # Element 2 stress
def truss7(x):  return TrussProblem().extract_results(x, 6)   # Element 3 stress
def truss8(x):  return TrussProblem().extract_results(x, 7)   # Element 4 stress
def truss9(x):  return TrussProblem().extract_results(x, 8)   # Element 5 stress
def truss10(x): return TrussProblem().extract_results(x, 9)   # Element 6 stress
def truss11(x): return TrussProblem().extract_results(x, 10)  # Element 7 stress
def truss12(x): return TrussProblem().extract_results(x, 11)  # Element 8 stress
def truss13(x): return TrussProblem().extract_results(x, 12)  # Element 9 stress
def truss14(x): return TrussProblem().extract_results(x, 13)  # Element 10 stress


# =============================================================================
# Problem Configurations
# =============================================================================

def get_rosenbrock_2d():
    """2D Rosenbrock constraint problem."""
    return ProblemConfig(
        name="rosenbrock_2d",
        Ndim=2,
        Nsamp=8,
        lb=-2*np.ones(2),
        ub=2*np.ones(2),
        constraint_fns=[constr_rosen_2d],
        Ntest=10_000,
    )


def get_multimodal():
    """Multimodal system with 3 constraints."""
    return ProblemConfig(
        name="multimodal",
        Ndim=2,
        Nsamp=8,
        lb=np.array([-3., 0.]),
        ub=np.array([7., 10.]),
        constraint_fns=[g1, g2, g3],
        Ntest=10_000,
    )


def get_vehicle_side_impact():
    """Vehicle side impact with 10 constraints."""
    x_mu = np.array([0.5, 1.31, 0.5, 1.395, 0.875, 1.2, 0.4, 0.345, 0.192, 0.0, 0.0])
    x_sig = np.array([0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.006, 0.006, 10.0, 10.0])
    Ndim = 11
    return ProblemConfig(
        name="vehicle_side_impact",
        Ndim=Ndim,
        Nsamp=(Ndim+1)*(Ndim+2)//2,
        lb=x_mu - 5*x_sig,
        ub=x_mu + 5*x_sig,
        constraint_fns=[constr1, constr2, constr3, constr4, constr5,
                        constr6, constr7, constr8, constr9, constr10],
        Ntest=10_000,
    )


def get_rosenbrock_nd(Ndim=10):
    """N-dimensional Rosenbrock constraint problem."""
    return ProblemConfig(
        name=f"rosenbrock_{Ndim}d",
        Ndim=Ndim,
        Nsamp=(Ndim+1)*(Ndim+2)//2,
        lb=-2*np.ones(Ndim),
        ub=2*np.ones(Ndim),
        constraint_fns=[constr_rosen_nd],
        Ntest=10_000,
    )


def get_aircraft_lift(subfolder="GHV_wing_2026Jan", #"GHV_34k_i_CGNS",  #
                      out_name="GHV02_300k", #"GHV_fgrid_coarse01",  #
                      minimum_lift=1e4):
    """Aircraft lift force constraint problem."""
    from user_defined_test_functions import (
        fun3d_simulation_lift_force, 
        get_dyn_press
    )

    def lift_constr(x):
        return fun3d_simulation_lift_force(x, out_name, subfolder).flatten() - minimum_lift

    def dyn_press_constr(xdat):
        q = get_dyn_press(xdat)
        limit = 120_000 # Pa (X-15 limit)
        return q - limit

    return ProblemConfig(
        name="aircraft_lift",
        Ndim=3,
        Nsamp=(3+1)*(3+2)//2,
        lb=np.zeros(3),
        ub=np.ones(3),
        constraint_fns=[lift_constr],
        analytical_constraint_fns=[dyn_press_constr],
        Ntest=4000,
        hf_expensive=True,
    )


def get_ten_bar_truss():
    """Ten bar truss with 4 stress constraints."""
    Ndim = 10
    MAX_ABS_VALS = 4*[25]  # 4 stress constraints
    transform_fns = [lambda y, mv=max_val: np.abs(y) - mv for max_val in MAX_ABS_VALS]

    return ProblemConfig(
        name="ten_bar_truss",
        Ndim=Ndim,
        Nsamp=(Ndim+1)*(Ndim+2)//2,
        lb=0.1*np.ones(Ndim),
        ub=35*np.ones(Ndim),
        constraint_fns=[truss5, truss6, truss7, truss8],
        transform_fns=transform_fns,
        Ntest=10_000,
    )


PROBLEMS = {
    "rosenbrock_2d": get_rosenbrock_2d,
    "multimodal": get_multimodal,
    "vehicle_side_impact": get_vehicle_side_impact,
    "rosenbrock_10d": lambda: get_rosenbrock_nd(10),
    "rosenbrock_20d": lambda: get_rosenbrock_nd(20),
    "aircraft_lift": get_aircraft_lift,
    "ten_bar_truss": get_ten_bar_truss,
}


def get_problem(name, **kwargs):
    """
    Get a problem configuration by name.

    Args:
        name: problem identifier (key in PROBLEMS dict)
        **kwargs: additional arguments passed to problem factory

    Returns:
        ProblemConfig instance
    """
    if name not in PROBLEMS:
        raise ValueError(f"Unknown problem: {name}. Available: {list(PROBLEMS.keys())}")
    return PROBLEMS[name](**kwargs) if kwargs else PROBLEMS[name]()
