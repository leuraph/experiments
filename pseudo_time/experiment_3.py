from json import load
from matplotlib import pyplot as plt
from sympy import E
from p1afempy.solvers import \
    get_weighted_stiffness_matrix, get_stiffness_matrix, \
        get_right_hand_side, CubatureRuleEnum, \
            integrate_nonlinearity_of_gradient_p1_squared
from p1afempy import refinement
import numpy as np
from scipy.sparse.linalg import spsolve
from scipy.sparse import csr_matrix
from copy import copy
import tqdm
from scipy.optimize import root_scalar
import matplotlib.pyplot as plt
from pathlib import Path
from error_estimators import \
    relaxation_error_estimator, euler_error_estimator_2, \
        euler_error_estimator_3, direct_error_estimator, \
        euler_error_estimator_4


def get_grad_energy(
        coordinates,
        elements,
        iterate,
        n_vertices,
        free_nodes,
        stiffness_matrix,
        load_vector
) -> np.ndarray:
    weighted_stiffness_matrix = csr_matrix(get_weighted_stiffness_matrix(
            coordinates=coordinates,
            elements=elements,
            u=iterate,
            mu=mu_1))
        
    # # Computing J_X E'(u^n_N)
    b = (
        weighted_stiffness_matrix[free_nodes,:][:, free_nodes].dot(
            iterate[free_nodes])
        -
        load_vector[free_nodes]
    )

    grad_energy = np.zeros(n_vertices)
    grad_energy[free_nodes] = spsolve(
        stiffness_matrix[free_nodes, :][:, free_nodes],
        b,
        use_umfpack=True
    )
    return grad_energy


def get_next_candidate(
        coordinates,
        elements,
        current_iterate,
        free_nodes,
        load_vector,
        n_vertices,
        stiffness_matrix,
        dt
) -> np.ndarray:
    grad_energy = get_grad_energy(
        coordinates,
        elements,
        current_iterate,
        n_vertices,
        free_nodes,
        stiffness_matrix,
        load_vector
    )

    next_candidate = np.zeros(n_vertices)
    next_candidate[free_nodes] = (
        current_iterate[free_nodes] - dt * grad_energy[free_nodes]
    )
    return next_candidate


def get_restarted_estimator_old(
        grad_energy_norm: np.ndarray,
        eta_m: float,
        alpha: float,
        beta: float,
        L: float,
        dt: float
) -> float:
    return grad_energy_norm * (
        (
            (1./eta_m)
            * np.exp(-(alpha*eta_m)/(beta**2) * dt)
        )
        +
        (
            np.sqrt(beta/alpha)
            * (L / eta_m)
            * dt
            * np.sqrt(1. - np.exp(- eta_m/beta * dt))
        )
    )


def get_restarted_euler_error_estimator(
        u_old: np.ndarray,
        u_new: np.ndarray,
        alpha: float,
        beta: float,
        dt: float,
        norm,
        E
) -> float:
    """
    Returns an error estimate for the euler error
    for one (restarted) step of size dt, i.e.,

    parameters
    ----------
    grad_energy: np.ndarray
        Riesz Representative J_X E'(u) in the P1FEM Lagrange basis
    eta_m: float
        monotonicity constant of E'
    alpha: float
        coercivity constant of A
    beta: float
        boundedness constant of A
    dt: float
        step-size
    norm
        Hilbert space norm, i.e. norm(u) := \|u\|_X
    """
    err_squared = (
        -(dt**2/alpha)*(
            (E(u_old) - E(u_new))/(dt)
            -
            beta * norm((u_new - u_old)/dt)**2
        )
    )
    return np.sqrt(err_squared)


def get_restarted_relaxation_estimate(
        eta_m: float,
        alpha: float,
        beta: float,
        L: float,
        dt: float,
        grad_energy_norm: float
) -> float:
    """
    Returns an error estimate for the euler error
    for one (restarted) step of size dt, i.e.,

    parameters
    ----------
    u_old: np.ndarray
        u^{n}_N
    u_new: np.ndarray
        u^{n+1}_N
    eta_m: float
        monotonicity constant of E'
    alpha: float
        coercivity constant of A
    beta: float
        boundedness constant of A
    L: float
        Lipschitz constant of E
    dt: float
        step-size
    norm
        Hilbert space norm, i.e. norm(u) := \|u\|_X
    """
    return (
            (grad_energy_norm/eta_m)
            *
            np.exp(-(alpha*eta_m)/(beta**2) * dt)
        )

def get_restarted_estimator(
        u_old: np.ndarray,
        u_new: np.ndarray,
        eta_m: float,
        alpha: float,
        beta: float,
        L: float,
        dt: float,
        norm,
        E,
        grad_energy_norm: float
) -> float:
    restarted_euler_error_estimator = get_restarted_euler_error_estimator(
        u_old=u_old,
        u_new=u_new,
        alpha=alpha,
        beta=beta,
        dt=dt,
        norm=norm,
        E=E
    )
    relaxation_estimate = get_restarted_relaxation_estimate(
        eta_m=eta_m,
        alpha=alpha,
        beta=beta,
        L=L,
        dt=dt,
        grad_energy_norm=grad_energy_norm
    )
    return restarted_euler_error_estimator + relaxation_estimate


def get_energy(
    coordinates,
    elements,
    u: np.ndarray,
    Phi,
    load_vector
) -> float:
    return (
        0.5 * integrate_nonlinearity_of_gradient_p1_squared(
            coordinates=coordinates,
            elements=elements,
            u=u,
            f=Phi)
        -
        load_vector.dot(u))


# Manufactured solution
def analytical_solution(r):
    x, y = r[:, 0], r[:, 1]
    return 2.*x*y*(1.-x*x)*(1.-y*y)/(x*x + y*y)**(2./3.)


def analytical_solution_safe(x, y):
    if x==0. and y==0.:
        return 0.
    return 2.*x*y*(1-x*x)*(1-y*y)/(x*x + y*y)**(2/3)


# ------------------------------------------------------------------------------
# PROBLEM 1
# ------------------------------------------------------------------------------
def mu_1(t):
    return 1. + np.exp(-t)

def Phi_1(s):
    """The potential of mu_1, i.e., \int_0^s \mu_1(t) dt"""
    return s + 1 - np.exp(-s)

def rhs_function_1(r):
    x, y = r[:, 0], r[:, 1]
    return (np.exp(-2) + 1)*(80*x*y**3*(1 - x**2)*(1 - y**2)/(9*(x**2 + y**2)**(8/3)) + 32*x*y**3*(1 - x**2)/(3*(x**2 + y**2)**(5/3)) - 8*x*y*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(5/3) - 12*x*y*(1 - x**2)/(x**2 + y**2)**(2/3)) + (np.exp(-2) + 1)*(80*x**3*y*(1 - x**2)*(1 - y**2)/(9*(x**2 + y**2)**(8/3)) + 32*x**3*y*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) - 8*x*y*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(5/3) - 12*x*y*(1 - y**2)/(x**2 + y**2)**(2/3))

m_mu_1 = 1. - 2.*np.exp(-3./2.)
M_mu_1 = 2.

nu_1 = m_mu_1
L_1  = 3*M_mu_1
# ------------------------------------------------------------------------------

# ------------------------------------------------------------------------------
# PROBLEM 2
# ------------------------------------------------------------------------------
def mu_2(t):
    return 1./(1+t) + 0.5

def Phi_2(s):
    """The potential of mu_2, i.e., \int_0^s \mu_2(t) dt"""
    return 0.5 * s + np.log(s + 1)

def rhs_function_2(r):
    x, y = r[:, 0], r[:, 1]
    return (0.5 + 1/((-8*x*y**2*(1 - x**2)*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) - 4*x*y**2*(1 - x**2)/(x**2 + y**2)**(2/3) + 2*x*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(2/3))**2 + (-8*x**2*y*(1 - x**2)*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) - 4*x**2*y*(1 - y**2)/(x**2 + y**2)**(2/3) + 2*y*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(2/3))**2 + 1))*(80*x*y**3*(1 - x**2)*(1 - y**2)/(9*(x**2 + y**2)**(8/3)) + 32*x*y**3*(1 - x**2)/(3*(x**2 + y**2)**(5/3)) - 8*x*y*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(5/3) - 12*x*y*(1 - x**2)/(x**2 + y**2)**(2/3)) + (0.5 + 1/((-8*x*y**2*(1 - x**2)*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) - 4*x*y**2*(1 - x**2)/(x**2 + y**2)**(2/3) + 2*x*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(2/3))**2 + (-8*x**2*y*(1 - x**2)*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) - 4*x**2*y*(1 - y**2)/(x**2 + y**2)**(2/3) + 2*y*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(2/3))**2 + 1))*(80*x**3*y*(1 - x**2)*(1 - y**2)/(9*(x**2 + y**2)**(8/3)) + 32*x**3*y*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) - 8*x*y*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(5/3) - 12*x*y*(1 - y**2)/(x**2 + y**2)**(2/3)) + (-(-8*x*y**2*(1 - x**2)*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) - 4*x*y**2*(1 - x**2)/(x**2 + y**2)**(2/3) + 2*x*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(2/3))*(160*x*y**3*(1 - x**2)*(1 - y**2)/(9*(x**2 + y**2)**(8/3)) + 64*x*y**3*(1 - x**2)/(3*(x**2 + y**2)**(5/3)) - 16*x*y*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(5/3) - 24*x*y*(1 - x**2)/(x**2 + y**2)**(2/3)) - (-8*x**2*y*(1 - x**2)*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) - 4*x**2*y*(1 - y**2)/(x**2 + y**2)**(2/3) + 2*y*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(2/3))*(160*x**2*y**2*(1 - x**2)*(1 - y**2)/(9*(x**2 + y**2)**(8/3)) + 32*x**2*y**2*(1 - x**2)/(3*(x**2 + y**2)**(5/3)) + 32*x**2*y**2*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) + 16*x**2*y**2/(x**2 + y**2)**(2/3) - 16*x**2*(1 - x**2)*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) - 8*x**2*(1 - y**2)/(x**2 + y**2)**(2/3) - 16*y**2*(1 - x**2)*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) - 8*y**2*(1 - x**2)/(x**2 + y**2)**(2/3) + 4*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(2/3)))*(-8*x*y**2*(1 - x**2)*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) - 4*x*y**2*(1 - x**2)/(x**2 + y**2)**(2/3) + 2*x*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(2/3))/((-8*x*y**2*(1 - x**2)*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) - 4*x*y**2*(1 - x**2)/(x**2 + y**2)**(2/3) + 2*x*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(2/3))**2 + (-8*x**2*y*(1 - x**2)*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) - 4*x**2*y*(1 - y**2)/(x**2 + y**2)**(2/3) + 2*y*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(2/3))**2 + 1)**2 + (-(-8*x*y**2*(1 - x**2)*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) - 4*x*y**2*(1 - x**2)/(x**2 + y**2)**(2/3) + 2*x*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(2/3))*(160*x**2*y**2*(1 - x**2)*(1 - y**2)/(9*(x**2 + y**2)**(8/3)) + 32*x**2*y**2*(1 - x**2)/(3*(x**2 + y**2)**(5/3)) + 32*x**2*y**2*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) + 16*x**2*y**2/(x**2 + y**2)**(2/3) - 16*x**2*(1 - x**2)*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) - 8*x**2*(1 - y**2)/(x**2 + y**2)**(2/3) - 16*y**2*(1 - x**2)*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) - 8*y**2*(1 - x**2)/(x**2 + y**2)**(2/3) + 4*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(2/3)) - (-8*x**2*y*(1 - x**2)*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) - 4*x**2*y*(1 - y**2)/(x**2 + y**2)**(2/3) + 2*y*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(2/3))*(160*x**3*y*(1 - x**2)*(1 - y**2)/(9*(x**2 + y**2)**(8/3)) + 64*x**3*y*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) - 16*x*y*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(5/3) - 24*x*y*(1 - y**2)/(x**2 + y**2)**(2/3)))*(-8*x**2*y*(1 - x**2)*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) - 4*x**2*y*(1 - y**2)/(x**2 + y**2)**(2/3) + 2*y*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(2/3))/((-8*x*y**2*(1 - x**2)*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) - 4*x*y**2*(1 - x**2)/(x**2 + y**2)**(2/3) + 2*x*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(2/3))**2 + (-8*x**2*y*(1 - x**2)*(1 - y**2)/(3*(x**2 + y**2)**(5/3)) - 4*x**2*y*(1 - y**2)/(x**2 + y**2)**(2/3) + 2*y*(1 - x**2)*(1 - y**2)/(x**2 + y**2)**(2/3))**2 + 1)**2

m_mu_2 = 3/8
M_mu_2 = 3/2

nu_2 = m_mu_2
L_2  = 3*M_mu_2
# ------------------------------------------------------------------------------

# ------------------------------------------------------------------------------
# Preconditioner A
# ------------------------------------------------------------------------------
# We choose <Au, v> := (u, v)_X.
# Hence, we have <Au, v> \leq |u|_X |v|_X due to Cauchy-Schwarz,
# and |u|_X^2 = <Au, u> >= |u|_X^2 by choice.
beta = 1.
eta_c = 1

def main() -> None:
    n_initial_iterations = 5
    n_initial_refinements = 6
    max_n_iteration_steps = 50
    dt = 2.*eta_c/L_1

    # Coarse triangulation of L-shaped domain
    coordinates = np.array([
        [-1, -1],
        [0, -1],
        [-1, 0],
        [0, 0],
        [1, 0],
        [-1, 1],
        [0, 1],
        [1, 1]
    ])
    elements = np.array([
        [3, 0, 1],
        [0, 3, 2],
        [6, 2, 3],
        [7, 3, 4],
        [2, 6, 5],
        [3, 7, 6]
    ])
    dirichlet = np.array([
        [0, 1],
        [1, 3],
        [3, 4],
        [4, 7],
        [7, 6],
        [6, 5],
        [5, 2],
        [2, 0]
    ])
    boundaries = [dirichlet]

    n_vertices = coordinates.shape[0]

    current_iterate = np.zeros(n_vertices)

    for _ in range(n_initial_refinements):
        marked_elements = np.arange(elements.shape[0])
        coordinates, elements, boundaries, current_iterate = refinement.refineNVB(
            coordinates=coordinates,
            elements=elements,
            marked_elements=marked_elements,
            boundary_conditions=boundaries,
            to_embed=current_iterate)

    n_vertices = coordinates.shape[0]
    indices_of_free_nodes = np.setdiff1d(
        ar1=np.arange(n_vertices),
        ar2=np.unique(boundaries[0].flatten()))
    free_nodes = np.zeros(n_vertices, dtype=bool)
    free_nodes[indices_of_free_nodes] = 1
    n_dofs = np.sum(free_nodes)
    print(f'DOF = {n_dofs}')

    stiffness_matrix = csr_matrix(get_stiffness_matrix(
        coordinates=coordinates,
        elements=elements))
    
    def norm(u: np.ndarray) -> float:
        """
        Discrete version of the energy-norm, i.e.,
        \|u\|_X := \|nabla u\|_{L2}.
        """
        sqrt_arg = u[free_nodes].dot(
            stiffness_matrix[free_nodes,:][:, free_nodes].dot(
                u[free_nodes]))
        return np.sqrt(sqrt_arg)
        

    # load vector does not change during iterations
    load_vector = get_right_hand_side(
        coordinates=coordinates,
        elements=elements,
        f=rhs_function_1,
        cubature_rule=CubatureRuleEnum.DAYTAYLOR)


    print('initial iterations...')
    for _ in tqdm.tqdm(range(n_initial_iterations)):
        weighted_stiffness_matrix = csr_matrix(get_weighted_stiffness_matrix(
            coordinates=coordinates,
            elements=elements,
            u=current_iterate,
            mu=mu_1))

        b = (
            stiffness_matrix.dot(current_iterate)
            -
            dt * weighted_stiffness_matrix.dot(current_iterate)
            +
            dt * load_vector
        )

        current_iterate[free_nodes] = spsolve(
            stiffness_matrix[free_nodes, :][:, free_nodes],
            b[free_nodes],
            use_umfpack=True)

    u_initial = copy(current_iterate)
    old_iterate = copy(current_iterate)

    direct_error_estimators = []
    relaxation_error_estimators = []
    euler_error_estimators_2 = []
    euler_error_estimators_3 = []
    euler_error_estimators_4 = []

    E = lambda u: get_energy(
        coordinates=coordinates,
        elements=elements,
        u=u,
        Phi=Phi_1,
        load_vector=load_vector
    )

    print('solving the problem...')
    for k in tqdm.tqdm(range(max_n_iteration_steps)):

        next_candidate = get_next_candidate(
            coordinates=coordinates,
            elements=elements,
            current_iterate=current_iterate,
            free_nodes=free_nodes,
            load_vector=load_vector,
            n_vertices=n_vertices,
            stiffness_matrix=stiffness_matrix,
            dt=dt)

        grad_energy = get_grad_energy(
            coordinates=coordinates,
            elements=elements,
            iterate=current_iterate,
            n_vertices=n_vertices,
            free_nodes=free_nodes,
            stiffness_matrix=stiffness_matrix,
            load_vector=load_vector)
        grad_energy_norm = norm(grad_energy)

        current_iterate = next_candidate

        # Collecting all the error estimators
        direct_error_estimators.append(
            direct_error_estimator(
                u_new=current_iterate,
                u_old=old_iterate,
                dt=dt,
                beta=beta,
                eta_m=nu_1,
                norm=norm))
        relaxation_error_estimators.append(
            relaxation_error_estimator(
                alpha=eta_c,
                eta_m=nu_1,
                beta=beta,
                dt=dt,
                grad_energy_norm=grad_energy_norm))
        euler_error_estimators_2.append(
            euler_error_estimator_2(
                u_old=old_iterate,
                u_new=current_iterate,
                alpha=eta_c,
                beta=beta,
                eta_m=nu_1,
                L=L_1,
                dt=dt,
                norm=norm))
        euler_error_estimators_3.append(
            euler_error_estimator_3(
                u_old=old_iterate,
                u_new=current_iterate,
                alpha=eta_c,
                beta=beta,
                dt=dt,
                norm=norm,
                E=E))
        euler_error_estimators_4.append(
            euler_error_estimator_4(
                u_old=old_iterate,
                u_new=current_iterate,
                alpha=eta_c,
                beta=beta,
                eta_m=nu_1,
                dt=dt,
                E=E,
                norm=norm))


        old_iterate = copy(current_iterate)
    
    direct_error_estimators = np.array(direct_error_estimators)
    relaxation_error_estimators = np.array(relaxation_error_estimators)
    euler_error_estimators_2 = np.array(euler_error_estimators_2)
    euler_error_estimators_3 = np.array(euler_error_estimators_3)
    euler_error_estimators_4 = np.array(euler_error_estimators_4)

    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams['xtick.labelsize'] = 14
    plt.rcParams['ytick.labelsize'] = 14
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['legend.fontsize'] = 16
    plt.rcParams['text.usetex'] = True

    fig, ax = plt.subplots()
    ax.set_xlabel("$\mathrm{number}~\mathrm{of}~\mathrm{iterations}$")
    ax.set_ylabel(r'$\mathrm{estimator}$')
    ax.grid(True)

    linewidth = 1.
    alpha_plot = 0.5
    ax.semilogy(direct_error_estimators, label='direct error estimator', linewidth=linewidth, alpha=alpha_plot)
    ax.semilogy(relaxation_error_estimators, label='relaxation error estimator', linewidth=4.*linewidth, alpha=1.)
    ax.semilogy(euler_error_estimators_2, label='euler error estimator 2', linewidth=linewidth, alpha=alpha_plot)
    ax.semilogy(euler_error_estimators_3, label='euler error estimator 3', linewidth=linewidth, alpha=alpha_plot)
    ax.semilogy(euler_error_estimators_4, label='euler error estimator 4', linewidth=linewidth, alpha=alpha_plot)
    ax.legend(loc='best')

    output_path = Path('plots') / Path('error_estimators.pdf')
    fig.savefig(output_path, dpi=300, bbox_inches="tight")


if __name__ == '__main__':
    main()
