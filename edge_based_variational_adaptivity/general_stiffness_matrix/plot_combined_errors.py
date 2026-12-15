"""
This script plots the energy norm errors (squared)
\|u^\star_N - u\|_a^2
for two custom-type stopping criteria and a default-type
stopping criterion in the same figure alongside
the correspnding number of iterations needed
"""
from pathlib import Path
from typing import Tuple
import numpy as np
import matplotlib.pyplot as plt
from load_save_dumps import load_dump
import argparse
from scipy.optimize import curve_fit

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--relative-energy-decay-path", type=str, required=True,
                        help="path to the relative energy decay"
                        " stopping criterion results")
    parser.add_argument("--energy-tail-off-path", type=str, required=True,
                        help="path to the energy tail-off"
                        " stopping criterion results")
    parser.add_argument("--default-path", type=str, required=True,
                        help="path to the default stopping criterion results")
    parser.add_argument("--output-file-path", type=str, required=False,
                        default='energy_error_squared.pdf',
                        help="path to the outputted plot")
    args = parser.parse_args()

    path_to_relative_energy_decay_results = Path(
        args.relative_energy_decay_path)
    path_to_energy_tail_off_results = Path(
        args.energy_tail_off_path)
    path_to_default_results = Path(
        args.default_path)
    output_path = Path(
        args.output_file_path)

    # Reading Relative Energy-Decay (RED) Results
    # --------------------------------------------------------------------------
    RED_energy_norm_errors_squared, RED_dofs, RED_n_iter = \
        get_energy_norm_errors_squared_and_dofs(
            path_to_results=path_to_relative_energy_decay_results
        )
    # --------------------------------------------------------------------------

    # Reading Energy Tail-Off (ETO) Results
    # --------------------------------------------------------------------------
    ETO_energy_norm_errors_squared, ETO_dofs, ETO_n_iter = \
        get_energy_norm_errors_squared_and_dofs(
            path_to_results=path_to_energy_tail_off_results
        )
    # --------------------------------------------------------------------------

    # Reading Default (D) Results
    # --------------------------------------------------------------------------
    D_energy_norm_errors_squared, D_dofs, D_n_iter = \
        get_energy_norm_errors_squared_and_dofs(
            path_to_results=path_to_default_results
        )
    # --------------------------------------------------------------------------

    # Plotting
    # --------------------------------------------------------------------------
    # in the paper, we show two figures side by side
    # including a graphic of (possibly) smaller witdth than 1.0\textwidth
    # inside a minipage of (possibly) smaller width than 0.5\textwidth,
    # hence, the scaling factor:
    graphic_scaling = 0.7
    minipage_scaling = 1.0
    paper_scaling = 1/(graphic_scaling * minipage_scaling)
    alpha_for_error_plots = 0.8
    font_size = 14 * paper_scaling

    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams['xtick.labelsize'] = font_size
    plt.rcParams['ytick.labelsize'] = font_size
    plt.rcParams['axes.labelsize'] = font_size
    plt.rcParams['axes.titlesize'] = font_size
    plt.rcParams['legend.fontsize'] = 16
    plt.rcParams['text.usetex'] = True

    fig, ax = plt.subplots()
    ax.set_xlabel("$\mathrm{number}~\mathrm{of}~\mathrm{degrees}~\mathrm{of}~\mathrm{freedom}$")
    ax.set_ylabel(r"$\left\|u^{n^\star} - u\right\|_a^2$")
    ax.grid(True)
    ax_n_iterations = ax.twinx()
    ax_n_iterations.set_ylabel('$\mathrm{number}~\mathrm{of}~\mathrm{iterations}$')
    ax_n_iterations.tick_params(axis='y')

    linewidth_n_iteration = 0.5
    alpha_n_iterations = 0.5
    markersize_n_iterations = 4*paper_scaling

    # Relative Energy Decay
    # --------------------------------------------------------------------------
    color = plt.cm.Dark2(3)
    ax.loglog(
            RED_dofs,
            RED_energy_norm_errors_squared,
            linestyle='-',  # continuous line
            marker='s',     # Square markers
            color=color,    # Line and marker color
            markerfacecolor='none',  # Marker fill color
            markeredgecolor=color,  # Marker outline color
            alpha=alpha_for_error_plots,       # Transparency for markers
            label=r"$\mathrm{relative}~\mathrm{energy}~\mathrm{reduction}$",
            markersize=8*paper_scaling,
            linewidth=paper_scaling)
    
    ax_n_iterations.plot(
        RED_dofs, RED_n_iter,
        marker='o',
        markerfacecolor=color,
        markeredgecolor=color,
        color=color,
        markersize=markersize_n_iterations,
        linewidth=linewidth_n_iteration,
        alpha=alpha_n_iterations
    )
    # --------------------------------------------------------------------------

    # Energy Tail-Off
    # --------------------------------------------------------------------------
    color = plt.cm.Dark2(2)
    ax.loglog(
            ETO_dofs,
            ETO_energy_norm_errors_squared,
            linestyle='-',  # continuous line
            marker='o',     # Square markers
            color=color,    # Line and marker color
            markerfacecolor='none',  # Marker fill color
            markeredgecolor=color,  # Marker outline color
            alpha=alpha_for_error_plots,       # Transparency for markers
            label=r"$\mathrm{energy}~\mathrm{tail}-\mathrm{off}$",
            markersize=8*paper_scaling,
            linewidth=paper_scaling)
    ax_n_iterations.plot(
        ETO_dofs, ETO_n_iter,
        marker='o',
        markerfacecolor=color,
        markeredgecolor=color,
        color=color,
        markersize=markersize_n_iterations,
        linewidth=linewidth_n_iteration,
        alpha=alpha_n_iterations
    )
    # --------------------------------------------------------------------------
    
    # Default
    # --------------------------------------------------------------------------
    color = plt.cm.Dark2(0)
    ax.loglog(
            D_dofs,
            D_energy_norm_errors_squared,
            linestyle='-',  # continuous line
            marker='v',     # Square markers
            color=color,    # Line and marker color
            markerfacecolor='none',  # Marker fill color
            markeredgecolor=color,  # Marker outline color
            alpha=alpha_for_error_plots,       # Transparency for markers
            label=r"$\mathrm{default}$",
            markersize=8*paper_scaling,
            linewidth=2.0*paper_scaling)
    ax_n_iterations.plot(
        D_dofs, D_n_iter,
        marker='o',
        markerfacecolor=color,
        markeredgecolor=color,
        color=color,
        markersize=markersize_n_iterations,
        linewidth=linewidth_n_iteration,
        alpha=alpha_n_iterations
    )
    # --------------------------------------------------------------------------
    
    # plotting ideal convergence order
    # --------------------------------
    n_points_for_fit = 2
    def model(x, m):
        return -x + m
    popt, pcov = curve_fit(
        model,
        np.log(ETO_dofs[-n_points_for_fit:]),
        np.log(ETO_energy_norm_errors_squared[-n_points_for_fit:]))
    m_optimized = popt[0]
    ax.loglog(ETO_dofs[1:], np.exp(model(np.log(ETO_dofs[1:]), m_optimized)),
              color='black', linestyle='--',
              linewidth=1.5)
    # --------------------------------

    # Put a legend above current axis
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.2),
        fancybox=True, shadow=False, ncol=2)

    fig.savefig(output_path, dpi=300, bbox_inches="tight")

def get_energy_norm_errors_squared_and_dofs(
        path_to_results: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    energy_norm_errors_squared_last_iterate_to_exact = []
    n_iterations = []
    n_dofs = []

    for n_dofs_dir in path_to_results.iterdir():
        if not n_dofs_dir.is_dir():
            continue
        
        n_dof = int(n_dofs_dir.name)
        n_dofs.append(n_dof)

        path_to_energy_norm_error_squared_last_iterate_to_exact = \
            n_dofs_dir / Path(
                'energy_norm_error_squared_last_iterate_to_exact.pkl')
        path_to_n_iter = n_dofs_dir / Path('n_iterations_done.pkl')

        energy_norm_error_squared_last_iterate_to_exact = \
            load_dump(path_to_dump=path_to_energy_norm_error_squared_last_iterate_to_exact)
        n_iter = load_dump(path_to_dump=path_to_n_iter)

        energy_norm_errors_squared_last_iterate_to_exact.append(
            energy_norm_error_squared_last_iterate_to_exact)
        n_iterations.append(n_iter)
        
    energy_norm_errors_squared_last_iterate_to_exact = np.array(
        energy_norm_errors_squared_last_iterate_to_exact)
    n_iterations = np.array(n_iterations)
    n_dofs = np.array(n_dofs)

    # Sorting the Results wrt. number of degrees of freedom
    # --------------------------------------------------------------------------
    sort_n_dof = n_dofs.argsort()
    energy_norm_errors_squared_last_iterate_to_exact =\
        energy_norm_errors_squared_last_iterate_to_exact[sort_n_dof]
    n_iterations = n_iterations[sort_n_dof]
    n_dofs = n_dofs[sort_n_dof]
    # --------------------------------------------------------------------------

    return energy_norm_errors_squared_last_iterate_to_exact, \
        n_dofs, n_iterations

if __name__ == '__main__':
    main()
