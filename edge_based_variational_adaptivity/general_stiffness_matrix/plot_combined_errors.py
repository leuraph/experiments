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
    args = parser.parse_args()

    path_to_relative_energy_decay_results = Path(
        args.relative_energy_decay_path)
    path_to_energy_tail_off_results = Path(
        args.energy_tail_off_path)
    path_to_default_results = Path(
        args.default_path)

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
    plt.rcParams['legend.fontsize'] = font_size
    plt.rcParams['text.usetex'] = True

    fig, ax = plt.subplots()
    ax.set_xlabel("$\mathrm{number}~\mathrm{of}~\mathrm{degrees}~\mathrm{of}~\mathrm{freedom}$")
    ax.set_ylabel("$\mathrm{energy}~\mathrm{norm}~\mathrm{error}$")
    ax.grid(True)
    ax_n_iterations = ax.twinx()
    ax_n_iterations.set_ylabel('$\mathrm{number}~\mathrm{of}~\mathrm{iterations}$')
    ax_n_iterations.tick_params(axis='y')

    # Relative Energy Decay
    # --------------------------------------------------------------------------
    color = plt.cm.Set1(0)
    ax.loglog(
            RED_dofs,
            RED_energy_norm_errors_squared,
            linestyle='-',  # continuous line
            marker='s',     # Square markers
            color=color,    # Line and marker color
            markerfacecolor='none',  # Marker fill color
            markeredgecolor=color,  # Marker outline color
            alpha=alpha_for_error_plots,       # Transparency for markers
            label='RED',
            markersize=8*paper_scaling,
            linewidth=2.0*paper_scaling)
    ax_n_iterations.plot(
        RED_dofs, RED_n_iter,
        marker='v',  # Triangle marker
        linestyle=(0, (1, 5)),
        color=color,  # Fill color (RGB tuple)
        markerfacecolor='none',  # Marker fill color
        markeredgecolor=color,  # Marker outline color
        markersize=8*paper_scaling,
        linewidth=2.0*paper_scaling,
        label='$n_{\mathrm{iterations}}$')
    # --------------------------------------------------------------------------

    # Energy Tail-Off
    # --------------------------------------------------------------------------
    color = plt.cm.Set1(1)
    ax.loglog(
            ETO_dofs,
            ETO_energy_norm_errors_squared,
            linestyle='-',  # continuous line
            marker='o',     # Square markers
            color=color,    # Line and marker color
            markerfacecolor='none',  # Marker fill color
            markeredgecolor=color,  # Marker outline color
            alpha=alpha_for_error_plots,       # Transparency for markers
            label='ETO',
            markersize=8*paper_scaling,
            linewidth=2.0*paper_scaling)
    ax_n_iterations.plot(
        ETO_dofs, ETO_n_iter,
        marker='v',  # Triangle marker
        linestyle=(0, (1, 5)),
        color=color,  # Fill color (RGB tuple)
        markerfacecolor='none',  # Marker fill color
        markeredgecolor=color,  # Marker outline color
        markersize=8*paper_scaling,
        linewidth=2.0*paper_scaling,
        label='$n_{\mathrm{iterations}}$')
    # --------------------------------------------------------------------------
    
    # Default
    # --------------------------------------------------------------------------
    color = plt.cm.Set1(2)
    ax.loglog(
            D_dofs,
            D_energy_norm_errors_squared,
            linestyle='-',  # continuous line
            marker='v',     # Square markers
            color=color,    # Line and marker color
            markerfacecolor='none',  # Marker fill color
            markeredgecolor=color,  # Marker outline color
            alpha=alpha_for_error_plots,       # Transparency for markers
            label='D',
            markersize=8*paper_scaling,
            linewidth=2.0*paper_scaling)
    ax_n_iterations.plot(
        D_dofs, D_n_iter,
        marker='v',  # Triangle marker
        linestyle=(0, (1, 5)),
        color=color,  # Fill color (RGB tuple)
        markerfacecolor='none',  # Marker fill color
        markeredgecolor=color,  # Marker outline color
        markersize=8*paper_scaling,
        linewidth=2.0*paper_scaling,
        label='$n_{\mathrm{iterations}}$')
    # --------------------------------------------------------------------------
    
    # Put a legend above current axis
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.2),
        fancybox=True, shadow=False, ncol=2)

    plt.show()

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
