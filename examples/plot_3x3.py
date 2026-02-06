"""3x3 wind profile plot for dwarf, low-metallicity regime.

Rows: density (n_H), pressure (P/k_B), Mach number.
Columns: Adiabatic, Cooling, Cooling + Gravity.
Parameters: SFR=0.02 Msun/yr, Z=0.1*Z_solar, eta_E=0.1, v_circ=40 km/s, r_star=1 kpc.
"""

import os
import sys
sys.path.insert(0, '..')

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.cm import ScalarMappable

from cg85 import WindParameters, GravityParameters
from cg85.single_phase.solver import solve_wind_outward_only
from cg85.physics.cooling import cooling_wiersma09
from cg85 import pc, kpc, km_s, Msun, yr
from cg85.constants import kb, mp

# Mean mass per hydrogen atom (X=0.76)
muH = 1.0 / 0.76


def run():
    eta_E = 0.1
    eta_M_values = np.array([0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 50])
    log_eta_M = np.log10(eta_M_values)

    # Colormap
    cmap = plt.cm.viridis
    midpoints = 0.5 * (log_eta_M[:-1] + log_eta_M[1:])
    bounds = np.concatenate([[log_eta_M[0] - (midpoints[0] - log_eta_M[0])],
                             midpoints,
                             [log_eta_M[-1] + (log_eta_M[-1] - midpoints[-1])]])
    norm = BoundaryNorm(bounds, cmap.N)
    colors = [cmap(norm(x)) for x in log_eta_M]

    v_circ = 40 * km_s

    # 3x3: rows = (n_H, P/k_B, Mach), columns = (adiabatic, cooling, cool+grav)
    fig, axes = plt.subplots(3, 3, figsize=(14, 12), sharex=True)
    fig.subplots_adjust(right=0.88, hspace=0.08, wspace=0.3)

    for eta_M, log_eta, color in zip(eta_M_values, log_eta_M, colors):
        params = WindParameters(
            eta_E=eta_E,
            eta_M=eta_M,
            SFR=0.002 * Msun / yr,
            r_star=1 * kpc,
            metallicity=0.1,
        )
        print(f'eta_M = 10^{log_eta:.2f}: v_sonic = {params.v_sonic_expected/km_s:.0f} km/s')

        def plot_sol(sol, col):
            r_kpc = sol.r / kpc
            nH = sol.rho / (muH * mp)
            PkB = sol.P / kb
            axes[0, col].loglog(r_kpc, nH, color=color, lw=1.5, rasterized=True)
            axes[1, col].loglog(r_kpc, PkB, color=color, lw=1.5, rasterized=True)
            axes[2, col].loglog(r_kpc, sol.Mach, color=color, lw=1.5, rasterized=True)

        # Adiabatic
        try:
            sol = solve_wind_outward_only(params, r_max=100*kpc, n_points=500, method='RK45')
            plot_sol(sol, 0)
        except Exception as e:
            print(f'  Adiabatic failed: {e}')

        # Cooling
        try:
            sol = solve_wind_outward_only(
                params, r_max=100*kpc, n_points=500,
                cooling_func=cooling_wiersma09, method='Radau')
            plot_sol(sol, 1)
        except Exception as e:
            print(f'  Cooling failed: {e}')

        # Cooling + Gravity
        gravity = GravityParameters(v_circ=v_circ)
        try:
            sol = solve_wind_outward_only(
                params, r_max=100*kpc, n_points=500,
                cooling_func=cooling_wiersma09, gravity=gravity,
                method='Radau')
            plot_sol(sol, 2)
        except Exception as e:
            print(f'  Cooling+gravity failed: {e}')

    # Column titles
    col_titles = ['Adiabatic', 'Cooling', r'Cooling + Gravity ($v_c=40$ km/s)']
    for j, title in enumerate(col_titles):
        axes[0, j].set_title(title, fontsize=12)

    # Row y-labels
    row_labels = [r'$n_H$ [cm$^{-3}$]', r'$P/k_B$ [K cm$^{-3}$]', r'Mach number']
    for i, label in enumerate(row_labels):
        axes[i, 0].set_ylabel(label, fontsize=11)

    # x-axis labels only on bottom row
    for j in range(3):
        axes[2, j].set_xlabel('r [kpc]')

    # Formatting
    for ax in axes.flat:
        ax.set_xlim(0.1, 100)
        ax.tick_params(axis='both', which='both', direction='in',
                       top=True, right=True)
        ax.minorticks_on()

    # Mach=1 reference line
    for j in range(3):
        axes[2, j].axhline(1, color='grey', ls=':', lw=0.8, zorder=0)

    # Colorbar
    cbar_ax = fig.add_axes([0.90, 0.08, 0.02, 0.85])
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='vertical', ticks=log_eta_M)
    cbar.ax.set_yticklabels([f'{v:g}' for v in eta_M_values])
    cbar.set_label(r'$\eta_M$', fontsize=11)
    cbar.ax.tick_params(direction='in')

    fig.suptitle(r'SFR=0.002, Z=0.1 Z$_\odot$, $\eta_E=0.1$, $v_c=40$ km/s, $r_\star=1$ kpc',
                 fontsize=13, y=0.98)
    os.makedirs('../plots', exist_ok=True)
    plt.savefig('../plots/cg85_3x3_nH_P_Mach.pdf', dpi=150, bbox_inches='tight')
    print('\nSaved: ../plots/cg85_3x3_nH_P_Mach.pdf')
    plt.show()


if __name__ == '__main__':
    run()
