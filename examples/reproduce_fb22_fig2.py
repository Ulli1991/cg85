"""Reproduce Fielding & Bryan (2022) Figure 2.

Single-phase wind profiles for eta_E = 1, 9 values of eta_M.
Three panels: Adiabatic, Cooling, Cooling + Gravity.
Parameters: SFR=20 Msun/yr, Z=2*Z_solar, v_circ=150 km/s, r_star=300 pc.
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


def run_fb22_fig2():
    # F&B22 parameters
    eta_E = 1.0
    log_eta_M = np.linspace(-0.5, 0.5, 9)
    eta_M_values = 10**log_eta_M

    # Colormap
    cmap = plt.cm.viridis
    delta = (log_eta_M[1] - log_eta_M[0]) / 2
    bounds = np.concatenate([[log_eta_M[0] - delta],
                             log_eta_M[:-1] + delta,
                             [log_eta_M[-1] + delta]])
    norm = BoundaryNorm(bounds, cmap.N)
    colors = [cmap(norm(x)) for x in log_eta_M]

    v_circ = 150 * np.sqrt(2) * km_s

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.subplots_adjust(right=0.88)

    for eta_M, log_eta, color in zip(eta_M_values, log_eta_M, colors):
        params = WindParameters(
            eta_E=eta_E,
            eta_M=eta_M,
            SFR=20.0 * Msun / yr,
            r_star=300 * pc,
            metallicity=1.0,
        )
        print(f'eta_M = 10^{log_eta:.2f}: v_sonic = {params.v_sonic_expected/km_s:.0f} km/s')

        # Adiabatic
        try:
            sol = solve_wind_outward_only(params, r_max=100*kpc, n_points=500, method='RK45')
            axes[0].loglog(sol.r/kpc, sol.v/km_s, color=color, lw=1.5)
            axes[0].loglog(sol.r/kpc, sol.cs/km_s, color=color, lw=0.8, ls=':')
        except Exception as e:
            print(f'  Adiabatic failed: {e}')

        # Cooling
        try:
            sol = solve_wind_outward_only(
                params, r_max=100*kpc, n_points=500,
                cooling_func=cooling_wiersma09, T_floor=1e4, method='Radau')
            axes[1].loglog(sol.r/kpc, sol.v/km_s, color=color, lw=1.5)
            axes[1].loglog(sol.r/kpc, sol.cs/km_s, color=color, lw=0.8, ls=':')
        except Exception as e:
            print(f'  Cooling failed: {e}')

        # Cooling + Gravity
        gravity = GravityParameters(v_circ=v_circ)
        try:
            sol = solve_wind_outward_only(
                params, r_max=100*kpc, n_points=500,
                cooling_func=cooling_wiersma09, gravity=gravity,
                T_floor=1e4, method='Radau')
            axes[2].loglog(sol.r/kpc, sol.v/km_s, color=color, lw=1.5)
            axes[2].loglog(sol.r/kpc, sol.cs/km_s, color=color, lw=0.8, ls=':')
        except Exception as e:
            print(f'  Cooling+gravity failed: {e}')

    # Formatting
    titles = ['Adiabatic', 'Cooling', r'Cooling + Gravity ($v_c=150\sqrt{2}$ km/s)']
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('r [kpc]')
        ax.set_ylabel(r'$v$, $c_s$ [km/s]')
        ax.set_ylim(1, 3000)
        ax.set_xlim(0.1, 100)
        ax.tick_params(axis='both', which='both', direction='in',
                       top=True, right=True)
        ax.minorticks_on()

    axes[0].text(0.05, 0.05, r'solid: $v$' + '\n' + r'dotted: $c_s$',
                 transform=axes[0].transAxes, fontsize=9, va='bottom', ha='left',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Colorbar
    cbar_ax = fig.add_axes([0.90, 0.15, 0.02, 0.7])
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='vertical', ticks=log_eta_M)
    cbar.set_label(r'$\log_{10}(\eta_M)$', fontsize=11)
    cbar.ax.tick_params(direction='in')

    fig.suptitle(r'SFR=20, Z=Z$_\odot$, $\eta_E=1$', fontsize=13, y=0.98)
    os.makedirs('../plots', exist_ok=True)
    plt.savefig('../plots/fb22_fig2.png', dpi=150, bbox_inches='tight')
    print('\nSaved: ../plots/fb22_fig2.png')
    plt.show()


if __name__ == '__main__':
    run_fb22_fig2()
