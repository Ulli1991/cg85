"""Wind profiles for dwarf, low-metallicity regime.

Single-phase wind profiles for eta_E = 0.1, 9 values of eta_M.
Three panels: Adiabatic, Cooling, Cooling + Gravity.
Parameters: SFR=0.02 Msun/yr, Z=0.1*Z_solar, v_circ=40 km/s, r_star=1 kpc.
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


def run_dwarf():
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

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.subplots_adjust(right=0.88)

    for eta_M, log_eta, color in zip(eta_M_values, log_eta_M, colors):
        params = WindParameters(
            eta_E=eta_E,
            eta_M=eta_M,
            SFR=0.002 * Msun / yr,
            r_star=1 * kpc,
            metallicity=0.1,
        )
        print(f'eta_M = 10^{log_eta:.2f}: v_sonic = {params.v_sonic_expected/km_s:.0f} km/s')

        # Adiabatic
        try:
            sol = solve_wind_outward_only(params, r_max=100*kpc, n_points=500, method='RK45')
            axes[0].loglog(sol.r/kpc, sol.v/km_s, color=color, lw=1.5, rasterized=True)
            axes[0].loglog(sol.r/kpc, sol.cs/km_s, color=color, lw=0.8, ls='--', rasterized=True)
        except Exception as e:
            print(f'  Adiabatic failed: {e}')

        # Cooling
        try:
            sol = solve_wind_outward_only(
                params, r_max=100*kpc, n_points=500,
                cooling_func=cooling_wiersma09, method='Radau')
            axes[1].loglog(sol.r/kpc, sol.v/km_s, color=color, lw=1.5, rasterized=True)
            axes[1].loglog(sol.r/kpc, sol.cs/km_s, color=color, lw=0.8, ls='--', rasterized=True)
        except Exception as e:
            print(f'  Cooling failed: {e}')

        # Cooling + Gravity
        gravity = GravityParameters(v_circ=v_circ)
        try:
            sol = solve_wind_outward_only(
                params, r_max=100*kpc, n_points=500,
                cooling_func=cooling_wiersma09, gravity=gravity,
                method='Radau')
            axes[2].loglog(sol.r/kpc, sol.v/km_s, color=color, lw=1.5, rasterized=True)
            axes[2].loglog(sol.r/kpc, sol.cs/km_s, color=color, lw=0.8, ls='--', rasterized=True)
        except Exception as e:
            print(f'  Cooling+gravity failed: {e}')

    # Formatting
    titles = ['Adiabatic', 'Cooling', r'Cooling + Gravity ($v_c=40$ km/s)']
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('r [kpc]')
        ax.set_ylabel(r'$v$, $c_s$ [km/s]')
        ax.set_ylim(1, 3000)
        ax.set_xlim(0.1, 100)
        ax.tick_params(axis='both', which='both', direction='in',
                       top=True, right=True)
        ax.minorticks_on()

    axes[0].text(0.05, 0.05, r'solid: $v$' + '\n' + r'dashed: $c_s$',
                 transform=axes[0].transAxes, fontsize=9, va='bottom', ha='left',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Colorbar
    cbar_ax = fig.add_axes([0.90, 0.15, 0.02, 0.7])
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='vertical', ticks=log_eta_M)
    cbar.ax.set_yticklabels([f'{v:g}' for v in eta_M_values])
    cbar.set_label(r'$\eta_M$', fontsize=11)
    cbar.ax.tick_params(direction='in')

    fig.suptitle(r'SFR=0.002, Z=0.1 Z$_\odot$, $\eta_E=0.1$, $v_c=40$ km/s, $r_\star=1$ kpc', fontsize=13, y=0.98)
    os.makedirs('../plots', exist_ok=True)
    plt.savefig('../plots/cg85_eta01_Z01_vesc40_sfr002.pdf', dpi=150, bbox_inches='tight')
    print('\nSaved: ../plots/cg85_eta01_Z01_vesc40_sfr002.pdf')
    plt.show()


if __name__ == '__main__':
    run_dwarf()
