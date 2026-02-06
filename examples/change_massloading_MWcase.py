"""Wind profiles for Milky Way-like regime — varying eta_M.

Single-phase wind profiles for eta_E = 1, 9 values of eta_M.
Three panels: Adiabatic, Cooling, Cooling + Gravity.
Includes subsonic solution inside r_star with shaded injection region.
Parameters: SFR=20 Msun/yr, Z=Z_solar, v_circ=220 km/s, r_star=300 pc.
"""

import os
import sys
sys.path.insert(0, '..')

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.cm import ScalarMappable
from scipy.integrate import solve_ivp

from cg85 import WindParameters, GravityParameters
from cg85.single_phase.solver import solve_wind_outward_only
from cg85.single_phase.sonic_point import compute_sonic_point, sonic_point_taylor_expansion
from cg85.single_phase.odes import wind_odes, wind_odes_simple
from cg85.physics.cooling import cooling_wiersma09
from cg85 import pc, kpc, km_s, Msun, yr


def solve_inward(params, r_min=1*pc, n_points=200, gravity=None,
                 cooling_func=None, fb22_mode=True):
    """Integrate subsonic branch inward from sonic point."""
    r_sonic, v_sonic, rho_sonic, P_sonic = compute_sonic_point(params)

    eps = 1e-4
    r_start = r_sonic * (1 - eps)
    v_start, rho_start, P_start = sonic_point_taylor_expansion(
        params, r_start, 'inward')

    if gravity is not None or cooling_func is not None:
        def ode_func(r, state):
            return wind_odes(r, state, params, gravity, cooling_func,
                             fb22_mode=fb22_mode)
    else:
        def ode_func(r, state):
            return wind_odes_simple(r, state, params)

    def negative_values(r, state):
        return min(state) - 1e-30
    negative_values.terminal = True

    r_eval = np.geomspace(r_start, r_min, n_points)

    sol = solve_ivp(
        ode_func, (r_start, r_min),
        [v_start, rho_start, P_start],
        method='RK45', t_eval=r_eval,
        rtol=1e-6, atol=1e-10,
        events=[negative_values],
    )

    # Prepend the sonic point itself
    r = np.concatenate([[r_sonic], sol.t])
    v = np.concatenate([[v_sonic], sol.y[0]])
    rho = np.concatenate([[rho_sonic], sol.y[1]])
    P = np.concatenate([[P_sonic], sol.y[2]])
    cs = np.sqrt(params.gamma * P / rho)

    return r, v, rho, P, cs


def run():
    eta_E = 1.0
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

    v_circ = 220 * km_s
    r_star = 300 * pc

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.subplots_adjust(right=0.88)

    # Shade injection region
    for ax in axes:
        ax.axvspan(ax.get_xlim()[0], r_star/kpc, color='grey', alpha=0.15, zorder=0)
        ax.axvline(r_star/kpc, color='grey', ls='-', lw=0.6, zorder=0)

    for eta_M, log_eta, color in zip(eta_M_values, log_eta_M, colors):
        params = WindParameters(
            eta_E=eta_E,
            eta_M=eta_M,
            SFR=20 * Msun / yr,
            r_star=r_star,
            metallicity=1.0,
        )
        print(f'eta_M = 10^{log_eta:.2f}: v_sonic = {params.v_sonic_expected/km_s:.0f} km/s')

        # --- Adiabatic ---
        try:
            sol = solve_wind_outward_only(params, r_max=100*kpc, n_points=500, method='RK45')
            axes[0].loglog(sol.r/kpc, sol.v/km_s, color=color, lw=1.5, rasterized=True)
            axes[0].loglog(sol.r/kpc, sol.cs/km_s, color=color, lw=0.8, ls='--', rasterized=True)
            # Inward (subsonic) branch
            r_in, v_in, _, _, cs_in = solve_inward(params, r_min=1*pc, n_points=200)
            axes[0].loglog(r_in/kpc, v_in/km_s, color=color, lw=1.5, rasterized=True)
            axes[0].loglog(r_in/kpc, cs_in/km_s, color=color, lw=0.8, ls='--', rasterized=True)
        except Exception as e:
            print(f'  Adiabatic failed: {e}')

        # --- Cooling ---
        try:
            sol = solve_wind_outward_only(
                params, r_max=100*kpc, n_points=500,
                cooling_func=cooling_wiersma09, method='Radau')
            axes[1].loglog(sol.r/kpc, sol.v/km_s, color=color, lw=1.5, rasterized=True)
            axes[1].loglog(sol.r/kpc, sol.cs/km_s, color=color, lw=0.8, ls='--', rasterized=True)
            # Inward branch (adiabatic inside injection region, matching F&B22)
            r_in, v_in, _, _, cs_in = solve_inward(params, r_min=1*pc, n_points=200)
            axes[1].loglog(r_in/kpc, v_in/km_s, color=color, lw=1.5, rasterized=True)
            axes[1].loglog(r_in/kpc, cs_in/km_s, color=color, lw=0.8, ls='--', rasterized=True)
        except Exception as e:
            print(f'  Cooling failed: {e}')

        # --- Cooling + Gravity ---
        gravity = GravityParameters(v_circ=v_circ)
        try:
            sol = solve_wind_outward_only(
                params, r_max=100*kpc, n_points=500,
                cooling_func=cooling_wiersma09, gravity=gravity,
                method='Radau')
            axes[2].loglog(sol.r/kpc, sol.v/km_s, color=color, lw=1.5, rasterized=True)
            axes[2].loglog(sol.r/kpc, sol.cs/km_s, color=color, lw=0.8, ls='--', rasterized=True)
            # Inward branch
            r_in, v_in, _, _, cs_in = solve_inward(params, r_min=1*pc, n_points=200,
                                                    gravity=gravity)
            axes[2].loglog(r_in/kpc, v_in/km_s, color=color, lw=1.5, rasterized=True)
            axes[2].loglog(r_in/kpc, cs_in/km_s, color=color, lw=0.8, ls='--', rasterized=True)
        except Exception as e:
            print(f'  Cooling+gravity failed: {e}')

    # Formatting
    titles = ['Adiabatic', 'Cooling', r'Cooling + Gravity ($v_c=220$ km/s)']
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('r [kpc]')
        ax.set_ylabel(r'$v$, $c_s$ [km/s]')
        ax.set_ylim(1, 3000)
        ax.set_xlim(1e-3, 100)
        ax.tick_params(axis='both', which='both', direction='in',
                       top=True, right=True)
        ax.minorticks_on()
        # Re-shade after setting xlim
        ax.axvspan(1e-3, r_star/kpc, color='grey', alpha=0.15, zorder=0)
        ax.axvline(r_star/kpc, color='grey', ls='-', lw=0.6, zorder=0)

    axes[0].text(0.05, 0.05, r'solid: $v$' + '\n' + r'dashed: $c_s$',
                 transform=axes[0].transAxes, fontsize=9, va='bottom', ha='left',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Label injection region
    axes[0].text(r_star/kpc * 0.4, 2200, r'$r < r_\star$', fontsize=8,
                 color='grey', ha='center')

    # Colorbar
    cbar_ax = fig.add_axes([0.90, 0.15, 0.02, 0.7])
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='vertical', ticks=log_eta_M)
    cbar.ax.set_yticklabels([f'{v:g}' for v in eta_M_values])
    cbar.set_label(r'$\eta_M$', fontsize=11)
    cbar.ax.tick_params(direction='in')

    fig.suptitle(r'SFR=20, Z=Z$_\odot$, $\eta_E=1$, $v_c=220$ km/s, $r_\star=300$ pc',
                 fontsize=13, y=0.98)
    os.makedirs('../plots', exist_ok=True)
    plt.savefig('../plots/cg85_etaE1_Z01_vc220_MW.pdf', dpi=150, bbox_inches='tight')
    print('\nSaved: ../plots/cg85_etaE1_Z01_vc220_MW.pdf')
    plt.show()


if __name__ == '__main__':
    run()
