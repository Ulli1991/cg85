"""Reproduce F&B22 Figure 2 using their code directly.

Uses Fielding & Bryan (2022) Multiphase_Wind_Evo with eta_m_cold=0
(no cold clouds = single-phase wind with cooling and gravity).

Three panels: Adiabatic, Cooling, Cooling + Gravity.
Parameters: SFR=20 Msun/yr, Z=2*Z_solar, v_circ=150 km/s, r_star=300 pc, eta_E=1.
"""

import numpy as np
import h5py
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.cm import ScalarMappable
from scipy import interpolate
from scipy.integrate import solve_ivp

# ============================================================
# F&B22 constants (copied verbatim)
# ============================================================
gamma   = 5/3.
kb      = 1.3806488e-16
mp      = 1.67373522381e-24
km      = 1e5
yr      = 3.1536e7
Myr     = 3.1536e13
pc      = 3.086e18
kpc     = 1.0e3 * pc
Msun    = 2.e33
mu      = 0.62
muH     = 1/0.75
Z_solar = 0.02

# ============================================================
# F&B22 cooling tables (copied verbatim)
# ============================================================
Cooling_File = "../CoolingTables/z_0.000.hdf5"
f            = h5py.File(Cooling_File, 'r')
i_X_He       = -3
Metal_free   = f.get('Metal_free')
Total_Metals = f.get('Total_Metals')
log_Tbins    = np.array(np.log10(Metal_free['Temperature_bins']))
log_nHbins   = np.array(np.log10(Metal_free['Hydrogen_density_bins']))
Cooling_Metal_free   = np.array(Metal_free['Net_Cooling'])[i_X_He]
Cooling_Total_Metals = np.array(Total_Metals['Net_cooling'])
HHeCooling           = interpolate.RectBivariateSpline(log_Tbins, log_nHbins, Cooling_Metal_free)
ZCooling             = interpolate.RectBivariateSpline(log_Tbins, log_nHbins, Cooling_Total_Metals)
f.close()
Zs         = np.logspace(-2, 1, 31)
Lambda_tab = np.array([[[HHeCooling.ev(lT, ln) + Z*ZCooling.ev(lT, ln)
                         for Z in Zs] for lT in log_Tbins] for ln in log_nHbins])
Lambda_z0  = interpolate.RegularGridInterpolator(
    (log_nHbins, log_Tbins, Zs), Lambda_tab, bounds_error=False, fill_value=-1e-30)

def Lambda_P_rho(P, rho, metallicity):
    nH = rho / (muH * mp)
    T  = P/kb / (rho/(mu*mp))
    if nH > 0.9:
        nH = 0.9
    return Lambda_z0((np.log10(nH), np.log10(T), metallicity))
Lambda_P_rho = np.vectorize(Lambda_P_rho)

def tcool_P(T, P, metallicity):
    T = np.where(T > 10**8.98, 10**8.98, T)
    T = np.where(T < 10**2, 10**2, T)
    nH_actual = P/T*(mu/muH)
    nH = np.where(nH_actual > 1, 1, nH_actual)
    nH = np.where(nH < 10**-8, 10**-8, nH)
    return (1./(gamma-1.)) * (muH/mu) * kb * T / (
        nH_actual * Lambda_z0((np.log10(nH), np.log10(T), metallicity)))

# ============================================================
# F&B22 global parameters (will be modified per run)
# ============================================================
# These are module-level globals that F&B22 ODE functions reference
E_SN    = 1e51
mstar   = 100 * Msun
M_cloud_min = 1e-2 * Msun
half_opening_angle = np.pi/2
Omwind  = 4*np.pi*(1.0 - np.cos(half_opening_angle))
epsilon = 1e-5
T_cloud = 1e4

# Model choices (F&B22 defaults)
CoolingAreaChiPower       = 0.5
ColdTurbulenceChiPower    = -0.5
TurbulentVelocityChiPower = 0.0
Mdot_coefficient          = 1.0/3.0
drag_coeff                = 0.5
f_turb0                   = 10**-1.0

# Cold cloud injection (irrelevant when eta_m_cold=0, but must exist)
cold_cloud_injection_radial_power  = np.inf
cold_cloud_injection_radial_extent = 1.33  # will be multiplied by r_sonic

# Globals modified per run
Cooling_Factor = 1.0
v_circ0        = 0.0
r_sonic        = 300 * pc
Edot_per_Vol   = 0.0
Mdot_per_Vol   = 0.0
Ndot_cloud_init = 0.0  # NO CLOUDS


# ============================================================
# F&B22 ODE functions (copied verbatim)
# ============================================================
def Multiphase_Wind_Evo(r, state):
    v_wind     = state[0]
    rho_wind   = state[1]
    Pressure   = state[2]
    rhoZ_wind  = state[3]
    M_cloud    = state[4]
    v_cloud    = state[5]
    Z_cloud    = state[6]

    cs_sq_wind   = (gamma*Pressure/rho_wind)
    Mach_sq_wind = (v_wind**2 / cs_sq_wind)
    Z_wind       = rhoZ_wind/rho_wind
    vc           = v_circ0 * np.where(r < r_sonic, r/r_sonic, 1.0)

    Edot_SN = Edot_per_Vol * np.where(Mach_sq_wind < 1, 1.0, 0.0)
    Mdot_SN = Mdot_per_Vol * np.where(Mach_sq_wind < 1, 1.0, 0.0)

    Ndot_cloud = Ndot_cloud_init * np.where(
        r < cold_cloud_injection_radial_extent,
        (r/cold_cloud_injection_radial_extent)**cold_cloud_injection_radial_power, 1.0)
    number_density_cloud = Ndot_cloud/(Omwind * v_cloud * r**2)
    cs_cl_sq = gamma * kb*T_cloud/(mu*mp)

    rho_cloud = Pressure * (mu*mp) / (kb*T_cloud)
    chi       = rho_cloud / rho_wind
    r_cloud   = (M_cloud / (4*np.pi/3. * rho_cloud))**(1/3.)
    v_rel     = (v_wind - v_cloud)
    v_turb    = f_turb0 * v_rel * chi**TurbulentVelocityChiPower
    T_wind    = Pressure/kb * (mu*mp/rho_wind)
    T_mix     = (T_wind*T_cloud)**0.5
    Z_mix     = (Z_wind*Z_cloud)**0.5
    t_cool_layer = tcool_P(T_mix, Pressure/kb, Z_mix/Z_solar)[()]
    t_cool_layer = np.where(t_cool_layer < 0, 1e10*Myr, t_cool_layer)
    ksi       = r_cloud / (v_turb * t_cool_layer)
    AreaBoost = chi**CoolingAreaChiPower
    v_turb_cold = v_turb * chi**ColdTurbulenceChiPower
    Mdot_grow = Mdot_coefficient * 3.0 * M_cloud * v_turb * AreaBoost / (r_cloud * chi) * np.where(ksi < 1, ksi**0.5, ksi**0.25)
    Mdot_loss = Mdot_coefficient * 3.0 * M_cloud * v_turb_cold / r_cloud
    Mdot_cloud = np.where(M_cloud > M_cloud_min, Mdot_grow - Mdot_loss, 0)

    drhodt       = (number_density_cloud * Mdot_cloud)
    drhodt_plus  = (number_density_cloud * Mdot_loss)
    drhodt_minus = (number_density_cloud * Mdot_grow)

    p_dot_drag = 0.5 * drag_coeff * rho_wind * np.pi * v_rel**2 * r_cloud**2 * np.where(M_cloud > M_cloud_min, 1, 0)
    dpdt_drag  = (number_density_cloud * p_dot_drag)

    e_dot_cool = 0.0 if (Cooling_Factor == 0) else (rho_wind/(muH*mp))**2 * Lambda_P_rho(Pressure, rho_wind, Z_wind/Z_solar)

    drhoZdt = -1.0 * (number_density_cloud * (Z_wind*Mdot_grow + Z_cloud*Mdot_loss))

    # velocity
    dv_dr  = 2/Mach_sq_wind
    dv_dr += -(vc/v_wind)**2
    dv_dr += drhodt_minus/(rho_wind*v_wind/r) * (1/Mach_sq_wind)
    dv_dr += -drhodt_plus/(rho_wind*v_wind/r) * (1/Mach_sq_wind)
    dv_dr += -drhodt_plus/(rho_wind*v_wind/r) * v_rel/v_wind
    dv_dr += -drhodt_plus/(rho_wind*v_wind/r) * (gamma-1)/2.*(v_rel/v_wind)**2
    dv_dr += -drhodt_plus/(rho_wind*v_wind/r) * (-(cs_sq_wind - cs_cl_sq)/v_wind**2)
    dv_dr += (gamma-1)*e_dot_cool/(rho_wind*v_wind**3/r)
    dv_dr += -(gamma-1)*dpdt_drag*v_rel/(rho_wind*v_wind**3/r)
    dv_dr += -dpdt_drag/(rho_wind*v_wind**2/r)
    dv_dr *= (v_wind/r)/(1.0-(1.0/Mach_sq_wind))

    # density
    drho_dr  = -2
    drho_dr += (vc/v_wind)**2
    drho_dr += -drhodt_minus/(rho_wind*v_wind/r)
    drho_dr += drhodt_plus/(rho_wind*v_wind/r)
    drho_dr += drhodt_plus/(rho_wind*v_wind/r) * v_rel/v_wind
    drho_dr += drhodt_plus/(rho_wind*v_wind/r) * (gamma-1)/2.*(v_rel/v_wind)**2
    drho_dr += drhodt_plus/(rho_wind*v_wind/r) * (-(cs_sq_wind - cs_cl_sq)/v_wind**2)
    drho_dr += -(gamma-1)*e_dot_cool/(rho_wind*v_wind**3/r)
    drho_dr += (gamma-1)*dpdt_drag*v_rel/(rho_wind*v_wind**3/r)
    drho_dr += dpdt_drag/(rho_wind*v_wind**2/r)
    drho_dr *= (rho_wind/r)/(1.0-(1.0/Mach_sq_wind))

    # pressure
    dP_dr  = -2
    dP_dr += (vc/v_wind)**2
    dP_dr += -drhodt_minus/(rho_wind*v_wind/r)
    dP_dr += drhodt_plus/(rho_wind*v_wind/r)
    dP_dr += drhodt_plus/(rho_wind*v_wind/r) * v_rel/v_wind
    dP_dr += drhodt_plus/(rho_wind*v_wind/r) * (gamma-1)/2.*(v_rel**2 / cs_sq_wind)
    dP_dr += drhodt_plus/(rho_wind*v_wind/r) * (-(cs_sq_wind - cs_cl_sq)/cs_sq_wind)
    dP_dr += -(gamma-1)*e_dot_cool/(rho_wind*v_wind*cs_sq_wind/r)
    dP_dr += (gamma-1)*dpdt_drag*v_rel/(rho_wind*v_wind*cs_sq_wind/r)
    dP_dr += dpdt_drag/(rho_wind*v_wind**2/r)
    dP_dr *= (Pressure/r)*gamma/(1.0-(1.0/Mach_sq_wind))

    drhoZ_dr = drho_dr*(rhoZ_wind/rho_wind) + (rhoZ_wind/r) * drhodt_plus/(rho_wind*v_wind/r) * (Z_cloud/Z_wind - 1)

    dM_cloud_dr = Mdot_cloud/v_cloud
    dv_cloud_dr = (p_dot_drag + v_rel*Mdot_grow - M_cloud * vc**2/r) / (M_cloud * v_cloud) * np.where(M_cloud > M_cloud_min, 1, 0)
    dZ_cloud_dr = (Z_wind - Z_cloud) * Mdot_grow / (M_cloud * v_cloud) * np.where(M_cloud > M_cloud_min, 1, 0)

    return np.r_[dv_dr, drho_dr, dP_dr, drhoZ_dr, dM_cloud_dr, dv_cloud_dr, dZ_cloud_dr]


def Single_Phase_Wind_Evo(r, state):
    v_wind   = state[0]
    rho_wind = state[1]
    Pressure = state[2]

    cs_sq_wind   = (gamma*Pressure/rho_wind)
    Mach_sq_wind = (v_wind**2 / cs_sq_wind)

    Edot_SN = Edot_per_Vol * np.where(r < r_sonic, 1.0, 0.0)
    Mdot_SN = Mdot_per_Vol * np.where(r < r_sonic, 1.0, 0.0)

    drhodt = Mdot_SN
    dedt   = Edot_SN

    dv_dr   = (v_wind/r)/(1.0-(1.0/Mach_sq_wind)) * (
        2.0/Mach_sq_wind - 1/(rho_wind*v_wind/r) * (drhodt*(gamma+1)/2. + (gamma-1)*dedt/v_wind**2))
    drho_dr = (rho_wind/r)/(1.0-(1.0/Mach_sq_wind)) * (
        -2.0 + 1/(rho_wind*v_wind/r) * (drhodt*(gamma+3)/2. + (gamma-1)*dedt/v_wind**2 - drhodt/Mach_sq_wind))
    dP_dr   = (Pressure/r)*gamma/(1.0-(1.0/Mach_sq_wind)) * (
        -2.0 + 1/(rho_wind*v_wind/r) * (drhodt + drhodt * (gamma-1)/2.*Mach_sq_wind + (gamma-1)*Mach_sq_wind*dedt/v_wind**2))

    return np.r_[dv_dr, drho_dr, dP_dr]


# ============================================================
# Integration helper
# ============================================================
def solve_fb22(eta_M, eta_E, SFR, Z_wind_init_solar, r_sonic_pc,
               use_cooling, use_gravity_vcirc, r_max_kpc=100):
    """Integrate F&B22 ODE outward from sonic point.

    Returns (r, v, cs) arrays.
    """
    global v_circ0, r_sonic, Edot_per_Vol, Mdot_per_Vol, Cooling_Factor
    global Ndot_cloud_init, cold_cloud_injection_radial_extent

    # Set globals
    r_sonic = r_sonic_pc * pc
    Mdot = eta_M * SFR
    Edot = eta_E * (E_SN / mstar) * SFR
    Edot_per_Vol = Edot / (4/3. * np.pi * r_sonic**3)
    Mdot_per_Vol = Mdot / (4/3. * np.pi * r_sonic**3)
    Cooling_Factor = 1.0 if use_cooling else 0.0
    v_circ0 = use_gravity_vcirc
    Ndot_cloud_init = 0.0  # no cold clouds
    cold_cloud_injection_radial_extent = 1.33 * r_sonic

    Z_wind_init = Z_wind_init_solar * Z_solar

    # Sonic point (F&B22 exact)
    Mach0 = 1.0 + epsilon
    v0    = np.sqrt(Edot/Mdot) * (1/((gamma-1)*Mach0) + 1/2.)**(-1/2.)
    rho0  = Mdot / (Omwind * r_sonic**2 * v0)
    P0    = rho0 * v0**2 / Mach0**2 / gamma

    if not use_cooling and use_gravity_vcirc == 0:
        # Adiabatic: use Single_Phase_Wind_Evo
        dv_dr0, drho_dr0, dP_dr0 = Single_Phase_Wind_Evo(r_sonic, np.r_[v0, rho0, P0])
        dlogvdlogr   = dv_dr0 * r_sonic/v0
        dlogrhodlogr = drho_dr0 * r_sonic/rho0
        dlogPdlogr   = dP_dr0 * r_sonic/P0
        dlogr0       = 1e-8

        v0_sup   = 10**(np.log10(v0) + dlogvdlogr * dlogr0)
        rho0_sup = 10**(np.log10(rho0) + dlogrhodlogr * dlogr0)
        P0_sup   = 10**(np.log10(P0) + dlogPdlogr * dlogr0)

        r_start = 10**(np.log10(r_sonic) + dlogr0)
        r_end   = r_max_kpc * kpc

        r_eval = np.geomspace(r_start, r_end, 500)
        sol = solve_ivp(
            Single_Phase_Wind_Evo, [r_start, r_end],
            np.r_[v0_sup, rho0_sup, P0_sup],
            t_eval=r_eval, rtol=1e-10, atol=1e-30)

        r_arr = np.concatenate([[r_sonic], sol.t])
        v_arr = np.concatenate([[v0], sol.y[0]])
        rho_arr = np.concatenate([[rho0], sol.y[1]])
        P_arr = np.concatenate([[P0], sol.y[2]])

    else:
        # Cooling and/or gravity: use Multiphase_Wind_Evo with no clouds
        # Step into supersonic regime using Single_Phase_Wind_Evo gradients
        dv_dr0, drho_dr0, dP_dr0 = Single_Phase_Wind_Evo(r_sonic, np.r_[v0, rho0, P0])
        dlogvdlogr   = dv_dr0 * r_sonic/v0
        dlogrhodlogr = drho_dr0 * r_sonic/rho0
        dlogPdlogr   = dP_dr0 * r_sonic/P0
        dlogr0       = 1e-8

        v0_sup   = 10**(np.log10(v0) + dlogvdlogr * dlogr0)
        rho0_sup = 10**(np.log10(rho0) + dlogrhodlogr * dlogr0)
        P0_sup   = 10**(np.log10(P0) + dlogPdlogr * dlogr0)
        rhoZ0_sup = rho0_sup * Z_wind_init

        # Dummy cloud ICs (won't evolve since Ndot_cloud_init=0)
        M_cloud_init = 1e3 * Msun
        v_cloud_init = 10**1.5 * km
        Z_cloud_init = 1.0 * Z_solar

        r_start = 10**(np.log10(r_sonic) + dlogr0)
        r_end   = r_max_kpc * kpc

        ic = np.r_[v0_sup, rho0_sup, P0_sup, rhoZ0_sup,
                   M_cloud_init, v_cloud_init, Z_cloud_init]

        r_eval = np.geomspace(r_start, r_end, 500)

        def neg_values(r, state):
            return min(state[0], state[1], state[2]) - 1e-30
        neg_values.terminal = True

        sol = solve_ivp(
            Multiphase_Wind_Evo, [r_start, r_end], ic,
            t_eval=r_eval, rtol=1e-10, atol=1e-30,
            events=[neg_values], method='Radau')

        r_arr = np.concatenate([[r_sonic], sol.t])
        v_arr = np.concatenate([[v0], sol.y[0]])
        rho_arr = np.concatenate([[rho0], sol.y[1]])
        P_arr = np.concatenate([[P0], sol.y[2]])

    cs_arr = np.sqrt(gamma * P_arr / rho_arr)
    return r_arr, v_arr, cs_arr


# ============================================================
# Main: reproduce Figure 2
# ============================================================
def main():
    eta_E = 1.0
    log_eta_M = np.linspace(-0.5, 0.5, 9)
    eta_M_values = 10**log_eta_M

    SFR = 20 * Msun / yr
    Z_wind_init_solar = 2.0
    r_sonic_pc = 300
    v_circ_val = 150e5  # 150 km/s in cm/s

    # Colormap
    cmap = plt.cm.viridis
    delta = (log_eta_M[1] - log_eta_M[0]) / 2
    bounds = np.concatenate([[log_eta_M[0] - delta],
                             log_eta_M[:-1] + delta,
                             [log_eta_M[-1] + delta]])
    norm = BoundaryNorm(bounds, cmap.N)
    colors = [cmap(norm(x)) for x in log_eta_M]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.subplots_adjust(right=0.88)

    cases = [
        ('Adiabatic',                                False, 0.0),
        ('Cooling',                                  True,  0.0),
        (r'Cooling + Gravity ($v_c=150$ km/s)',      True,  v_circ_val),
    ]

    for eta_M, log_eta, color in zip(eta_M_values, log_eta_M, colors):
        Mdot = eta_M * SFR
        Edot = eta_E * (E_SN / mstar) * SFR
        v_s = np.sqrt(Edot / (2 * Mdot))
        print(f'eta_M = 10^{log_eta:.2f}: v_sonic = {v_s/1e5:.0f} km/s')

        for ax, (title, use_cool, v_grav) in zip(axes, cases):
            try:
                r, v, cs = solve_fb22(
                    eta_M, eta_E, SFR, Z_wind_init_solar, r_sonic_pc,
                    use_cooling=use_cool, use_gravity_vcirc=v_grav)
                ax.loglog(r/kpc, v/1e5, color=color, lw=1.5)
                ax.loglog(r/kpc, cs/1e5, color=color, lw=0.8, ls=':')
            except Exception as e:
                print(f'  {title} failed: {e}')

    # Formatting
    for ax, (title, _, _) in zip(axes, cases):
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('r [kpc]')
        ax.set_ylabel(r'$v$, $c_s$ [km/s]')
        ax.set_ylim(1, 3000)
        ax.set_xlim(0.1, 100)
        ax.tick_params(axis='both', which='both', direction='in', top=True, right=True)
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

    fig.suptitle(r'F&B22 Fig 2 (from F&B22 code): SFR=20, Z=2Z$_\odot$, $\eta_E=1$',
                 fontsize=13, y=0.98)
    plt.savefig('fb22_fig2_from_fb22_code.png', dpi=150, bbox_inches='tight')
    print('\nSaved: fb22_fig2_from_fb22_code.png')
    plt.show()


if __name__ == '__main__':
    main()
