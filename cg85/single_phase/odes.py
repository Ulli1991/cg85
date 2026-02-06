"""ODE system for single-phase wind.

Implements Fielding & Bryan (2022) Equations 8-10 with optional:
- Gravity (isothermal halo)
- Radiative cooling

The full equations inside the injection region (r < r_star) follow F&B exactly.
Outside the injection region, the equations simplify to standard wind equations
with cooling.
"""

import numpy as np
from typing import Callable, Optional, Tuple

from ..parameters import WindParameters, GravityParameters
from ..constants import gamma as gamma_default, kb, mp, mu


def wind_odes(
    r: float,
    state: np.ndarray,
    params: WindParameters,
    gravity: Optional[GravityParameters] = None,
    cooling_func: Optional[Callable] = None,
    coolgrav_in_inject: bool = False,
    T_floor: Optional[float] = None,
    fb22_mode: bool = True,
) -> np.ndarray:
    """ODE system for single-phase wind in physical variables.

    Parameters
    ----------
    r : float
        Radius in cm
    state : array
        [v, rho, P] - velocity, density, pressure
    params : WindParameters
        Wind parameters
    gravity : GravityParameters, optional
        Gravity parameters (default: no gravity)
    cooling_func : callable, optional
        Cooling function L(rho, T, Z) in erg/s/cm^3 (default: no cooling)
    coolgrav_in_inject : bool
        If False (default), cooling and gravity are NOT applied inside
        the injection region (r < r_star). This matches F&B22 behavior.
    T_floor : float, optional
        Temperature floor in K. When T < T_floor, the wind continues
        as an isothermal flow at T = T_floor.
    fb22_mode : bool
        If True (default), matches F&B22 Multiphase_Wind_Evo exactly:
        - NO source terms (Mdot, Edot) are included when cooling/gravity present
        - Gravity ramps linearly inside injection region
        If False, includes source terms inside injection region.

    Returns
    -------
    dstate_dr : array
        [dv/dr, drho/dr, dP/dr]
    """
    v, rho, P = state
    gamma = params.gamma

    # Protect against negative/zero values
    if v <= 0 or rho <= 0 or P <= 0:
        return np.array([0.0, 0.0, 0.0])

    # Current temperature
    T = P * mu * mp / (rho * kb)

    # Enforce temperature floor: switch to isothermal at T_floor
    floored = False
    if T_floor is not None and T < T_floor:
        T = T_floor
        P = rho * kb * T_floor / (mu * mp)
        floored = True

    # Sound speed and Mach number
    cs_sq = gamma * P / rho
    Mach_sq = v**2 / cs_sq

    # Check if we're inside injection region
    in_inject_by_radius = r < params.r_star

    # In fb22_mode with cooling/gravity, NO source terms are included
    # (F&B22 Multiphase_Wind_Evo defines Mdot_SN/Edot_SN but never uses them)
    has_coolgrav = cooling_func is not None or gravity is not None
    use_source_terms = not (fb22_mode and has_coolgrav)

    # Gravity terms - F&B22 ramps gravity linearly inside injection region
    # vc = v_circ0 * (r/r_sonic) for r < r_sonic, v_circ0 for r >= r_sonic
    # (F&B22 line 159: vc = v_circ0 * np.where(r<r_sonic, r/r_sonic, 1.0))
    if gravity is not None and gravity.v_circ > 0:
        if in_inject_by_radius:
            # Linear ramp inside injection region (matches F&B22 line 159)
            v_c_sq = gravity.v_circ**2 * (r / params.r_star)**2
        else:
            v_c_sq = gravity.v_circ**2
    else:
        v_c_sq = 0.0

    # Cooling term (only outside injection region by radius, disabled at T_floor)
    if floored:
        L = 0.0
    elif cooling_func is not None:
        if not in_inject_by_radius:
            L = cooling_func(rho, T, params.metallicity)
        else:
            L = 0.0
    else:
        L = 0.0

    # Inside injection region: use full F&B equations with source terms
    # BUT: in fb22_mode with cooling/gravity, source terms are NOT included
    if use_source_terms and in_inject_by_radius:
        rho_dot = params.Mdot_per_Vol
        e_dot = params.Edot_per_Vol

        # Common factor (near-singular at sonic point)
        denom = 1.0 - 1.0 / Mach_sq
        if abs(denom) < 1e-10:
            # Near sonic point, use L'Hopital limiting behavior
            denom = np.sign(denom) * 1e-10

        factor = 1.0 / denom

        # Source term ratio
        source_ratio = rho_dot / (rho * v / r)
        # Effective energy ratio including cooling
        e_eff = e_dot - L
        energy_ratio = e_eff / (rho_dot * v**2) if rho_dot > 0 else 0.0

        # F&B Eq. 8: velocity
        dv_dr = (v / r) * factor * (
            2.0 / Mach_sq
            - v_c_sq / v**2
            - source_ratio * ((gamma + 1) / 2 + (gamma - 1) * energy_ratio)
        )

        # F&B Eq. 9: density
        drho_dr = (rho / r) * factor * (
            -2.0
            + source_ratio * ((gamma + 3) / 2 + (gamma - 1) * energy_ratio - 1.0 / Mach_sq)
        )

        # F&B Eq. 10: pressure
        dP_dr = (P / r) * gamma * factor * (
            -2.0
            + source_ratio * (1.0 + (gamma - 1) / 2 * Mach_sq + (gamma - 1) * Mach_sq * energy_ratio)
        )

    else:
        # Outside injection region: no sources, just adiabatic/cooling expansion
        # Use F&B22's exact formulation (Multiphase_Wind_Evo with no clouds)
        #
        # F&B22 equations for single-phase with cooling+gravity:
        # dv/dr = (v/r)/(1-1/M^2) * [2/M^2 - (v_c/v)^2 + (gamma-1)*L*r/(rho*v^3)]
        # drho/dr = (rho/r)/(1-1/M^2) * [-2 + (v_c/v)^2 - (gamma-1)*L*r/(rho*v^3)]
        # dP/dr = (gamma*P/r)/(1-1/M^2) * [-2 + (v_c/v)^2 - (gamma-1)*L*r/(rho*v*cs^2)]

        denom = 1.0 - 1.0 / Mach_sq
        if abs(denom) < 1e-10:
            denom = np.sign(denom) * 1e-10
        factor = 1.0 / denom

        # Cooling term for velocity/density equations
        cooling_vel_term = (gamma - 1) * L * r / (rho * v**3)

        # Velocity equation (F&B22 Multiphase_Wind_Evo lines 205-215 with no clouds)
        dv_dr = (v / r) * factor * (2.0 / Mach_sq - v_c_sq / v**2 + cooling_vel_term)

        # Density equation (F&B22 Multiphase_Wind_Evo lines 218-228 with no clouds)
        drho_dr = (rho / r) * factor * (-2.0 + v_c_sq / v**2 - cooling_vel_term)

        # Pressure equation (F&B22 Multiphase_Wind_Evo lines 231-241 with no clouds)
        # Note: cooling term uses cs^2 = gamma*P/rho, different from velocity equation
        cooling_P_term = (gamma - 1) * L * r / (rho * v * cs_sq)
        dP_dr = (gamma * P / r) * factor * (-2.0 + v_c_sq / v**2 - cooling_P_term)

    # At temperature floor, pressure tracks density isothermally
    if floored:
        cs_iso_sq = kb * T_floor / (mu * mp)
        dP_dr = cs_iso_sq * drho_dr

    return np.array([dv_dr, drho_dr, dP_dr])


def wind_odes_simple(
    r: float,
    state: np.ndarray,
    params: WindParameters,
) -> np.ndarray:
    """Simplified ODE system for pure CC85 (no gravity, no cooling).

    This is the original form matching F&B Eq. 8-10 exactly.

    Parameters
    ----------
    r : float
        Radius in cm
    state : array
        [v, rho, P]
    params : WindParameters
        Wind parameters

    Returns
    -------
    dstate_dr : array
        [dv/dr, drho/dr, dP/dr]
    """
    v, rho, P = state
    gamma = params.gamma

    # Sound speed and Mach number
    cs_sq = gamma * P / rho
    Mach_sq = v**2 / cs_sq

    # Source terms
    if r < params.r_star:
        drhodt = params.Mdot_per_Vol
        dedt = params.Edot_per_Vol
    else:
        drhodt = 0.0
        dedt = 0.0

    # Common factor
    denom = 1.0 - 1.0 / Mach_sq
    if abs(denom) < 1e-10:
        denom = np.sign(denom) * 1e-10
    factor = 1.0 / denom

    if r < params.r_star:
        # F&B Eq. 8
        dv_dr = (v / r) * factor * (
            2.0 / Mach_sq
            - 1.0 / (rho * v / r) * (drhodt * (gamma + 1) / 2 + (gamma - 1) * dedt / v**2)
        )

        # F&B Eq. 9
        drho_dr = (rho / r) * factor * (
            -2.0
            + 1.0 / (rho * v / r) * (drhodt * (gamma + 3) / 2 + (gamma - 1) * dedt / v**2 - drhodt / Mach_sq)
        )

        # F&B Eq. 10
        dP_dr = (P / r) * gamma * factor * (
            -2.0
            + 1.0 / (rho * v / r) * (drhodt + drhodt * (gamma - 1) / 2 * Mach_sq + (gamma - 1) * Mach_sq * dedt / v**2)
        )
    else:
        # Outside: free expansion
        dv_dr = (v / r) * factor * 2.0 / Mach_sq
        drho_dr = -rho * (dv_dr / v + 2.0 / r)
        dP_dr = gamma * P / rho * drho_dr

    return np.array([dv_dr, drho_dr, dP_dr])
