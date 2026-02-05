"""Integration routines for single-phase wind."""

import numpy as np
from scipy.integrate import solve_ivp
from dataclasses import dataclass
from typing import Optional, Callable

from ..parameters import WindParameters, GravityParameters
from ..constants import kb, mp, mu
from .sonic_point import compute_sonic_point, sonic_point_taylor_expansion
from .odes import wind_odes, wind_odes_simple


@dataclass
class WindSolution:
    """Container for wind solution."""
    r: np.ndarray
    v: np.ndarray
    rho: np.ndarray
    P: np.ndarray
    params: WindParameters

    @property
    def T(self) -> np.ndarray:
        """Temperature in K."""
        return self.P * mu * mp / (self.rho * kb)

    @property
    def cs(self) -> np.ndarray:
        """Sound speed in cm/s."""
        return np.sqrt(self.params.gamma * self.P / self.rho)

    @property
    def Mach(self) -> np.ndarray:
        """Mach number."""
        return self.v / self.cs


def solve_wind_outward_only(
    params: WindParameters,
    r_max: float = 10.0 * 1e3 * 3.086e18,
    n_points: int = 500,
    gravity: Optional[GravityParameters] = None,
    cooling_func: Optional[Callable] = None,
    rtol: float = 1e-6,
    atol: float = 1e-10,
    T_floor: float = 1e4,
    method: str = 'Radau',
    coolgrav_in_inject: bool = False,
    fb22_mode: bool = True,
) -> WindSolution:
    """Solve the supersonic (outward) branch from the sonic point.

    Parameters
    ----------
    params : WindParameters
        Wind parameters
    r_max : float
        Maximum radius (cm)
    n_points : int
        Number of output points
    gravity : GravityParameters, optional
        Gravity parameters
    cooling_func : callable, optional
        Cooling function L(rho, T, Z) in erg/s/cm^3
    rtol, atol : float
        Tolerances
    T_floor : float
        Temperature floor in K (passed to ODE but not enforced as hard floor)
    method : str
        Integration method ('Radau' for stiff, 'RK45' for non-stiff)
    coolgrav_in_inject : bool
        If False (default), cooling/gravity off inside injection region
    fb22_mode : bool
        If True (default), no source terms when cooling/gravity present
    """
    r_sonic, v_sonic, rho_sonic, P_sonic = compute_sonic_point(params)

    eps = 1e-4
    r_start = r_sonic * (1 + eps)
    v_start, rho_start, P_start = sonic_point_taylor_expansion(params, r_start, 'outward')

    if gravity is not None or cooling_func is not None:
        def ode_func(r, state):
            return wind_odes(r, state, params, gravity, cooling_func,
                           coolgrav_in_inject=coolgrav_in_inject,
                           T_floor=T_floor,
                           fb22_mode=fb22_mode)
    else:
        def ode_func(r, state):
            return wind_odes_simple(r, state, params)

    def negative_values(r, state):
        return min(state) - 1e-30
    negative_values.terminal = True

    r_eval = np.geomspace(r_start, r_max, n_points)

    if cooling_func is not None and method == 'Radau':
        sol = solve_ivp(
            ode_func, (r_start, r_max),
            [v_start, rho_start, P_start],
            method='Radau', t_eval=r_eval,
            rtol=rtol, atol=atol,
            events=[negative_values],
        )
    else:
        sol = solve_ivp(
            ode_func, (r_start, r_max),
            [v_start, rho_start, P_start],
            method=method if method != 'Radau' else 'RK45',
            t_eval=r_eval,
            rtol=rtol, atol=atol,
            events=[negative_values],
        )

    r = np.concatenate([[r_sonic], sol.t])
    v = np.concatenate([[v_sonic], sol.y[0]])
    rho = np.concatenate([[rho_sonic], sol.y[1]])
    P = np.concatenate([[P_sonic], sol.y[2]])

    return WindSolution(r=r, v=v, rho=rho, P=P, params=params)
