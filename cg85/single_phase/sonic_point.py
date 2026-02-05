"""Sonic point conditions for CC85 wind.

Following Fielding & Bryan (2022) Eq. 6a-c, for gamma = 5/3:
    v_0 = sqrt(Edot / (2 * Mdot))
    rho_0 = sqrt(2) * Mdot^(3/2) / (Omega * r_*^2 * Edot^(1/2))
    P_0 = Edot^(1/2) * Mdot^(1/2) / (gamma * sqrt(2) * Omega * r_*^2)

where Omega = 4*pi for full sphere.
"""

import numpy as np
from typing import Tuple

from ..parameters import WindParameters
from ..constants import gamma as gamma_default


def compute_sonic_point(
    params: WindParameters,
    Mach0: float = 1.0,
) -> Tuple[float, float, float, float]:
    """Compute sonic point conditions.

    Parameters
    ----------
    params : WindParameters
        Wind parameters including Edot, Mdot, r_star
    Mach0 : float
        Mach number at sonic point (default: 1.0)

    Returns
    -------
    r_sonic : float
        Sonic point radius (= r_star for CC85)
    v_sonic : float
        Velocity at sonic point
    rho_sonic : float
        Density at sonic point
    P_sonic : float
        Pressure at sonic point
    """
    gamma = params.gamma
    Edot = params.Edot
    Mdot = params.Mdot
    r_star = params.r_star

    # Sonic point is at edge of injection region
    r_sonic = r_star

    # Solid angle (full sphere)
    Omega = 4.0 * np.pi

    # Sonic point velocity from energy-mass relation
    # v_0 = sqrt(Edot/Mdot) * [1/((gamma-1)*M) + 1/2]^(-1/2)
    # For M=1, gamma=5/3: factor = [3/2 + 1/2]^(-1/2) = 1/sqrt(2)
    factor = 1.0 / ((gamma - 1) * Mach0) + 0.5
    v_sonic = np.sqrt(Edot / Mdot) * factor**(-0.5)

    # Sound speed from Mach number
    cs = v_sonic / Mach0

    # Density from mass continuity: Mdot = Omega * r^2 * rho * v
    rho_sonic = Mdot / (Omega * r_sonic**2 * v_sonic)

    # Pressure from sound speed: cs^2 = gamma * P / rho
    P_sonic = rho_sonic * cs**2 / gamma

    return r_sonic, v_sonic, rho_sonic, P_sonic


def sonic_point_taylor_expansion(
    params: WindParameters,
    r: float,
    direction: str = 'outward',
) -> Tuple[float, float, float]:
    """Taylor expansion of solution around sonic point.

    Used to initialize integration slightly away from the sonic point
    to avoid the singularity.

    Parameters
    ----------
    params : WindParameters
        Wind parameters
    r : float
        Radius at which to evaluate
    direction : str
        'outward' for supersonic (r > r_sonic)
        'inward' for subsonic (r < r_sonic)

    Returns
    -------
    v, rho, P : floats
        Velocity, density, pressure at radius r
    """
    r_sonic, v0, rho0, P0 = compute_sonic_point(params)
    gamma = params.gamma

    # Small displacement from sonic point
    dr = r - r_sonic
    x = dr / r_sonic  # dimensionless displacement

    # Coefficients from Taylor expansion of wind equations
    # These come from L'Hopital's rule at the sonic point
    # See Lamers & Cassinelli (1999) or Parker (1958)

    # For CC85 with sources, the expansion coefficients depend on
    # the source terms. Here we use a simplified form.

    # Leading order: dv/dr ~ A * sign(dr) at sonic point
    # where the sign determines subsonic vs supersonic branch

    if direction == 'outward':
        # Supersonic branch: v increases with r
        sign = 1.0
    else:
        # Subsonic branch: v decreases as r decreases (but increases toward sonic)
        sign = -1.0

    # Expansion coefficient (approximate, valid near sonic point)
    # From isothermal/adiabatic wind theory
    A = 2.0 / (gamma + 1)  # Leading coefficient

    # First-order corrections
    dv = sign * v0 * A * np.abs(x)**0.5  # sqrt behavior near sonic point

    v = v0 + dv

    # Density from approximate adiabatic relation
    # rho * v * r^2 ~ const near sonic point (to leading order)
    rho = rho0 * (v0 / v) * (r_sonic / r)**2

    # Pressure from approximate adiabatic relation
    P = P0 * (rho / rho0)**gamma

    return v, rho, P
