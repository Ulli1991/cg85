"""CG85 Galactic Wind Solution Package.

Implements the Chevalier & Clegg (1985) galactic wind solution
with extensions from Fielding & Bryan (2022) including cooling and gravity.
"""

from .constants import pc, kpc, Msun, yr, kb, mp, mu, E_SN, mstar_per_SN, gamma, km_s
from .parameters import WindParameters, GravityParameters
from .single_phase.solver import solve_wind_outward_only, WindSolution
from .single_phase.sonic_point import compute_sonic_point
from .single_phase.odes import wind_odes
from .physics.cooling import cooling_wiersma09

__version__ = '0.1.0'
