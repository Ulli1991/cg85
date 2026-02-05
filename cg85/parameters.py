"""Wind parameter configuration."""

from dataclasses import dataclass, field
import numpy as np

from .constants import Msun, yr, pc, E_SN, mstar_per_SN, gamma, km_s


@dataclass
class WindParameters:
    """Parameters for the CC85 galactic wind model.

    Following Fielding & Bryan (2022) notation:
    - eta_E: energy loading factor (Edot = eta_E * E_SN/mstar * SFR)
    - eta_M: mass loading factor (Mdot = eta_M * SFR)
    """

    SFR: float = 0.01 * Msun / yr  # g/s
    eta_E: float = 0.1
    eta_M: float = 5.0
    r_star: float = 300 * pc  # cm, injection region radius
    gamma: float = gamma
    metallicity: float = 1.0  # solar

    # Derived quantities (computed in __post_init__)
    Edot: float = field(init=False)
    Mdot: float = field(init=False)
    Edot_per_Vol: float = field(init=False)
    Mdot_per_Vol: float = field(init=False)

    def __post_init__(self):
        """Compute derived quantities."""
        self.Edot = self.eta_E * (E_SN / mstar_per_SN) * self.SFR  # erg/s
        self.Mdot = self.eta_M * self.SFR  # g/s

        V_inj = (4.0 / 3.0) * np.pi * self.r_star**3
        self.Edot_per_Vol = self.Edot / V_inj  # erg/s/cm^3
        self.Mdot_per_Vol = self.Mdot / V_inj  # g/s/cm^3

    @property
    def v_sonic_expected(self) -> float:
        """Expected sonic point velocity in cm/s."""
        return np.sqrt(self.Edot / (2 * self.Mdot))


@dataclass
class GravityParameters:
    """Parameters for isothermal halo gravitational potential."""
    v_circ: float = 0.0  # circular velocity (cm/s), 0 = no gravity
