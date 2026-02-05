"""Cooling functions for hot gas.

Implements cooling curves following Wiersma et al. (2009).
Matches Fielding & Bryan (2022) implementation exactly.
"""

import numpy as np
from scipy.interpolate import RectBivariateSpline
from typing import Optional, Tuple
import os

from ..constants import kb, mp, mu, muH

# Global interpolators (loaded on first use) - matches F&B22 approach
_HHe_interpolator = None
_metals_interpolator = None
_wiersma_T_bins = None
_wiersma_nH_bins = None


def load_wiersma_tables_fb22(
    table_path: Optional[str] = None,
) -> Tuple[RectBivariateSpline, RectBivariateSpline, np.ndarray, np.ndarray]:
    """Load Wiersma+2009 cooling tables using F&B22 approach.

    This matches Fielding & Bryan (2022) exactly:
    - Uses Metal_free/Net_Cooling with i_X_He = -3 (index 4)
    - Uses Total_Metals/Net_cooling
    - Creates separate RectBivariateSpline interpolators
    - Combines as: Lambda = Lambda_HHe + Z * Lambda_metals

    Parameters
    ----------
    table_path : str, optional
        Path to the HDF5 cooling table.

    Returns
    -------
    HHe_interp : RectBivariateSpline
        Interpolator for H+He cooling
    metals_interp : RectBivariateSpline
        Interpolator for metal cooling
    T_bins : array
        Temperature bins in K
    nH_bins : array
        Hydrogen density bins in cm^-3
    """
    import h5py

    # Find table file
    if table_path is None:
        search_paths = [
            'CoolingTables/z_0.000.hdf5',
            '../CoolingTables/z_0.000.hdf5',
            os.path.expanduser('~/CoolingTables/z_0.000.hdf5'),
            '/raven/u/uli/cc85/CoolingTables/z_0.000.hdf5',
        ]
        for path in search_paths:
            if os.path.exists(path):
                table_path = path
                break
        if table_path is None:
            raise FileNotFoundError(
                "Could not find Wiersma cooling tables. "
                "Please provide table_path or place tables in CoolingTables/"
            )

    with h5py.File(table_path, 'r') as f:
        # F&B22 uses i_X_He = -3 (index 4 in 0-indexed array of 7)
        i_X_He = -3
        Metal_free = f.get('Metal_free')
        Total_Metals = f.get('Total_Metals')

        T_bins = np.array(Metal_free['Temperature_bins'])
        nH_bins = np.array(Metal_free['Hydrogen_density_bins'])

        # H+He cooling at specific helium fraction
        Cooling_Metal_free = np.array(Metal_free['Net_Cooling'])[i_X_He]
        # Metal cooling
        Cooling_Total_Metals = np.array(Total_Metals['Net_cooling'])

    # Log bins for interpolation
    log_T_bins = np.log10(T_bins)
    log_nH_bins = np.log10(nH_bins)

    # Create RectBivariateSpline interpolators (matches F&B22)
    # Note: RectBivariateSpline takes (x, y, z) where z.shape = (len(x), len(y))
    HHe_interp = RectBivariateSpline(log_T_bins, log_nH_bins, Cooling_Metal_free)
    metals_interp = RectBivariateSpline(log_T_bins, log_nH_bins, Cooling_Total_Metals)

    return HHe_interp, metals_interp, T_bins, nH_bins


def get_wiersma_interpolators(table_path: Optional[str] = None):
    """Get or create the Wiersma interpolators (cached)."""
    global _HHe_interpolator, _metals_interpolator, _wiersma_T_bins, _wiersma_nH_bins

    if _HHe_interpolator is None:
        _HHe_interpolator, _metals_interpolator, _wiersma_T_bins, _wiersma_nH_bins = \
            load_wiersma_tables_fb22(table_path)

    return _HHe_interpolator, _metals_interpolator, _wiersma_T_bins, _wiersma_nH_bins


def cooling_wiersma09(
    rho: float,
    T: float,
    Z: float = 1.0,
    table_path: Optional[str] = None,
) -> float:
    """Cooling rate using Wiersma et al. (2009) tables.

    Matches Fielding & Bryan (2022) implementation exactly:
    Lambda = Lambda_HHe + Z * Lambda_metals

    Parameters
    ----------
    rho : float
        Gas density in g/cm^3
    T : float
        Temperature in K
    Z : float
        Metallicity in solar units (default: 1.0)

    Returns
    -------
    L : float
        Cooling rate n_H^2 * Lambda in erg/s/cm^3
        (positive = cooling, negative = heating from UV background)
    """
    # Get interpolators
    HHe_interp, metals_interp, T_bins, nH_bins = get_wiersma_interpolators(table_path)

    # Compute hydrogen number density (matches F&B22: nH = rho / (muH * mp))
    n_H = rho / (muH * mp)

    # Clamp to table bounds
    log_T = np.log10(np.clip(T, T_bins.min(), T_bins.max()))
    log_nH = np.log10(np.clip(n_H, nH_bins.min(), nH_bins.max()))

    # Interpolate Lambda/n_H^2 for H+He and metals separately
    Lambda_HHe = HHe_interp.ev(log_T, log_nH)
    Lambda_metals = metals_interp.ev(log_T, log_nH)

    # Combine: Lambda = Lambda_HHe + Z * Lambda_metals (matches F&B22)
    Lambda_over_nH2 = Lambda_HHe + Z * Lambda_metals

    # Total cooling rate: L = n_H^2 * Lambda
    L = n_H**2 * Lambda_over_nH2

    return L


