"""Physical constants in CGS units."""

# Length
pc = 3.0856775814913673e18  # parsec in cm
kpc = 1e3 * pc

# Mass
Msun = 1.98841e33  # solar mass in g

# Time
yr = 3.15576e7  # year in seconds

# Thermodynamics - values match F&B22 exactly for reproducibility
kb = 1.3806488e-16  # Boltzmann constant in erg/K (F&B22 value)
mp = 1.67373522381e-24  # proton mass in g (F&B22 value)
mu = 0.62  # mean molecular weight (fully ionized solar) - matches F&B22
muH = 1.0 / 0.75  # mean molecular weight per hydrogen atom - matches F&B22

# Typical supernova energy
E_SN = 1e51  # erg

# Typical mass per SN (stellar mass formed per SN)
mstar_per_SN = 100 * Msun  # ~100 Msun of stars formed per SN

# Adiabatic index
gamma = 5.0 / 3.0

# Velocity
km_s = 1e5  # km/s in cm/s
