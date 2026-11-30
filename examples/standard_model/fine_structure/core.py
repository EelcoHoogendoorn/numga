"""This module models relativistic hydrogen fine structure, anomalous Zeeman splitting, and the Paschen–Back crossover in real geometric algebra.

An even-grade electron field `electron` in the spacetime-and-charge algebra `x+ y+ z+ t- s+ a+` obeys the covariant first-order equation `(spacetime_derivative - potential * sa) electron + electron * (mass_field * s) == 0`. Left multiplication by `t` isolates a real skew-adjoint time-evolution generator `dirac_generator` under the positive-definite complementary duality map `(t >> Electron).dual_inverse()`, and multiplying by the charge plane `sa` yields the real symmetric Hamiltonian. Projecting onto the joint `+1` eigenspace of right `zt` and two-sided `xyzt * electron * sa` selects an eight-real-dimensional irreducible relativistic electron sector.

Writing the spatial gradient as `r_unit * (d_r - (1 - r ^ grad) / r)` exposes the spin-orbit operator `1 - r ^ grad` directly inside the geometric product, while pairing an intrinsic position regressively with a uniform magnetic bivector `B * xy` forms the symmetric-gauge magnetic potential `-0.5 * (position & magnetic_field)`. Fine-structure splitting (`2P_{3/2} - 2P_{1/2}`), relativistic Breit Landé factors (`g(1S_{1/2})`, `g(2S_{1/2})`, `g(2P_{1/2})`, `g(2P_{3/2})`), intermediate avoided crossings, strong-field Paschen–Back decoupling, and vanishing spin-orbit coupling at equal vector and scalar wells (`V = S`) all follow from this single real operator.
"""

from __future__ import annotations

import numpy as np

from numga import Algebra, NumpyContext, stack

# Six-dimensional spacetime (x+y+z+t-) joined with a two-dimensional mass-charge plane (s+a+).
ga = Algebra("x+y+z+t-") * Algebra("s+a+")
context = NumpyContext(ga, execution="dense")
mv = context.multivector

Scalar = ga.gatype.scalar()                                                   # Scalar+
Electron = ga.gatype.even()                                                   # Even+
OddElectron = ga.gatype.odd()                                                 # Odd+
SpacetimeVector = (mv.x + mv.y + mv.z + mv.t).gatype                          # Vector+
Bivector = (mv.xy + mv.yz + mv.zx).gatype                                     # Bivector+
Point = ga.gatype.antivector()                                                # Antivector-
Current = (mv.x + mv.y + mv.z + mv.t).dual().gatype                           # Antivector-

# Positive-definite complementary duality map turning every even electron into its intrinsic dual readout.
electron_duality = (mv.t >> Electron).dual_inverse()                          # [] Electron- <- Electron+

# Canonical pseudoscalar, U(1) charge plane, compact mass axis, spin plane, and minimal-ideal seeds.
spacetime_pseudoscalar = mv.xyzt                                              # [] Electron+
charge_plane = mv.sa                                                          # [] Electron+
mass_axis = mv.s                                                              # [] Vector+
ideal_axis = mv.zt                                                            # [] Electron+
spin_plane = mv.xy                                                            # [] Bivector+
space_axes = stack((mv.x, mv.y, mv.z))                                        # [3] SpacetimeVector+
ideal_seeds = stack((mv.scalar(), mv.xz, mv.ts, mv.xs))                       # [4] Electron+


# --- math -----------------------------------------------------------------------------
def project_electron_sector(electron: Electron) -> Electron:
    """The projection onto the joint `+1` eigenspace of right `zt` and two-sided `xyzt * electron * sa` isolates an eight-real-dimensional irreducible electron sector (`[...] Electron+`)."""
    spin_half = 0.5 * (electron + electron * ideal_axis)                      # [...] Electron+
    return 0.5 * (spin_half + spacetime_pseudoscalar * spin_half * charge_plane)


def electron_sector_basis() -> Electron:
    """Eight orthonormal real elements (`[8] Electron+`) span the irreducible relativistic electron sector, ordered as four primary states followed by their `sa`-rotated partners."""
    primary = project_electron_sector(ideal_seeds) * 2.0                      # [4] Electron+
    partner = charge_plane * primary                                          # [4] Electron+
    return stack((primary, partner), axis=0).reshape(8)


# Cached canonical orthonormal sector basis and its complementary dual readout basis.
sector_basis = electron_sector_basis()                                        # [8] Electron+
sector_dual_basis = electron_duality(sector_basis)                            # [8] Electron-


def magnetic_potential(position: Point, magnetic_field: Bivector) -> SpacetimeVector:
    """The symmetric-gauge magnetic potential `-0.5 * (position & magnetic_field)` (`[...] SpacetimeVector+`) couples an electron of charge `-1` to a uniform spatial magnetic bivector."""
    return -0.5 * (position & magnetic_field)


def spherical_spatial_derivative(
    r_unit: SpacetimeVector,
    d_r_electron: Electron,
    inv_r_electron: Electron,
    d_xy_invr: Electron,
    d_yz_invr: Electron,
    d_zx_invr: Electron,
) -> OddElectron:
    """The spherical spatial derivative `r_unit * (d_r - (1 - r ^ grad) / r)` (`[...] OddElectron+`) acts on radial-weighted electron states `r * electron`."""
    r_wedge_grad = mv.xy * d_xy_invr + mv.yz * d_yz_invr + mv.zx * d_zx_invr  # [...] Electron+
    return r_unit * (d_r_electron - inv_r_electron + r_wedge_grad)


def dirac_generator(
    electron: Electron,
    spatial_derivative: OddElectron,
    mass_field: Scalar,
    potential: SpacetimeVector,
) -> Electron:
    """The skew-adjoint time-evolution generator (`[...] Electron+`) isolates the time rate of `electron` by splitting the covariant equation along `t`."""
    covariant = spatial_derivative - potential * (charge_plane * electron)    # [...] OddElectron+
    return mv.t * (covariant + electron * (mass_field * mass_axis))


def dirac_hamiltonian(
    electron: Electron,
    spatial_derivative: OddElectron,
    mass_field: Scalar,
    potential: SpacetimeVector,
) -> Electron:
    """The symmetric Hamiltonian `sa * dirac_generator(...)` (`[...] Electron+`) places bound electron states inside `(0, mass)`."""
    return charge_plane * dirac_generator(electron, spatial_derivative, mass_field, potential)


def rest_parity(electron: Electron) -> Electron:
    """Rest-frame parity `sat * electron * s` (`[...] Electron+`) takes eigenvalue `+1` on upper rest states and `-1` on lower rest states."""
    return mv.sat * electron * mass_axis


def spin_z(electron: Electron) -> Electron:
    """The symmetric spin operator `-0.5 * (sa * (xy * electron))` (`[...] Electron+`) in the `xy` plane carries eigenvalues `+1/2` and `-1/2`."""
    return -0.5 * (charge_plane * (spin_plane * electron))


def orbital_z(d_xy_electron: Electron) -> Electron:
    """The symmetric orbital angular momentum `-sa * (x d_y - y d_x) electron` (`[...] Electron+`) measures rotation in the `xy` plane."""
    return -(charge_plane * d_xy_electron)


def spin_project(electron: Electron, spin_sign: float) -> Electron:
    """The idempotent projection `0.5 * (electron - spin_sign * sa * xy * electron)` (`[...] Electron+`) selects spin-up (`+1`) or spin-down (`-1`) in the `xy` plane."""
    return 0.5 * (electron - spin_sign * (charge_plane * (spin_plane * electron)))


def probability_density(electron: Electron) -> Scalar:
    """The local probability density `(electron_duality(electron) & electron).select[0]` (`[...] Scalar+`) is positive definite on every electron state."""
    return (electron_duality(electron) & electron).select[0]


def spin_densities(electron: Electron) -> tuple[Scalar, Scalar]:
    """The spin-up and spin-down local probability densities (`[...] Scalar+`, `[...] Scalar+`) in the `xy` plane sum to `probability_density(electron)`."""
    up = spin_project(electron, 1.0)                                          # [...] Electron+
    down = spin_project(electron, -1.0)                                       # [...] Electron+
    return probability_density(up), probability_density(down)


def probability_current(electron: Electron) -> Current:
    """The intrinsic spacetime probability current (`[...] Current-`) pairs with `t` to read probability density and with `x`, `y`, and `z` to read spatial probability flux."""
    flux = (electron_duality(electron) & ((-mv.t * SpacetimeVector) * electron)).select[0]   # [...] Scalar+ <- SpacetimeVector+
    return flux.adjugate()(mv.scalar().dual())


def evolve_eigenmode(mode: Electron, energy: Scalar, time: Scalar) -> Electron:
    """Unitary time evolution rotates an eigenmode `mode` of energy `energy` in the charge plane `sa` through `cos(energy * time) * mode - sin(energy * time) * (sa * mode)` (`[...] Electron+`)."""
    phase = energy * time                                                     # [...] Scalar+
    return phase.cos() * mode - phase.sin() * (charge_plane * mode)


def sommerfeld_energy(n: int, kappa: int, z_alpha: np.ndarray, mass: float) -> np.ndarray:
    """The Sommerfeld bound energy `m / sqrt(1 + (Z alpha / (n - |kappa| + gamma))^2)` gives the relativistic hydrogen level for principal quantum number `n` and spin-orbit index `kappa`."""
    gamma = np.sqrt(kappa ** 2 - z_alpha ** 2)
    return mass / np.sqrt(1.0 + (z_alpha / (n - abs(kappa) + gamma)) ** 2)


def breit_lande_g(n: int, kappa: int, z_alpha: np.ndarray, mass: float) -> np.ndarray:
    """The relativistic Breit–Margenau Landé factor `(2 kappa / (4 kappa^2 - 1)) * (2 kappa E / m - 1)` gives the weak-field magnetic moment ratio of bound state `(n, kappa)`."""
    energy = sommerfeld_energy(n, kappa, z_alpha, mass)
    return (2.0 * kappa / (4.0 * kappa ** 2 - 1.0)) * (2.0 * kappa * (energy / mass) - 1.0)


def breit_rabi_2p(
    b_fields: np.ndarray,
    e_2p12: float,
    e_2p32: float,
    g_12: float,
    g_32: float,
    g_off: float,
    mass: float,
) -> dict[str, np.ndarray]:
    """The six-level Breit–Rabi formula tracks the relativistic `2P_{1/2}` and `2P_{3/2}` multiplet across magnetic fields `b_fields` using `g_12`, `g_32`, and the off-diagonal coupling `g_off`."""
    mu_b = 1.0 / (2.0 * mass)
    zeeman = mu_b * b_fields                                                  # [...]
    e_mid = 0.5 * (e_2p32 + e_2p12)
    delta = e_2p32 - e_2p12

    # Stretched m_j = +-3/2 levels stay decoupled inside the 2P shell.
    e_p32 = e_2p32 + 1.5 * g_32 * zeeman                                      # [...]
    e_m32 = e_2p32 - 1.5 * g_32 * zeeman                                      # [...]

    # Exact 2x2 diagonalization inside each m_j = +-1/2 pair mixes 2P_{3/2} and 2P_{1/2}.
    def pair_levels(sign: float) -> tuple[np.ndarray, np.ndarray]:
        diag_32 = e_2p32 + 0.5 * sign * g_32 * zeeman                         # [...]
        diag_12 = e_2p12 + 0.5 * sign * g_12 * zeeman                         # [...]
        avg = 0.5 * (diag_32 + diag_12)                                       # [...]
        half_diff = 0.5 * (diag_32 - diag_12)                                 # [...]
        off = g_off * zeeman                                                  # [...]
        split = np.sqrt(half_diff ** 2 + off ** 2)                            # [...]
        return avg - split, avg + split

    e_m12_lo, e_m12_hi = pair_levels(-1.0)
    e_p12_lo, e_p12_hi = pair_levels(+1.0)
    return {
        "m_32": e_m32,
        "m_12_lo": e_m12_lo,
        "m_12_hi": e_m12_hi,
        "p_12_lo": e_p12_lo,
        "p_12_hi": e_p12_hi,
        "p_32": e_p32,
        "e_mid": np.asarray(e_mid),
        "delta_fs": np.asarray(delta),
    }


# --- plumbing -------------------------------------------------------------------------
def spacetime_vector(components: np.ndarray, scalar_potential: np.ndarray) -> SpacetimeVector:
    """A spacetime vector `c_x x + c_y y + c_z z - V t` (`[...] SpacetimeVector+`) combines spatial components `[..., 3]` and scalar potential `[...]`."""
    return (space_axes * components).sum(axis=-1) - scalar_potential * mv.t
