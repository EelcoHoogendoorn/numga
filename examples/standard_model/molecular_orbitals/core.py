"""This module models three-dimensional relativistic atomic and diatomic molecular orbitals in real geometric algebra.

An even-grade electron field `electron` in the spacetime algebra `x+ y+ z+ t-` joined with `s+ a+` satisfies `(spacetime_derivative - potential * sa) electron + electron * (m * s) == 0`. Left multiplication by `t` isolates a real-time evolution generator `compactified_generator` that is skew-adjoint under the positive-definite complementary duality map `(t >> Electron).dual_inverse()`, so its negated square is symmetric positive definite. Bound atomic shells (`1s_{1/2}`, `2p_{1/2}`, `2s_{1/2}`, `2p_{3/2}`) and diatomic molecular orbitals (`1s sigma_g`, `1s sigma_u*`, `2p pi_u`, `2p sigma_g`, `2p pi_g*`) sit inside the mass gap `0 < E^2 < m^2` as the lowest eigenmodes of the negated squared generator.

Spatial vertex displacements and nuclear centres are modelled as intrinsic antivectors (`Position-`) on a periodic `Cubical` torus, while potentials are extrinsic spacetime vectors (`SpacetimeVector+`) and magnetic fields are extrinsic spatial bivectors (`MagneticField+`), so symmetric-gauge magnetic potentials arise directly from the regressive pairing `magnetic_field & positions`. Real cosine-sine spectral derivatives preserve the free relativistic dispersion `E^2 = k^2 + m^2` at every wavenumber. The static projector `electron_projector` isolates one eight-dimensional irreducible electron sector inside the 32-component even subalgebra, and every positive-energy bound eigenmode evolves in real time by a single charge-plane rotor `(-charge_plane * (energy * time)).exp() * mode` matching explicit Strang-split staggered leapfrog integration.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from examples.standard_model.molecular_orbitals import numerical
from examples.util import integrators, solvers
from numga import Algebra, concatenate, stack
from numga.backend.jax import JaxContext
from numga.topology import Cubical

jax.config.update("jax_enable_x64", True)

# Spacetime `x+y+z+t-`, and two internal directions `s` and `a`: mass along `s`, charge turning in `sa`.
spacetime = Algebra("x+y+z+t-")
space = Algebra("x+y+z+")
internal = Algebra("s+a+")
ga = spacetime * internal
context = JaxContext(ga, execution="dense")
mv = context.multivector

Scalar = ga.gatype.scalar()                                                   # Scalar+
Electron = ga.gatype.even()                                                   # Even+
SpacetimeVector = ga.gatype.vector().derive.within(spacetime)                 # Vector+
Current = SpacetimeVector.derive.dual                                         # Antivector-
SpatialVector = ga.gatype.vector().derive.within(space)                       # Vector+
Position = SpatialVector.derive.dual                                          # Antivector-
MagneticField = ga.gatype.bivector().derive.within(space)                     # Bivector+

# Positive-definite complementary duality map turning every even electron into its intrinsic dual readout.
electron_duality = (mv.t >> Electron).dual_inverse()                          # [] Electron- <- Electron+

# Canonical four-dimensional spacetime volume, U(1) charge plane, compact mass axis, and basis blades.
spacetime_volume = mv.xyzt                                                    # [] Quadvector+
charge_plane = mv.sa                                                          # [] Bivector+
mass_axis = mv.s                                                              # [] Vector+
ideal_plane = mv.zt                                                           # [] Bivector+
spatial_axes = stack((mv.x, mv.y, mv.z))                                      # [3] SpatialVector+
rgb_phase_planes = stack((mv.xt, mv.yt, mv.sa))                               # [3] Bivector+
ideal_seeds = stack((mv.scalar(), mv.xz, mv.ts, mv.xs))                       # [4] Electron+

# Static maps isolating one electron sector, reflecting spatial parity, temporal parity, and measuring axial spin.
temporal_parity = mv.t * Electron * mv.t.inverse()                            # [] Electron+ <- Electron+
spin_projector = 0.5 * (Electron + Electron * ideal_plane)                    # [] Electron+ <- Electron+
electron_projector = 0.5 * (spin_projector + spacetime_volume * spin_projector * charge_plane)   # [] Electron+ <- Electron+
parity_reflection = mv.sat * Electron * mass_axis                             # [] Electron+ <- Electron+
axial_spin = -0.5 * (charge_plane * (mv.yz * Electron))                       # [] Electron+ <- Electron+


# --- plumbing -------------------------------------------------------------------------
def site_coordinates(cubical: Cubical, lengths: tuple[float, float, float]) -> np.ndarray:
    """Centered Cartesian coordinates (`[V, 3]`) locate every vertex on `cubical` spanning `lengths`."""
    spacings = np.asarray(lengths, dtype=float) / np.asarray(cubical.shape, dtype=float)
    return (cubical.coordinates - np.asarray(cubical.shape) // 2) * spacings


def site_positions(cubical: Cubical, lengths: tuple[float, float, float]) -> Position:
    """Intrinsic spatial vertex displacements (`Position-[V]`) centre on the torus origin."""
    coords = jnp.asarray(site_coordinates(cubical, lengths), dtype=jnp.float64)   # [V, 3]
    return (spatial_axes.dual() * coords).sum(axis=-1).field()


def seed_modulation(
    cubical: Cubical,
    lengths: tuple[float, float, float],
    n_pairs: int,
    seed: int,
) -> jax.Array:
    """Low-order spatial harmonics modulated by deterministic random electron weights and symmetry-breaking noise (`[n_pairs, V, 4]`) seed the eigensolver on `cubical`."""
    rng = np.random.default_rng(seed)
    width = 0.22 * lengths[0]
    coords = site_coordinates(cubical, lengths) / width                       # [V, 3]
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]                        # [V], [V], [V]
    harmonics = np.stack((
        np.ones(cubical.n_vertices, dtype=np.float64),
        x, y, z, x * y, x * z, y * z,
        x ** 2 - 0.5 * (y ** 2 + z ** 2),
        y ** 2 - z ** 2,
    ), axis=0)                                                                # [9, V]
    harmonic_modes = harmonics[np.arange(n_pairs) % len(harmonics)]           # [n_pairs, V]
    electron_weights = rng.normal(size=(n_pairs, 4))                          # [n_pairs, 4]
    noise = 0.20 * rng.normal(size=(n_pairs, cubical.n_vertices, 4))          # [n_pairs, V, 4]
    modulation = harmonic_modes[:, :, None] * electron_weights[:, None, :] + noise
    return jnp.asarray(modulation, dtype=jnp.float64)


def localized_seed_block(
    nuclei: Position,
    n_pairs: int,
    cubical: Cubical,
    lengths: tuple[float, float, float],
    seed: int,
) -> Electron:
    """Localized Gaussian envelopes modulated by low-order spatial harmonics and small deterministic
    symmetry-breaking weights form a `[2 * n_pairs] Electron+[V]` initial block closed under
    `charge_plane` inside the irreducible electron sector."""
    positions = site_positions(cubical, lengths)                              # Position-[V]
    width = 0.22 * lengths[0]
    offsets = positions[None] - nuclei                                        # [...] Position-[V]
    r_squared = offsets.dual() & offsets                                      # [...] Scalar+[V]
    envelope = (-0.5 * r_squared / (width ** 2)).exp().sum(axis=0)            # Scalar+[V]
    envelope = envelope / envelope.batch().max().clip(1e-12, None)            # Scalar+[V]
    modulation = seed_modulation(cubical, lengths, n_pairs, seed)             # [n_pairs, V, 4]
    seed_basis = (ideal_seeds * modulation).sum(axis=-1).field()              # [n_pairs] Electron+[V]
    seed_base = electron_projector(envelope * seed_basis)                     # [n_pairs] Electron+[V]
    return concatenate((seed_base, charge_plane * seed_base), axis=0)


# --- math -----------------------------------------------------------------------------
def nuclear_potential(
    nuclei: Position,
    charges: np.ndarray,
    nuclear_radius: float,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> SpacetimeVector:
    """The electrostatic potential `-V(r) * t` (`SpacetimeVector+[V]`) sums smooth finite-size Coulomb wells `-Z / sqrt(|r - R|^2 + r_nuc^2)` over `nuclei`."""
    positions = site_positions(cubical, lengths)                              # Position-[V]
    offsets = positions[None] - nuclei                                        # [...] Position-[V]
    r_squared = offsets.dual() & offsets                                      # [...] Scalar+[V]
    charge_array = jnp.asarray(charges, dtype=jnp.float64)                    # [...]
    voltage = -(charge_array / (r_squared + nuclear_radius ** 2).square_root()).sum(axis=0)   # Scalar+[V]
    return -voltage * mv.t


def axial_magnetic_potential(
    magnetic_field: MagneticField,
    taper_radius: float,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> SpacetimeVector:
    """A smoothly tapered symmetric-gauge magnetic potential `0.5 * envelope * (magnetic_field & positions)` (`SpacetimeVector+[V]`) vanishes near the torus boundary."""
    positions = site_positions(cubical, lengths)                              # Position-[V]
    r_squared = positions.dual() & positions                                  # Scalar+[V]
    envelope = (-(r_squared / (taper_radius ** 2)).squared()).exp()           # Scalar+[V]
    return 0.5 * envelope * (magnetic_field & positions)


def parity_project(electron: Electron, parity_sign: float, cubical: Cubical) -> Electron:
    """Spatial parity projection maps `electron` onto its even (`+1`, gerade) or odd (`-1`, ungerade) component under `sat * electron(-r) * s` (`[...] Electron+[V]`)."""
    mirror_electron = parity_reflection(numerical.reflect_sites(electron, cubical))   # [...] Electron+[V]
    return 0.5 * (electron + parity_sign * mirror_electron)


@partial(jax.jit, static_argnames=("cubical", "lengths"))
def compactified_generator(
    electron: Electron,
    mass: float,
    potential: SpacetimeVector,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> Electron:
    """The skew-adjoint evolution generator (`[...] Electron+[V]`) isolates the time rate of `electron` by splitting the covariant equation along `t`."""
    # Left multiplication by `t` splits the covariant derivative and four-potential into relative planes and voltage.
    spatial_deriv = numerical.spectral_derivative(electron, spatial_axes, cubical, lengths)   # [...] OddElectron+[V]
    covariant = spatial_deriv - potential * (charge_plane * electron)         # [...] OddElectron+[V]
    return mv.t * (covariant + electron * (mass * mass_axis))


def axial_angular_momentum(
    electron: Electron,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> Electron:
    """Total axial angular momentum `J_x = L_x + S_x` (`[...] Electron+[V]`) along the molecular `x` axis combines orbital circulation `-sa * (y d_z - z d_y)` with spin `-0.5 * sa * yz`."""
    positions = site_positions(cubical, lengths)                              # Position-[V]
    dy_electron = numerical.spectral_partial(electron, cubical, lengths, 1)   # [...] Electron+[V]
    dz_electron = numerical.spectral_partial(electron, cubical, lengths, 2)   # [...] Electron+[V]
    orbital = -(charge_plane * ((mv.y & positions) * dz_electron - (mv.z & positions) * dy_electron))   # [...] Electron+[V]
    return orbital + axial_spin(electron)


def probability_current(electron: Electron) -> Current:
    """The intrinsic spacetime probability current (`[...] Current-[V]`) pairs with `t` to read probability density and with `x`, `y`, and `z` to read spatial flux."""
    flux = (electron_duality(electron) & ((-mv.t * SpacetimeVector) * electron)).select[0]   # [...] (Scalar+ <- SpacetimeVector+)[V]
    current = flux.batch().adjugate()(mv.scalar().dual())
    return current.field() if electron.gatype.fields else current


def inner_product(left: Electron, right: Electron) -> Scalar:
    """The global positive-definite real inner product (`[...] Scalar+`) sums `(electron_duality(left) & right).select[0]` across every vertex of the torus."""
    return (electron_duality(left) & right).select[0].sites.sum()


@partial(jax.jit, static_argnames=("cubical", "lengths"))
def apply_squared_generator(
    modes: Electron,
    mass: float,
    potential: SpacetimeVector,
    parity_sign: float,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> Electron:
    """The positive-definite squared operator applies the negated square of the generator and projects back into the electron and parity sector (`[...] Electron+[V]`)."""
    first = compactified_generator(modes, mass, potential, cubical, lengths)  # [...] Electron+[V]
    second = compactified_generator(first, mass, potential, cubical, lengths) # [...] Electron+[V]
    return parity_project(electron_projector(-second), parity_sign, cubical)


@partial(jax.jit, static_argnames=("cubical", "lengths"))
def spectral_precondition(
    residuals: Electron,
    mass: float,
    parity_sign: float,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> Electron:
    """Diagonal Fourier preconditioning filters `residuals` by `(k^2 + 0.35 m^2)^(-1)` in the cosine-sine basis and projects onto the electron and parity sector (`[...] Electron+[V]`)."""
    weights = 1.0 / (numerical.wavenumber_squared(cubical, lengths) + 0.35 * (mass ** 2))   # [V]
    filtered = numerical.spectral_filter(residuals, cubical, lengths, weights)   # [...] Electron+[V]
    return parity_project(electron_projector(filtered), parity_sign, cubical)


def solve_bound_modes(
    nuclei: Position,
    mass: float,
    potential: SpacetimeVector,
    cubical: Cubical,
    lengths: tuple[float, float, float],
    parity_sign: float,
    n_modes: int,
    n_extra: int,
    max_iter: int,
    tol: float,
    seed: int,
) -> tuple[Scalar, Electron, Scalar]:
    """Spectrally preconditioned real LOBPCG computes the lowest `n_modes` bound energies (`[n_modes] Scalar+`), orthonormal eigenstates (`[n_modes] Electron+[V]`), and relative residuals (`[n_modes] Scalar+`) inside the eight-dimensional electron sector."""
    n_pairs = (n_modes + n_extra + 1) // 2
    mass_val = jnp.float64(mass)
    parity_val = jnp.float64(parity_sign)
    initial_block = localized_seed_block(nuclei, n_pairs, cubical, lengths, seed)   # [2 * n_pairs] Electron+[V]

    eigenvalues, modes, relative_residuals = solvers.lobpcg(
        lambda block: apply_squared_generator(block, mass_val, potential, parity_val, cubical, lengths),
        lambda block: spectral_precondition(block, mass_val, parity_val, cubical, lengths),
        initial_block, n_modes, max_iter, tol,
    )                                                                         # [n_modes] Scalar+, [n_modes] Electron+[V], [n_modes] Scalar+
    return eigenvalues.clip(0.0, None).square_root(), modes, relative_residuals


def leapfrog_evolution(
    initial: Electron,
    mass: float,
    potential: SpacetimeVector,
    cubical: Cubical,
    lengths: tuple[float, float, float],
    dt: Scalar,
    n_substeps: int,
    n_frames: int,
) -> Iterator[Electron]:
    """Each yielded electron state (`[...] Electron+[V]`) advances `initial` by `n_substeps` compiled
    fourth-order Yoshida Strang-split staggered leapfrog steps of the evolution generator."""
    time_potential = -(potential | mv.t)                                      # [...] Scalar+[V]
    space_potential = potential - time_potential * mv.t                       # [...] SpacetimeVector+[V]

    def off_diagonal(electron: Electron) -> Electron:
        return compactified_generator(electron, mass, space_potential, cubical, lengths)

    def substep(pair: tuple[Electron, Electron], h: Scalar) -> tuple[Electron, Electron]:
        half_rotor = (0.5 * h * time_potential * charge_plane).exp()          # [...] Even+[V]
        return integrators.strang_leapfrog_step(
            pair[0], pair[1], off_diagonal, off_diagonal, lambda cur: half_rotor * cur, h,
        )

    @jax.jit
    def advance_frame(pair: tuple[Electron, Electron]) -> tuple[Electron, Electron]:
        return jax.lax.fori_loop(
            0, n_substeps,
            lambda _, current: integrators.yoshida_step(current, substep, dt),
            pair,
        )

    even = 0.5 * (initial + temporal_parity(initial))                         # [...] Electron+[V]
    odd = 0.5 * (initial - temporal_parity(initial))                          # [...] Electron+[V]
    pair = (even, odd)
    yield even + odd
    for _ in range(1, n_frames):
        pair = advance_frame(pair)
        yield pair[0] + pair[1]


def diagonalize_axial_subspace(
    modes: Electron,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> tuple[Scalar, Electron]:
    """Diagonalizing `axial_angular_momentum` inside a degenerate molecular shell returns its eigenvalues (`[...] Scalar+`) and circulating eigenstates (`[...] Electron+[V]`)."""
    return solvers.operator_matrix_eigh(
        lambda block: axial_angular_momentum(block, cubical, lengths),
        modes,
    )


def cloverleaf_superposition(
    pi_12_modes: Electron,
    pi_32_modes: Electron,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> tuple[Electron, Electron]:
    """Spin-aligned `J_x = +3/2` and `J_x = -1/2` states (`Electron+[V]`, `Electron+[V]`) form a four-lobe standing `2p pi_y` orbital evolving under the generator."""
    _, modes_12 = diagonalize_axial_subspace(pi_12_modes, cubical, lengths)   # [4] Electron+[V]
    _, modes_32 = diagonalize_axial_subspace(pi_32_modes, cubical, lengths)   # [4] Electron+[V]
    # Pick J_x = +3/2 (index -1) and align its J_x = -1/2 partner sharing spin_x = +1/2.
    mode_32 = modes_32[-1]                                                    # Electron+[V]
    mode_12_a = modes_12[0]                                                   # Electron+[V]
    mode_12_b = charge_plane * mode_12_a                                      # Electron+[V]
    # Weight by (z^2 - y^2) / (y^2 + z^2 + eps) so the four cloverleaf lobes stand vertically in the xz plane.
    positions = site_positions(cubical, lengths)                              # Position-[V]
    y_squared = (mv.y & positions).squared()                                  # Scalar+[V]
    z_squared = (mv.z & positions).squared()                                  # Scalar+[V]
    quadrupole_weight = (z_squared - y_squared) / (y_squared + z_squared + 1e-6)   # Scalar+[V]
    overlap_a = inner_product(mode_32, quadrupole_weight * mode_12_a)         # [] Scalar+
    overlap_b = inner_product(mode_32, quadrupole_weight * mode_12_b)         # [] Scalar+
    overlap_norm = (overlap_a.squared() + overlap_b.squared()).clip(1e-16, None).square_root()   # [] Scalar+
    aligned_mode = (overlap_a / overlap_norm) * mode_12_a + (overlap_b / overlap_norm) * mode_12_b   # Electron+[V]
    return mode_32, aligned_mode / inner_product(aligned_mode, aligned_mode).square_root()
