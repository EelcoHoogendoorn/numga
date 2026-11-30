"""This module models a relativistic fermion in spacetime joined with a four-dimensional internal mass sphere.

A single even-grade fermion field `fermion` in `Algebra("x+y+z+t-") * Algebra("s+a+d+e+")` satisfies
the massless eight-dimensional equation `(spacetime_derivative - potential * sa) fermion + fermion *
(mass * n) == 0`, where `n` is a unit vector on the compact three-sphere spanned by `(s, a, d, e)`.
Left-acting electromagnetic gauge rotors lie in the charge plane `sa`, which commutes with spacetime
transport and with right-acting mass multiplication for every orientation on the sphere.

Two physical regimes arise from this single operator. When `n` points uniformly along `s`, the
equation describes a relativistic electron with dispersion `E^2 = p^2 + M^2`, electromagnetic phase
covariance, and charge conjugation under the reflection `a`. When `n` winds over the compact
three-sphere with topological charge `B`, opposite spacetime parities inside `fermion` split the
mass direction into conjugate pion rotors on opposite halves that bind a chiral quark. Periodic
spatial fields live on the vertices of a periodic cubical torus, with real spectral differentiation
in `numerical.py`, block eigensolves in `examples.util.solvers`, and time stepping in
`examples.util.integrators`.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial
from math import prod

import jax
import jax.numpy as jnp
import numpy as np

from examples.standard_model.compactified_mass import numerical
from examples.util import integrators, solvers
from numga import Algebra, concatenate, stack
from numga.backend.jax import JaxContext
from numga.topology import Cubical

jax.config.update("jax_enable_x64", True)

# Eight-dimensional spacetime (x+y+z+t-) joined with the four-dimensional compact mass sphere (s+a+d+e+).
spacetime = Algebra("x+y+z+t-")
mass_space = Algebra("s+a+d+e+")
ga = spacetime * mass_space
context = JaxContext(ga, execution="sparse")
mv = context.multivector

Scalar = ga.gatype.scalar()                                                   # Scalar+
Fermion = ga.gatype.even()                                                    # Even+
OddFermion = ga.gatype.odd()                                                  # Odd+
SpacetimeVector = ga.gatype.vector().derive.within(spacetime)                 # Vector+
Current = SpacetimeVector.derive.dual                                         # Antivector-
MassVector = ga.gatype.vector().derive.within(mass_space)                     # Vector+

# Positive-definite complementary duality map turning every even fermion into its intrinsic dual readout.
fermion_duality = (mv.t >> Fermion).dual_inverse()                            # [] Fermion- <- Fermion+
# Canonical skew-adjoint phase commuting with spacetime transport and right-acting compact mass.
chiral_phase = mv.xyzt * Fermion * mv.sade                                    # [] Fermion+ <- Fermion+
# Temporal parity involution anticommuting with spatial derivatives, magnetic potentials, and compact mass.
temporal_parity = mv.t * Fermion * mv.t.inverse()                             # [] Fermion+ <- Fermion+
# Symmetric spin operator in the xy plane carrying eigenvalues +1/2 and -1/2.
spin_z = -0.5 * chiral_phase(mv.xy * Fermion)                                 # [] Fermion+ <- Fermion+

# Canonical pseudoscalars, U(1) charge plane, and orthonormal spacetime and mass-sphere basis vectors.
spacetime_pseudoscalar = mv.xyzt                                              # [] Fermion+
mass_pseudoscalar = mv.sade                                                   # [] Fermion+
charge_plane = mv.sa                                                          # [] Fermion+
space_axes = stack((mv.x, mv.y, mv.z))                                        # [3] SpacetimeVector+
mass_axes = stack((mv.s, mv.a, mv.d, mv.e))                                   # [4] MassVector+

# Reflection versors for spatial mirror, electron charge conjugation, pion parity, and chiral parity.
spatial_mirror = mv.x                                                         # [] SpacetimeVector+
charge_mirror = mv.a                                                          # [] MassVector+
pion_parity = mv.ade                                                          # [] OddFermion+
chiral_parity = mv.xade                                                       # [] Fermion+


# --- math -----------------------------------------------------------------------------
def project_sector(state: Fermion, mass_sign: int, spin_sign: int, charge_sign: int) -> Fermion:
    """This projection restricts `state` to the joint eigenspace of left `sade`, right `zt`, and
    chiral-charge synchronization `-chiral_phase(sa * state)`, isolating one sixteen-dimensional
    irreducible sector."""
    mass_half = 0.5 * (state + mass_sign * (mass_pseudoscalar * state))       # [...] Fermion+
    spin_half = 0.5 * (mass_half + spin_sign * (mass_half * mv.zt))           # [...] Fermion+
    sync_state = -chiral_phase(charge_plane * spin_half)                      # [...] Fermion+
    return 0.5 * (spin_half + charge_sign * sync_state)


def project_electron_flavour(state: Fermion) -> Fermion:
    """This projection restricts `state` to one decoupled eight-dimensional single-flavour electron
    sector inside the `(1, 1, 1)` subspace for uniform mass along `s`."""
    sector = project_sector(state, 1, 1, 1)                                   # [...] Fermion+
    return 0.5 * (sector - mv.de * sector * mv.de)


def sector_orthonormal_basis(
    mass_sign: int,
    spin_sign: int,
    charge_sign: int,
) -> tuple[Fermion, Fermion, Fermion]:
    """The returned triple holds an eight-element orthonormal basis, its chiral-phase image, and its
    complementary dual readout basis for the `(mass_sign, spin_sign, charge_sign)` sector."""
    # Four spacetime-parity seeds crossed with two mass-isospin seeds span all sixteen real sector dimensions.
    spacetime_seeds = stack((mv.scalar(), mv.xz, mv.ts, mv.xs))               # [4] Fermion+
    isospin_seeds = stack((mv.scalar(), mv.sd))                               # [2] Fermion+
    seeds = (spacetime_seeds[:, None] * isospin_seeds[None, :]).reshape(8)    # [8] Fermion+
    basis = project_sector(seeds, mass_sign, spin_sign, charge_sign) * np.sqrt(8.0)  # [8] Fermion+
    basis_i = chiral_phase(basis)                                             # [8] Fermion+
    return basis, basis_i, fermion_duality(basis)


# Canonical irreducible sector (P=+1, R=+1, Q=+1), where chiral_phase and left sa coincide, and its single-flavour basis.
sector_basis, sector_basis_i, sector_dual_basis = sector_orthonormal_basis(1, 1, 1)  # [8] Fermion+, [8] Fermion+, [8] Fermion-
electron_basis = concatenate((sector_basis[::2], sector_basis_i[::2]), axis=0)       # [8] Fermion+


def compactified_generator(
    mass_direction: MassVector,
    mass: float,
    state: Fermion,
    spatial_deriv: OddFermion,
    potential: SpacetimeVector,
) -> Fermion:
    """This skew-adjoint time-evolution generator isolates the time rate along `t` from
    `(spacetime_derivative - potential * sa) state + state * (mass * mass_direction) == 0`."""
    # Left-multiplying by `t` splits the spatial Dirac derivative and four-potential into relative planes and voltage.
    covariant_space = spatial_deriv - potential * (charge_plane * state)      # [...] OddFermion+
    return mv.t * (covariant_space + state * (mass * mass_direction))


def probability_current(state: Fermion) -> Current:
    """The intrinsic spacetime probability four-current pairs with `t` to read probability density
    and with `x`, `y`, and `z` to read spatial flux."""
    flux = (fermion_duality(state) & ((-mv.t * SpacetimeVector) * state)).select[0]  # [...] Scalar+ <- SpacetimeVector+
    current = flux.batch().adjugate()(mv.scalar().dual())
    return current.field() if state.gatype.fields else current


def baryon_density(mass_direction: MassVector, grad_mass: MassVector) -> Scalar:
    """The topological baryon density pulls the unit three-sphere volume blade back to physical
    space as `-(n ^ d_x n ^ d_y n ^ d_z).scalar_product(sade) / (2 pi^2)`."""
    mass_volume = mass_direction ^ grad_mass[..., 0] ^ grad_mass[..., 1] ^ grad_mass[..., 2]  # Fermion+[V]
    return -mass_volume.scalar_product(mass_pseudoscalar) / (2 * np.pi ** 2)


def variational_mass_force(mass_direction: MassVector, mass: float, state: Fermion) -> MassVector:
    """The tangent variational force exerted by a bound quark state onto the unit compact mass
    sphere equals minus the mass-energy gradient projected orthogonal to `mass_direction`."""
    mass_energy = (fermion_duality(state) & (mass * mv.t * chiral_phase(state) * MassVector)).select[0]  # (Scalar+ <- MassVector+)[V]
    gradient = mass_energy.batch().adjugate()(mv.scalar().dual()).dual().field()  # MassVector+[V]
    # Projecting `-dE_mass / dn` orthogonal to `mass_direction` keeps back-reaction tangent to the three-sphere.
    return -gradient + (gradient | mass_direction) * mass_direction


def cell_volume(cubical: Cubical, lengths: tuple[float, ...]) -> float:
    """One periodic cell of `cubical` spanning `lengths` has this volume."""
    return prod(length / n for length, n in zip(lengths, cubical.shape))


@partial(jax.jit, static_argnames=("cubical", "lengths"))
def _apply_generator(
    state: Fermion,
    mass_direction: MassVector,
    mass: float,
    potential: SpacetimeVector,
    cubical: Cubical,
    lengths: tuple[float, ...],
) -> Fermion:
    deriv = numerical.spectral_derivative(state, space_axes[:cubical.n_dim], cubical, lengths)
    return compactified_generator(mass_direction, mass, state, deriv, potential)


@partial(jax.jit, static_argnames=("cubical", "lengths"))
def _apply_hamiltonian(
    states: Fermion,
    mass_direction: MassVector,
    mass: float,
    potential: SpacetimeVector,
    cubical: Cubical,
    lengths: tuple[float, ...],
) -> Fermion:
    deriv = numerical.spectral_derivative(states, space_axes[:cubical.n_dim], cubical, lengths)
    return chiral_phase(compactified_generator(mass_direction, mass, states, deriv, potential))


@partial(jax.jit, static_argnames=("cubical", "lengths", "single_flavour", "sector_signs"))
def _apply_precond(
    states: Fermion,
    inv_precond: jax.Array,
    cubical: Cubical,
    lengths: tuple[float, ...],
    single_flavour: bool,
    sector_signs: tuple[int, int, int],
) -> Fermion:
    filtered = numerical.spectral_filter(states, cubical, lengths, inv_precond)  # [...] Fermion+[V]
    if single_flavour:
        return project_electron_flavour(filtered)
    return project_sector(filtered, *sector_signs)


def _split_potential(potential: SpacetimeVector) -> tuple[Scalar, SpacetimeVector]:
    """Splits spacetime `potential` into its scalar voltage component `-(potential | t)` and purely
    spatial magnetic vector potential."""
    time_potential = -(potential | mv.t)                                      # [...] Scalar+[V]
    return time_potential, potential - time_potential * mv.t


def leapfrog_step(
    state: Fermion,
    mass_direction: MassVector,
    mass: float,
    potential: SpacetimeVector,
    cubical: Cubical,
    lengths: tuple[float, ...],
    dt: float,
) -> Fermion:
    """One time-reversible Strang-split staggered leapfrog step advances `state` by `dt` under
    `compactified_generator`, applying the temporal potential as an exact local phase rotor in `sa`."""
    solvers.clear_caches(("leapfrog", state.shape, cubical.shape))
    time_potential, space_potential = _split_potential(potential)
    half_rotor = (0.5 * dt * time_potential * charge_plane).exp()             # [...] Even+[V]
    off_diagonal = lambda current: _apply_generator(current, mass_direction, mass, space_potential, cubical, lengths)
    even = 0.5 * (state + temporal_parity(state))
    odd = 0.5 * (state - temporal_parity(state))
    next_even, next_odd = integrators.strang_leapfrog_step(
        even, odd, off_diagonal, off_diagonal, lambda current: half_rotor * current, dt,
    )
    return next_even + next_odd


def evolve_states(
    initial: Fermion,
    mass_direction: MassVector,
    mass: float,
    potential: SpacetimeVector,
    cubical: Cubical,
    lengths: tuple[float, ...],
    n_frames: int,
    duration: float,
    n_substeps: int,
) -> Iterator[Fermion]:
    """Yields `n_frames` typed `Fermion+[V]` states integrated directly under the pure-real
    `compactified_generator` by explicit Strang-split staggered leapfrog stepping."""
    sub_dt = (duration / max(n_frames - 1, 1)) / n_substeps
    solvers.clear_caches(("leapfrog", initial.shape, cubical.shape))
    time_potential, space_potential = _split_potential(potential)
    half_rotor = (0.5 * sub_dt * time_potential * charge_plane).exp()         # [...] Even+[V]
    off_diagonal = lambda current: _apply_generator(current, mass_direction, mass, space_potential, cubical, lengths)
    even = 0.5 * (initial + temporal_parity(initial))
    odd = 0.5 * (initial - temporal_parity(initial))
    for cur_even, cur_odd in integrators.evolve_strang_leapfrog(
        even, odd, off_diagonal, off_diagonal, lambda current: half_rotor * current, sub_dt, n_substeps, n_frames,
    ):
        yield cur_even + cur_odd


def solve_compactified_modes(
    mass_direction: MassVector,
    mass: float,
    cubical: Cubical,
    lengths: tuple[float, ...],
    potential: SpacetimeVector,
    initial_modes: Fermion,
    shift: float,
    n_target: int,
    tol: float,
    max_iter: int,
    single_flavour: bool,
    sector_signs: tuple[int, int, int],
) -> tuple[Scalar, Fermion, Scalar, Scalar]:
    """The signed eigenpairs of the compactified-mass Hamiltonian nearest `shift` are solved by
    spectrally preconditioned real block LOBPCG, with `modes` normalized to unit volume integral."""
    gap_scale = max(abs(mass - abs(shift)), 0.35 * mass)
    inv_precond = jnp.asarray(1.0 / (numerical.wavenumber_squared(cubical, lengths) + gap_scale ** 2), dtype=jnp.float64)
    energies, raw_modes, residuals, mode_norms = solvers.solve_shifted_modes(
        lambda states: _apply_hamiltonian(states, mass_direction, mass, potential, cubical, lengths),
        lambda states: _apply_precond(states, inv_precond, cubical, lengths, single_flavour, sector_signs),
        initial_modes,
        shift,
        n_target,
        tol,
        max_iter,
    )
    return energies, raw_modes / np.sqrt(cell_volume(cubical, lengths)), residuals, mode_norms


def align_orbiting_superposition(
    shell_a: Fermion,
    shell_b: Fermion,
    cubical: Cubical,
    lengths: tuple[float, ...],
    chirality: int,
    mix_a: float,
    mix_b: float,
) -> tuple[Fermion, Scalar]:
    """Two degenerate mode shells are aligned along the leading singular vector of the equatorial
    dipole operator `x * state + chirality * y * chiral_phase(state)` to form a normalized orbiting
    superposition and its dipole coupling."""
    positions = site_positions(cubical, lengths)                              # Current-[V]
    volume = cell_volume(cubical, lengths)
    dipole_b = (mv.x & positions) * shell_b + chirality * (mv.y & positions) * chiral_phase(shell_b)
    overlap = solvers.inner_gram(shell_a, dipole_b) * volume                  # [..., ...] Scalar+
    u_vec, sigma_max, v_vec = solvers.leading_svd(overlap)                    # [..., 1] Scalar+, [] Scalar+, [..., 1] Scalar+
    mode_a = solvers.combine_batch(u_vec, shell_a)[0]                         # Fermion+[V]
    mode_b = solvers.combine_batch(v_vec, shell_b)[0]                         # Fermion+[V]
    combined = mix_a * mode_a + mix_b * mode_b                                # Fermion+[V]
    norm = ((fermion_duality(combined) & combined).select[0].sites.sum() * volume).square_root()  # [] Scalar+
    return combined / norm, sigma_max


# --- Independent 7D classic chiral-quark benchmark (Algebra("x+y+z+t-") * Algebra("a+d+e+")) ---
ref_ga = Algebra("x+y+z+t-") * Algebra("a+d+e+")
ref_context = JaxContext(ref_ga, execution="sparse")
rmv = ref_context.multivector
RefQuark = ref_ga.gatype.even()                                               # Even+
ref_space_axes = stack((rmv.x, rmv.y, rmv.z))                                 # [3] Vector+
ref_pion_blades = stack((rmv.de, rmv.ea, rmv.ad))                             # [3] RefQuark+


def _project_ref_sector(state: RefQuark) -> RefQuark:
    """This projection restricts a seven-dimensional even quark to the sixteen-dimensional
    two-flavour chiral-quark ideal."""
    return 0.5 * (state - state * rmv.xyad)


ref_sta_seeds = stack((rmv.scalar(), rmv.yz, rmv.tx, rmv.tz))                 # [4] RefQuark+
ref_basis = _project_ref_sector(
    stack((ref_sta_seeds * rmv.scalar(), ref_sta_seeds * rmv.de)).reshape(8)
) * np.sqrt(2.0)                                                              # [8] RefQuark+
ref_basis_i = ref_basis * rmv.xy                                              # [8] RefQuark+


@partial(jax.jit, static_argnames=("cubical", "lengths"))
def _apply_ref_hamiltonian(
    states: RefQuark,
    sigma: Scalar,
    pion_bivector: RefQuark,
    mass: float,
    cubical: Cubical,
    lengths: tuple[float, ...],
) -> RefQuark:
    """The seven-dimensional two-flavour chiral-quark Hamiltonian acts on `states` for the given
    `sigma` and `pion_bivector` fields."""
    deriv = numerical.spectral_derivative(states, ref_space_axes[:cubical.n_dim], cubical, lengths)
    kinetic = (rmv.t * deriv) * rmv.xy                                        # [...] RefQuark+[V]
    mass_term = mass * (
        rmv.t >> (sigma * states + rmv.xyzt * pion_bivector * states * rmv.xy)
    )                                                                         # [...] RefQuark+[V]
    return kinetic + mass_term


@partial(jax.jit, static_argnames=("cubical", "lengths"))
def _apply_ref_precond(
    states: RefQuark,
    inv_precond: jax.Array,
    cubical: Cubical,
    lengths: tuple[float, ...],
) -> RefQuark:
    """The spectral preconditioner filters `states` and projects the result onto the
    seven-dimensional chiral-quark ideal."""
    return _project_ref_sector(numerical.spectral_filter(states, cubical, lengths, inv_precond))


def solve_reference_chiral_quarks(
    mass_direction: MassVector,
    mass: float,
    cubical: Cubical,
    lengths: tuple[float, ...],
    initial_modes: RefQuark,
    n_target: int,
    tol: float,
    max_iter: int,
) -> tuple[Scalar, RefQuark, Scalar, Scalar]:
    """The eigenpairs nearest zero energy of the seven-dimensional two-flavour chiral-quark
    Hamiltonian are solved on the compact-sphere components of `mass_direction`."""
    sigma = ref_context.include_from_algebra(mass_direction & mv.s.dual_inverse())  # Scalar+[V]
    pion_comps = stack([
        ref_context.include_from_algebra(mass_direction & axis.dual_inverse())
        for axis in (mv.a, mv.d, mv.e)
    ], axis=-1)                                                               # [3] Scalar+[V]
    pion_bivector = (ref_pion_blades * pion_comps).sum(axis=-1)               # RefQuark+[V]
    inv_precond = jnp.asarray(1.0 / (numerical.wavenumber_squared(cubical, lengths) + mass ** 2), dtype=jnp.float64)
    energies, modes, residuals, mode_norms = solvers.solve_shifted_modes(
        lambda states: _apply_ref_hamiltonian(states, sigma, pion_bivector, mass, cubical, lengths),
        lambda states: _apply_ref_precond(states, inv_precond, cubical, lengths),
        initial_modes,
        0.0,
        n_target,
        tol,
        max_iter,
    )
    return (
        context.include_from_algebra(energies),
        modes,
        context.include_from_algebra(residuals),
        context.include_from_algebra(mode_norms),
    )


# --- plumbing -------------------------------------------------------------------------
def site_coordinates(cubical: Cubical, lengths: tuple[float, ...]) -> np.ndarray:
    """The centered Cartesian coordinates (`[V, n_dim]`) locate every vertex on `cubical` spanning `lengths`."""
    spacings = np.asarray(lengths, dtype=float) / np.asarray(cubical.shape, dtype=float)
    return (cubical.coordinates - np.asarray(cubical.shape) // 2) * spacings


def site_positions(cubical: Cubical, lengths: tuple[float, ...]) -> Current:
    """The intrinsic spatial vertex displacements (`Current-[V]`) are centered at the torus origin."""
    coords = jnp.asarray(site_coordinates(cubical, lengths), dtype=jnp.float64)  # [V, n_dim]
    return (space_axes[:cubical.n_dim].dual() * coords).sum(axis=-1).field()


def mass_vector(components: np.ndarray) -> MassVector:
    """The internal mass field (`MassVector+[V]`) combines the four mass-sphere basis vectors `(s, a, d, e)` with `components`."""
    return (mass_axes * jnp.asarray(components, dtype=jnp.float64)).sum(axis=-1).field()


def spacetime_potential(vector_potential: np.ndarray, scalar_potential: np.ndarray) -> SpacetimeVector:
    """The electromagnetic four-potential (`SpacetimeVector+[V]`) combines `vector_potential` along `(x, y, z)` and `-scalar_potential` along `t`."""
    n_dim = vector_potential.shape[-1]
    vec_j = jnp.asarray(vector_potential, dtype=jnp.float64)                  # [V, n_dim]
    scal_j = jnp.asarray(scalar_potential, dtype=jnp.float64)                 # [V]
    return ((space_axes[:n_dim] * vec_j).sum(axis=-1) - scal_j * mv.t).field()
