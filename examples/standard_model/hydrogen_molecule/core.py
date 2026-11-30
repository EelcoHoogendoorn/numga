"""This module models coupled three-dimensional covalent hydrogen molecule dynamics combining two charged topological Skyrmion protons with a shared relativistic electron cloud in an eight-dimensional real geometric algebra on a periodic cubical torus.

In the spacetime algebra `x+ y+ z+ t-` joined with the internal space `s+ a+ d+ e+`, two protons evolve on the vertices of a periodic cubical torus as one unit chiral rotor field `Chiral+[V]` in `a+ d+ e+`. Their left-invariant spatial currents determine the `L_2 + L_4` Skyrme energy, the topological baryon charge density `(L_x * L_y * L_z).select[0] / (2 pi^2)`, and the symmetric positive-definite kinetic duality map `Momentum- <- Turning+`. Conjugate nuclear momentum lives in the intrinsic complementary space `Momentum-[V]`, pairs with turning rates through `momentum & rate`, and obeys an Euler-Poincaré equation inverted directly by `inertia.solve(momentum)`.

Two spin-paired electrons occupy one spatial even-grade field selected by the idempotent projector `electron_sector`, driven by an observer split along `t` with compact mass along `s`, electric coupling in `sa`, and positive-definite probability density `(electron_duality(electron) & electron).select[0]`. Periodic spectral Poisson solves yield nuclear potential `phi_nuclear` and single-electron potential `phi_electron` so that an electron feels `phi_nuclear + phi_electron` while protons feel the neutral total potential `phi_nuclear + 2 * phi_electron`, conserving total coupled energy and topological winding simultaneously.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import cache, partial
from math import prod
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from examples.standard_model.hydrogen_molecule import numerical
from examples.util.integrators import leapfrog_step
from examples.util.solvers import solve_self_consistent_ground_state
from numga import Algebra, stack
from numga.backend.jax import JaxContext, derivative
from numga.sparse import Sparse
from numga.topology import Cubical

jax.config.update("jax_enable_x64", True)

# Eight-dimensional spacetime (x+y+z+t-) joined with a four-dimensional compact mass sphere (s+a+d+e+).
spacetime = Algebra("x+y+z+t-")
mass_sphere = Algebra("s+a+d+e+")
isospin = Algebra("a+d+e+")
ga = spacetime * mass_sphere
context = JaxContext(ga, execution="sparse")
mv = context.multivector

Scalar = ga.gatype.scalar()                                                   # Scalar+
SpacetimeVector = ga.gatype.vector().derive.within(spacetime)                 # Vector+
Point = SpacetimeVector.derive.dual                                           # Antivector-
MassVector = ga.gatype.vector().derive.within(mass_sphere)                    # Vector+
Chiral = ga.gatype.rotor().derive.within(isospin)                             # Rotor+
Turning = ga.gatype.bivector().derive.within(isospin)                         # Bivector+
Momentum = Turning.derive.dual                                                # Antibivector-
Electron = ga.gatype.even().derive.within(spacetime * Algebra("s+a+"))        # Even+
OddElectron = ga.gatype.odd().derive.within(spacetime * Algebra("s+a+"))      # Odd+
Inertia = ga.gatype((Momentum, Turning))

# Four-dimensional spacetime volume blade, compact mass axis, electric charge plane, and basis axes.
spacetime_volume = mv.xyzt                                                    # [] Quadvector+
electron_mass_axis = mv.s                                                     # [] MassVector+
charge_plane = mv.sa                                                          # [] Bivector+
spatial_axes = stack((mv.x, mv.y, mv.z))                                      # [3] SpacetimeVector+
turning_axes = stack((mv.de, mv.ea, mv.ad))                                   # [3] Turning+

# Positive-definite complementary duality map turning every even electron into its intrinsic dual readout.
electron_duality = (mv.t >> Electron).dual_inverse()                          # [] Electron- <- Electron+

# Static linear projectors and molecular symmetry involutions on the 32-blade even electron space.
temporal_parity = mv.t * Electron * mv.t.inverse()                            # [] Electron+ <- Electron+
spin_projector = 0.5 * (Electron + Electron * mv.zt)                          # [] Electron+ <- Electron+
chiral_projector = 0.5 * (Electron + spacetime_volume * Electron * charge_plane)  # [] Electron+ <- Electron+
electron_sector = chiral_projector(spin_projector)                            # [] Electron+ <- Electron+
parity_sign = mv.sat * Electron * electron_mass_axis                          # [] Electron+ <- Electron+
upper_projector = 0.5 * (Electron + parity_sign)                              # [] Electron+ <- Electron+
axial_rotation = charge_plane * mv.yz * Electron                              # [] Electron+ <- Electron+
axial_projector = 0.5 * (Electron + axial_rotation)                           # [] Electron+ <- Electron+

# Unit-normalized positive-energy rest electron aligned with the bond axis (parity +1, axial C_2x +1).
seed_projected = axial_projector(upper_projector(electron_sector(mv.scalar() + mv.xz)))  # [] Electron+
rest_seed = seed_projected / (electron_duality(seed_projected) & seed_projected).select[0].square_root()  # [] Electron+


class MoleculeParameters(NamedTuple):
    """This record stores the physical couplings governing coupled topological protons and relativistic electrons on a periodic cubical torus."""

    kappa_skyrme: float
    skyrme_c4: float
    pion_mass: float
    electron_mass: float
    alpha_em: float
    n_electrons: float
    nuclear_charge: float


# --- plumbing -------------------------------------------------------------------------
def cell_volume(cubical: Cubical, lengths: tuple[float, float, float]) -> float:
    """One periodic cell of `cubical` spanning `lengths` has this scalar volume."""
    return prod(length / n for length, n in zip(lengths, cubical.shape))


def integrate(field: Scalar, cubical: Cubical, lengths: tuple[float, float, float]) -> Scalar:
    """Summing vertex values weighted by `cell_volume` integrates `field` (`[...] Scalar+[V]`) over `cubical`."""
    return field.sites.sum() * cell_volume(cubical, lengths)


def site_coordinates(cubical: Cubical, lengths: tuple[float, float, float]) -> np.ndarray:
    """Centered Cartesian coordinates (`[V, 3]`) locate every vertex on `cubical` spanning `lengths`."""
    spacings = np.asarray(lengths, dtype=float) / np.asarray(cubical.shape, dtype=float)
    return (cubical.coordinates - np.asarray(cubical.shape) // 2) * spacings


def site_positions(cubical: Cubical, lengths: tuple[float, float, float]) -> Point:
    """Intrinsic spatial vertex displacements (`Point-[V]`) centre on the torus midpoint."""
    coords = jnp.asarray(site_coordinates(cubical, lengths), dtype=jnp.float64)   # [V, 3]
    return (spatial_axes.dual() * coords).sum(axis=-1).field()


@cache
def reflection_operator(cubical: Cubical, axes: tuple[int, ...]) -> Sparse:
    """A vertex permutation `Sparse` operator reverses coordinates along `axes` of `cubical`."""
    coords = cubical.coordinates.copy()                                       # [V, 3]
    for ax in axes:
        coords[:, ax] = cubical.shape[ax] - 1 - coords[:, ax]
    perm = np.ravel_multi_index(coords.T, cubical.shape)                      # [V]
    return Sparse.selection(perm, cubical.n_vertices)


@cache
def roll_operator(cubical: Cubical, shift: int, axis: int) -> Sparse:
    """A periodic vertex shift `Sparse` operator rolls `cubical` by `shift` steps along `axis`."""
    coords = cubical.coordinates.copy()                                       # [V, 3]
    coords[:, axis] = (coords[:, axis] - shift) % cubical.shape[axis]
    perm = np.ravel_multi_index(coords.T, cubical.shape)                      # [V]
    return Sparse.selection(perm, cubical.n_vertices)


@cache
def central_difference_operators(cubical: Cubical, lengths: tuple[float, float, float]) -> tuple[Sparse, Sparse, Sparse]:
    """Three skew-adjoint centered-difference `Sparse` operators `(dx, dy, dz)` (`Scalar+[V <- V]`) differentiate vertex fields along the directed edges of `cubical`."""
    V = cubical.n_vertices
    edges = cubical.elements[1]                                               # [E, 2]
    operators = []
    for axis, (n_axis, length) in enumerate(zip(cubical.shape, lengths)):
        spacing = length / n_axis
        forward_heads = edges[axis * V : (axis + 1) * V, 1]                   # [V]
        forward_shift = Sparse.selection(forward_heads, V)                    # Scalar+[V <- V]
        operators.append((forward_shift - forward_shift.adjugate()) / (2.0 * spacing))
    return tuple(operators)


# --- math -----------------------------------------------------------------------------
def parity_symmetry_project(
    electron: Electron,
    parity: float,
    cubical: Cubical,
) -> Electron:
    """Spatial inversion (`+1` for `sigma_g` bonding, `-1` for `sigma_u*` antibonding, `0` for an
    isolated atom) composed with axial `C_2x` rotation projects an electron orbital onto exact
    molecular symmetry."""
    use_symmetry = jnp.abs(parity)
    invert = reflection_operator(cubical, (0, 1, 2))                          # Scalar+[V <- V]
    axial_flip = reflection_operator(cubical, (1, 2))                         # Scalar+[V <- V]
    inverted = parity_sign(invert * electron)                                 # [...] Electron+[V]
    parity_state = (1.0 - 0.5 * use_symmetry) * electron + (0.5 * parity) * inverted  # [...] Electron+[V]
    axial = axial_rotation(axial_flip * parity_state)                         # [...] Electron+[V]
    return (1.0 - 0.5 * use_symmetry) * parity_state + (0.5 * use_symmetry) * axial


def upper_electron_density(electron: Electron) -> Scalar:
    """The positive-energy rest-frame projection `upper_projector(electron)` yields the large
    electron probability density whose central midplane node vanishes identically on `sigma_u*`."""
    large = upper_projector(electron)                                         # [...] Electron+[V]
    return (electron_duality(large) & large).select[0]


def electron_inner(
    left: Electron,
    right: Electron,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> Scalar:
    """Torus-integrated complementary pairing `(electron_duality(left) & right).select[0]` is the
    positive-definite real inner product between two electron fields."""
    return integrate((electron_duality(left) & right).select[0], cubical, lengths)


def normalize_electron(
    electron: Electron,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> Electron:
    """Dividing `electron` by the square root of its integrated probability enforces unit
    single-electron norm."""
    return electron / electron_inner(electron, electron, cubical, lengths).square_root()


def compactified_generator(
    mass_direction: MassVector,
    mass: float,
    electron: Electron,
    spatial_grad: OddElectron,
    potential: SpacetimeVector,
) -> Electron:
    """The observer split along `t` isolates the real skew-adjoint time-evolution generator
    `d_t electron` from `(spacetime_derivative - potential * sa) electron + electron * (mass * mass_direction) == 0`."""
    covariant_space = spatial_grad - potential * (charge_plane * electron)    # [...] OddElectron+[V]
    return mv.t * (covariant_space + electron * (mass * mass_direction))


def dirac_hamiltonian(
    electron: Electron,
    mass: float,
    scalar_potential: Scalar,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> Electron:
    """Left multiplication of `compactified_generator` by `charge_plane` forms a symmetric
    relativistic Dirac Hamiltonian with bound states in `(0, +mass)`."""
    spatial_grad = numerical.spectral_derivative(electron, spatial_axes, cubical, lengths)   # [...] OddElectron+[V]
    potential = -scalar_potential * mv.t                                      # [...] SpacetimeVector+[V]
    return charge_plane * compactified_generator(electron_mass_axis, mass, electron, spatial_grad, potential)


def cell_currents(
    chiral: Chiral,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> Turning:
    """Cube-averaged corners and staggered opposite-face differences on `cubical` form left-invariant
    spatial currents (`[3] Turning+[C]`) that prevent single-vertex topological unwinding."""
    mean = cubical.incidence[3, 0].mean(axis=0) * chiral                      # Chiral+[C]
    inverse = mean.reverse() / mean.scalar_norm_squared().clip(1e-16, None)   # Chiral+[C]
    face_means = cubical.incidence[2, 0].mean(axis=0) * chiral                # Chiral+[F]
    cube_faces = cubical.incidence[3, 2] * face_means                         # [6] Chiral+[C]
    spacings = jnp.asarray([length / n for length, n in zip(lengths, cubical.shape)], dtype=jnp.float64)
    cell_grad = (cube_faces[1::2] - cube_faces[0::2]) / spacings              # [3] Chiral+[C]
    return (inverse[None] * cell_grad).restrict[2]


def site_currents(
    chiral: Chiral,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> Turning:
    """Centered periodic vertex differences form local left-invariant spatial currents
    (`[3] Turning+[V]`) entering the Skyrme kinetic duality map."""
    dx, dy, dz = central_difference_operators(cubical, lengths)
    central_grad = stack((dx * chiral, dy * chiral, dz * chiral), axis=0)     # [3] Chiral+[V]
    return (chiral.reverse()[None] * central_grad).restrict[2]


def baryon_density(
    chiral: Chiral,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> Scalar:
    """The topological baryon charge density `(L_x * L_y * L_z).select[0] / (2 pi^2)` sits on the
    electron vertices (`Scalar+[V]`) and integrates to `B = +2` for a proton pair."""
    grad = numerical.spectral_gradient(chiral, cubical, lengths)              # [3] Chiral+[V]
    currents = (chiral.reverse()[None] * grad).restrict[2]                    # [3] Turning+[V]
    return (currents[0] * currents[1] * currents[2]).select[0] / (2.0 * np.pi ** 2)


def baryon_number(
    chiral: Chiral,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> Scalar:
    """Integrating `baryon_density` over `cubical` yields the total topological baryon charge."""
    return integrate(baryon_density(chiral, cubical, lengths), cubical, lengths)


def nuclear_charge_density(
    chiral: Chiral,
    nuclear_charge: float,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> Scalar:
    """Rescaling the vertex baryon density to exact integer topological charge `nuclear_charge` eliminates charge-leakage drift under self-Coulomb coupling."""
    density = baryon_density(chiral, cubical, lengths)                        # Scalar+[V]
    return (nuclear_charge / integrate(density, cubical, lengths)) * density


def proton_separation(
    chiral: Chiral,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> Scalar:
    """The baryon-weighted mean distance `2 * int |x| * rho / int rho` reads live separation between
    left and right `B = 1` Skyrmion protons along the bond axis by pairing with vertex positions."""
    density = baryon_density(chiral, cubical, lengths)                        # Scalar+[V]
    positions = site_positions(cubical, lengths)                              # Point-[V]
    bond_distance = (spatial_axes[0] & positions).select[0].abs()             # Scalar+[V]
    return 2.0 * integrate(density * bond_distance, cubical, lengths) / integrate(density, cubical, lengths)


def skyrme_inertia(
    chiral: Chiral,
    params: MoleculeParameters,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> Inertia:
    """The symmetric positive-definite site-local Skyrme kinetic duality map
    (`[V] Momentum- <- Turning+`) combines quadratic time-derivative inertia with quartic commutator
    stabilization."""
    currents = site_currents(chiral, cubical, lengths).batch()                # [3, V] Turning+
    adjoint_action = currents.commutator(Turning)                             # [3, V] Turning+ <- Turning+
    return (2.0 * params.kappa_skyrme) * (
        Turning.dual() + 4.0 * params.skyrme_c4 * adjoint_action.adjugate()(adjoint_action.dual()).sum(axis=0)
    )


def skyrme_potential_energy(
    chiral: Chiral,
    params: MoleculeParameters,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> Scalar:
    """Geodesic edge Dirichlet energy, staggered quartic commutator stabilization on 3-cubes, and
    vertex pion mass potential integrate across `cubical` to the nuclear Skyrme potential energy."""
    tails, heads = cubical.incidence[1, 0] * chiral                           # Chiral+[E], Chiral+[E]
    spacings = np.asarray(lengths, dtype=float) / np.asarray(cubical.shape, dtype=float)
    inv_h2 = (mv.scalar() * jnp.asarray(np.repeat(1.0 / (spacings ** 2), cubical.n_vertices), dtype=jnp.float64)).field()  # Scalar+[E]
    # Geodesic nearest-neighbour edge energy penalizes alternating checkerboard modes.
    dirichlet = (2.0 * inv_h2 * (1.0 - tails.reverse().scalar_product(heads))).sites.sum()  # [] Scalar+
    currents = cell_currents(chiral, cubical, lengths)                        # [3] Turning+[C]
    quartic = (4.0 * params.skyrme_c4 * (
        currents[0].commutator(currents[1]).scalar_norm_squared()
        + currents[1].commutator(currents[2]).scalar_norm_squared()
        + currents[2].commutator(currents[0]).scalar_norm_squared()
    )).sites.sum()                                                            # [] Scalar+
    pion_potential = (2.0 * (params.pion_mass ** 2) * (1.0 - chiral.select[0])).sites.sum()  # [] Scalar+
    return params.kappa_skyrme * cell_volume(cubical, lengths) * (dirichlet + quartic + pion_potential)


def skyrme_kinetic_energy(
    chiral: Chiral,
    rate: Turning,
    params: MoleculeParameters,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> Scalar:
    """Half the integrated complementary pairing `inertia(rate) & rate` is the total nuclear kinetic
    energy."""
    inertia = skyrme_inertia(chiral, params, cubical, lengths)                # [V] Momentum- <- Turning+
    return 0.5 * integrate((inertia(rate.batch()) & rate.batch()).field(), cubical, lengths)


def coupled_potentials(
    chiral: Chiral,
    electron: Electron,
    nuclear_charge: float,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> tuple[Scalar, Scalar, Scalar, Scalar]:
    """Periodic Poisson solves for Skyrmion protons and one spatial electron orbital yield nuclear
    and single-electron charge densities and potentials
    `(rho_nuclear, rho_electron, phi_nuclear, phi_electron)`."""
    rho_nuclear = nuclear_charge_density(chiral, nuclear_charge, cubical, lengths)   # Scalar+[V]
    rho_electron = (electron_duality(electron) & electron).select[0]          # Scalar+[V]
    return (
        rho_nuclear,
        rho_electron,
        numerical.poisson(rho_nuclear, cubical, lengths),
        -numerical.poisson(rho_electron, cubical, lengths),
    )


@partial(jax.jit, static_argnames=("cubical", "lengths"))
def total_energy(
    chiral: Chiral,
    momentum: Momentum,
    electron: Electron,
    params: MoleculeParameters,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> tuple[Scalar, Scalar, Scalar, Scalar]:
    """Total coupled energy splits into `(total, skyrme_energy, em_energy, dirac_energy)`, conserved
    by simultaneous two-way Skyrme and Dirac evolution."""
    inertia = skyrme_inertia(chiral, params, cubical, lengths)                # [V] Momentum- <- Turning+
    rate = inertia.solve(momentum.batch()).field()                            # Turning+[V]
    skyrme_energy = (
        skyrme_kinetic_energy(chiral, rate, params, cubical, lengths)
        + skyrme_potential_energy(chiral, params, cubical, lengths)
    )

    rho_nuclear, rho_electron, phi_nuclear, phi_electron = coupled_potentials(
        chiral, electron, params.nuclear_charge, cubical, lengths,
    )
    nuclear_coulomb = 0.5 * params.alpha_em * integrate(rho_nuclear * phi_nuclear, cubical, lengths)   # [] Scalar+

    free_dirac = dirac_hamiltonian(electron, params.electron_mass, 0.0 * rho_nuclear, cubical, lengths)  # Electron+[V]
    dirac_energy = params.n_electrons * electron_inner(electron, free_dirac, cubical, lengths)           # [] Scalar+

    electron_nuclear = -params.n_electrons * params.alpha_em * integrate(rho_electron * phi_nuclear, cubical, lengths)
    partner_weight = jnp.maximum(params.n_electrons - 1.0, 0.0)
    electron_electron = -0.5 * params.n_electrons * partner_weight * params.alpha_em * integrate(
        rho_electron * phi_electron, cubical, lengths,
    )                                                                         # [] Scalar+
    em_energy = nuclear_coulomb + electron_nuclear + electron_electron        # [] Scalar+
    return skyrme_energy + em_energy + dirac_energy, skyrme_energy, em_energy, dirac_energy


@partial(jax.jit, static_argnames=("cubical", "lengths"))
def solve_electron_orbital(
    chiral: Chiral,
    initial_electron: Electron,
    params: MoleculeParameters,
    parity: float,
    n_iterations: int,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> tuple[Electron, Scalar, Scalar]:
    """Preconditioned folded-spectrum conjugate gradients with self-consistent electrostatic potential updates find a relativistic `sigma_g` (`+1`) or `sigma_u*` (`-1`) orbital, its single-electron eigenvalue, and its eigenproblem residual norm."""
    phi_nuclear = numerical.poisson(
        nuclear_charge_density(chiral, params.nuclear_charge, cubical, lengths), cubical, lengths,
    )                                                                         # Scalar+[V]
    partner_weight = jnp.maximum(params.n_electrons - 1.0, 0.0)
    shift = 0.25 * params.electron_mass
    k2 = numerical.wavenumber_squared(cubical, lengths)                       # [V]
    preconditioner = 1.0 / (
        (jnp.sqrt(jnp.asarray(k2, dtype=jnp.float64) + params.electron_mass ** 2) - shift) ** 2
        + 0.15 * params.electron_mass ** 2
    )
    parity_value = jnp.asarray(parity, dtype=jnp.float64)
    return solve_self_consistent_ground_state(
        lambda state, phi_electron: dirac_hamiltonian(
            state, params.electron_mass, -params.alpha_em * (phi_nuclear + partner_weight * phi_electron),
            cubical, lengths,
        ),
        initial_electron,
        0.0 * phi_nuclear,
        lambda state, phi_previous, mix: (
            (1.0 - mix) * phi_previous
            - mix * numerical.poisson((electron_duality(state) & state).select[0], cubical, lengths)
        ),
        shift,
        lambda left, right: electron_inner(left, right, cubical, lengths),
        lambda gradient: numerical.spectral_filter(gradient, cubical, lengths, preconditioner),
        lambda state: parity_symmetry_project(state, parity_value, cubical),
        n_iterations,
        12,
        0.35,
    )


def skyrme_torque(
    chiral: Chiral,
    rate: Turning,
    momentum: Momentum,
    phi_electron: Scalar,
    params: MoleculeParameters,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> Momentum:
    """Pulls back the coupled Skyrme-plus-electrostatic Lagrangian variation and coadjoint transport
    into intrinsic nuclear momentum rate `Momentum-[V]`."""
    rho_nuclear = nuclear_charge_density(chiral, params.nuclear_charge, cubical, lengths)
    phi_total = numerical.poisson(rho_nuclear, cubical, lengths) + params.n_electrons * phi_electron
    zero_turning = (0.0 * turning_axes.sum(axis=0))[None].broadcast_to((cubical.n_vertices,)).field()  # Turning+[V]

    def lagrangian_at_shift(theta: Turning) -> Scalar:
        shifted = (chiral * theta.exp()).normalized()                         # Chiral+[V]
        kinetic = skyrme_kinetic_energy(shifted, rate, params, cubical, lengths)   # [] Scalar+
        potential = skyrme_potential_energy(shifted, params, cubical, lengths)     # [] Scalar+
        coulomb = params.alpha_em * integrate(
            nuclear_charge_density(shifted, params.nuclear_charge, cubical, lengths) * phi_total,
            cubical, lengths,
        )                                                                     # [] Scalar+
        return kinetic - (potential + coulomb)

    torque = derivative(lagrangian_at_shift)(zero_turning).adjugate()(mv.scalar().dual()) / cell_volume(cubical, lengths)
    coadjoint = 2.0 * rate.batch().commutator(Turning).adjugate()(momentum.batch()).field()  # Momentum-[V]
    return torque + coadjoint


def electron_rate(
    electron: Electron,
    phi_nuclear: Scalar,
    params: MoleculeParameters,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> Electron:
    """Observer-split real Dirac generator `d_t electron` in the self-consistent nuclear and
    partner-electron electrostatic potential."""
    partner_weight = jnp.maximum(params.n_electrons - 1.0, 0.0)
    rho_electron = (electron_duality(electron) & electron).select[0]          # Scalar+[V]
    phi_electron = -numerical.poisson(rho_electron, cubical, lengths)         # Scalar+[V]
    effective_potential = -params.alpha_em * (phi_nuclear + partner_weight * phi_electron)  # Scalar+[V]
    spatial_grad = numerical.spectral_derivative(electron, spatial_axes, cubical, lengths)  # OddElectron+[V]
    return compactified_generator(
        electron_mass_axis, params.electron_mass, electron, spatial_grad, -effective_potential * mv.t,
    )


@partial(jax.jit, static_argnames=("cubical", "lengths"))
def coupled_rates(
    state: tuple[Chiral, Momentum, Electron],
    params: MoleculeParameters,
    damping: float,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> tuple[Chiral, Momentum, Electron]:
    """Simultaneous evaluation of the Euler-Poincare Skyrme torque and observer-split Dirac
    generator yields the instantaneous coupled state derivative `(d_chiral, d_momentum, d_electron)`."""
    chiral_state, momentum, electron = state
    chiral = chiral_state.normalized()                                        # Chiral+[V]
    _, _, phi_nuclear, phi_electron = coupled_potentials(chiral, electron, params.nuclear_charge, cubical, lengths)
    inertia = skyrme_inertia(chiral, params, cubical, lengths)                # [V] Momentum- <- Turning+
    rate = inertia.solve(momentum.batch()).field()                            # Turning+[V]
    dmomentum = skyrme_torque(chiral, rate, momentum, phi_electron, params, cubical, lengths) - damping * momentum
    delectron = electron_rate(electron, phi_nuclear, params, cubical, lengths)
    return chiral * rate, dmomentum, delectron


@partial(jax.jit, static_argnames=("cubical", "lengths", "n_substeps"))
def advance_coupled(
    chiral: Chiral,
    momentum: Momentum,
    electron: Electron,
    params: MoleculeParameters,
    cubical: Cubical,
    lengths: tuple[float, float, float],
    step_dt: float,
    n_substeps: int,
    damping: float,
) -> tuple[Chiral, Momentum, Electron]:
    """Fourth-order Yoshida composition of a symplectic Strang-split step compiled inside
    `jax.lax.fori_loop`: explicit Strang-split staggered leapfrog on the Dirac electron paired with
    generalized symplectic Lie-Verlet on the `Spin(3)` Skyrmion protons."""
    w1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
    w0 = -(2.0 ** (1.0 / 3.0)) / (2.0 - 2.0 ** (1.0 / 3.0))
    yoshida_weights = jnp.asarray([w1, w0, w1], dtype=jnp.float64)
    partner_weight = jnp.maximum(params.n_electrons - 1.0, 0.0)

    def free_dirac(state: Electron) -> Electron:
        spatial_grad = numerical.spectral_derivative(state, spatial_axes, cubical, lengths)
        return mv.t * (spatial_grad + state * (params.electron_mass * electron_mass_axis))

    def potential_turn(state: Electron, phi_nuc: Scalar, half_h: Scalar) -> Electron:
        rho_e = (electron_duality(state) & state).select[0]                   # Scalar+[V]
        phi_e = -numerical.poisson(rho_e, cubical, lengths)                   # Scalar+[V]
        eff_pot = -params.alpha_em * (phi_nuc + partner_weight * phi_e)       # Scalar+[V]
        return (-half_h * eff_pot * charge_plane).exp() * state

    def electron_leapfrog(electron_start: Electron, phi_nuc: Scalar, h: Scalar) -> Electron:
        # Phase rotation preserves `rho_e` identically, so sandwiching explicit staggered leapfrog is time-reversible.
        turned = potential_turn(electron_start, phi_nuc, 0.5 * h)
        even = 0.5 * (turned + temporal_parity(turned))
        odd = 0.5 * (turned - temporal_parity(turned))
        next_even, next_odd = leapfrog_step(even, odd, free_dirac, free_dirac, h)
        return potential_turn(next_even + next_odd, phi_nuc, 0.5 * h)

    def strang_step(carry: tuple[Chiral, Momentum, Electron], h: Scalar) -> tuple[Chiral, Momentum, Electron]:
        cur_chiral, cur_momentum, cur_electron = carry
        # Opening half-step staggered leapfrog on the electron at fixed nuclear potential.
        phi_nuc_0 = numerical.poisson(
            nuclear_charge_density(cur_chiral, params.nuclear_charge, cubical, lengths), cubical, lengths,
        )
        mid_electron = electron_leapfrog(cur_electron, phi_nuc_0, 0.5 * h)

        # Full-step generalized symplectic Lie-Verlet on `Spin(3)` protons at fixed electron potential.
        phi_elec_mid = -numerical.poisson((electron_duality(mid_electron) & mid_electron).select[0], cubical, lengths)
        damp_half = jnp.exp(-0.5 * damping * h)
        p0 = damp_half * cur_momentum

        def half_kick_pass(_, p_half: Momentum) -> Momentum:
            r_half = skyrme_inertia(cur_chiral, params, cubical, lengths).solve(p_half.batch()).field()
            return p0 + (0.5 * h) * skyrme_torque(cur_chiral, r_half, p_half, phi_elec_mid, params, cubical, lengths)

        p_half = jax.lax.fori_loop(0, 2, half_kick_pass, p0)
        rate_0 = skyrme_inertia(cur_chiral, params, cubical, lengths).solve(p_half.batch()).field()
        chiral_1 = cur_chiral * (h * rate_0).exp()
        rate_1 = skyrme_inertia(chiral_1, params, cubical, lengths).solve(p_half.batch()).field()
        next_chiral = (cur_chiral * ((0.5 * h) * (rate_0 + rate_1)).exp()).normalized()
        rate_end = skyrme_inertia(next_chiral, params, cubical, lengths).solve(p_half.batch()).field()
        next_momentum = damp_half * (
            p_half + (0.5 * h) * skyrme_torque(next_chiral, rate_end, p_half, phi_elec_mid, params, cubical, lengths)
        )

        # Closing half-step staggered leapfrog on the electron at updated nuclear potential.
        phi_nuc_1 = numerical.poisson(
            nuclear_charge_density(next_chiral, params.nuclear_charge, cubical, lengths), cubical, lengths,
        )
        next_electron = electron_leapfrog(mid_electron, phi_nuc_1, 0.5 * h)
        return next_chiral, next_momentum, next_electron

    def substep(_, carry):
        return jax.lax.fori_loop(0, 3, lambda k, st: strang_step(st, yoshida_weights[k] * step_dt), carry)

    return jax.lax.fori_loop(0, n_substeps, substep, (chiral, momentum, electron))


def coupled_evolution(
    initial_chiral: Chiral,
    initial_momentum: Momentum,
    initial_electron: Electron,
    params: MoleculeParameters,
    cubical: Cubical,
    lengths: tuple[float, float, float],
    step_dt: float,
    n_substeps: int,
    n_frames: int,
    damping: float,
) -> Iterator[tuple[Chiral, Momentum, Electron]]:
    """Each yielded tuple `(chiral, momentum, electron)` advances the coupled Skyrme-proton and
    relativistic-electron system by `n_substeps` symplectic Strang-split Lie-Verlet and staggered
    leapfrog steps."""
    state = (initial_chiral.normalized(), initial_momentum, initial_electron)
    for frame in range(n_frames):
        yield state
        if frame < n_frames - 1:
            state = advance_coupled(*state, params, cubical, lengths, step_dt, n_substeps, damping)
