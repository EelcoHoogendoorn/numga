"""This module models a relativistic fermion in spacetime joined with a four-dimensional internal mass sphere.

A single even-grade fermion field `fermion` in `Algebra("x+y+z+t-") * Algebra("s+a+d+e+")` satisfies the massless eight-dimensional equation `(spacetime_derivative - potential * sa) fermion + fermion * (mass * n) == 0`, where `n` is a unit vector on the compact three-sphere spanned by `(s, a, d, e)`. Left-acting electromagnetic gauge rotors lie in the charge plane `sa`, which commutes with spacetime transport and with right-acting mass multiplication for every orientation on the sphere. When `n` points uniformly along `s`, the equation describes a relativistic electron with dispersion `E^2 = p^2 + M^2`, electromagnetic phase covariance, and charge conjugation under the reflection `a`. When `n` winds over the compact three-sphere with topological charge `B`, it binds a chiral quark.

On a periodic cubical torus the fermion is modelled as one graded `MultiChain` of even elements of the internal algebra `t- s+ a+ d+ e+` across the vertices, edges, faces and volumes. Eight kinds of cell with sixteen internal components each make up the whole even field, every component on the cell its spatial blade spans. The coboundary of that cochain, with a rotor in `sa` on each edge for the spatial potential, less the same coboundary run back through the positive duality `(t >> CellFermion).dual_inverse()` is the skew-adjoint spatial operator `dirac`. The mass direction, read at the middle of each cell, enters from the right through `tsa * CellFermion * (mass * n)` with the sign of the cell's grade, and a potential energy read on each cell turns that cell in place in `sa`. Multiplying `dirac` by `sa` and adding those two terms gives a real symmetric Hamiltonian, whose states of energy `energy` turn as `(-sa * (energy * time)).exp()`. Every term either takes a difference between neighbouring cells or acts on a cell in place, so the fermion steps by a leapfrog of two halves split by `parity * (t * CellFermion * t.inverse())`, the moving half held half a step on, and the potential energy sits on the time links of that space-time lattice: each half is turned in `sa` by half a step's energy on either side of its update (`time_link_step`). The Hamiltonian's eigenvectors are modes of that step only to the square of the step where a potential turns the cells, and with no potential only once their moving half is half a step on; the exact modes of a level are found from them with rollouts of the step (`examples.util.exact_modes.step_modes`).

That split anticommutes with the Hamiltonian wherever there is no potential, so the levels of a quark in a winding, read by their turning in `sa`, come in pairs of opposite energy, and they are the same for a winding and for its mirror image. The sense in which a level crosses zero as a winding grows is read by another phase, `chiral_phase = xyzt * Fermion * sade`, which commutes with the equation and reverses under a spatial mirror. Multiplying by `xyzt` carries a component from its cell to the complementary cell, half a step away along every axis, which the equation on the cells never does, so that phase is a readout and takes no part in the solve or the step. On a state brought to the vertices by half-cell shifts (`examples.util.staggered.colocated`), where the fermion is one even element at each vertex, `handedness = -(sa * chiral_phase)` is `+1` on the half of the even field that the two phases turn alike and `-1` on the half they turn opposite ways, so that within a level the energy as `chiral_phase` reads it is the energy times the handedness (`chiral_energies`).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np

from examples.standard_model.compactified_mass import numerical
from examples.util import exact_modes, solvers, staggered
from numga import Algebra, stack
from numga.backend.jax import JaxContext
from numga.chains import ChainMap, MultiChain
from numga.topology import Cubical

jax.config.update("jax_enable_x64", True)

# Eight-dimensional spacetime (x+y+z+t-) joined with the four-dimensional compact mass sphere (s+a+d+e+).
spacetime = Algebra("x+y+z+t-")
mass_space = Algebra("s+a+d+e+")
ga = spacetime * mass_space
context = JaxContext(ga, np.float32, execution="sparse")
mv = context.multivector

Scalar = ga.gatype.scalar()                                                   # Scalar+
Fermion = ga.gatype.even()                                                    # Even+
OddFermion = ga.gatype.odd()                                                  # Odd+
# What one cell of the torus holds of the fermion: an even element of time and the mass sphere.
CellFermion = ga.gatype.even().derive.within(Algebra("t-s+a+d+e+"))           # Even+
SpacetimeVector = ga.gatype.vector().derive.within(spacetime)                 # Vector+
Current = SpacetimeVector.derive.dual                                         # Antivector-
Position = SpacetimeVector.derive.dual                                        # Antivector-
MassVector = ga.gatype.vector().derive.within(mass_space)                     # Vector+
PhaseRotor = (mv.scalar() + mv.sa).gatype                                     # Rotor+

# Positive-definite complementary duality map turning every even fermion into its intrinsic dual readout.
fermion_duality = (mv.t >> Fermion).dual_inverse()                            # [] Fermion- <- Fermion+
# The same duality on what a cell holds: `(cell_duality(e) & e).select[0]` is the density of `e`.
cell_duality = (mv.t >> CellFermion).dual_inverse()                           # [] CellFermion- <- CellFermion+
# Skew-adjoint phase commuting with spacetime transport and right-acting compact mass, reversed by a spatial mirror.
chiral_phase = mv.xyzt * Fermion * mv.sade                                    # [] Fermion+ <- Fermion+
# The involution that is `+1` where `chiral_phase` turns a fermion as `sa` does and `-1` where it turns it the other way.
handedness = -(mv.sa * chiral_phase)                                          # [] Fermion+ <- Fermion+
# Symmetric spin operator in the xy plane carrying eigenvalues +1/2 and -1/2.
spin_z = -0.5 * chiral_phase(mv.xy * Fermion)                                 # [] Fermion+ <- Fermion+

# Canonical pseudoscalars, U(1) charge plane, and orthonormal spacetime and mass-sphere basis vectors.
spacetime_pseudoscalar = mv.xyzt                                              # [] Fermion+
mass_pseudoscalar = mv.sade                                                   # [] Fermion+
charge_plane = mv.sa                                                          # [] Fermion+
space_axes = stack((mv.x, mv.y, mv.z))                                        # [3] SpacetimeVector+
mass_axes = stack((mv.s, mv.a, mv.d, mv.e))                                   # [4] MassVector+

# The even field carries eight copies of the fermion, each beside its quarter turn `sa * fermion`: sixteen real
# states. On the cells only a state and its quarter turn stay exactly degenerate, and the copies of a level lie apart
# by how much the mass direction and the potential vary across one cell; `n_copies` sizes the blocks of the
# eigen-solves and nothing else.
n_copies = 16
# Gauss points along each axis of a cube at which the winding of the mass direction through that cube is read.
n_winding_points = 2

# Reflection versors for spatial mirror, electron charge conjugation, pion parity, and chiral parity.
spatial_mirror = mv.x                                                         # [] SpacetimeVector+
charge_mirror = mv.a                                                          # [] MassVector+
pion_parity = mv.ade                                                          # [] OddFermion+
chiral_parity = mv.xade                                                       # [] Fermion+


# --- math -----------------------------------------------------------------------------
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


def dirac_operator(cubical: Cubical, spacing: float, links: PhaseRotor) -> ChainMap:
    """The gauged skew-adjoint spatial operator `(d_A - d_A*) / spacing` couples the cells of neighbouring grades on `cubical`, each edge carrying a cell across it by its rotor in `links` (`[E] PhaseRotor+`)."""
    covariant = ChainMap.coboundary(cubical, links * CellFermion)
    codifferential = cell_duality.inverse()(cell_duality(covariant).adjugate())
    return (covariant - codifferential) / spacing


def fermion_hamiltonian(
    cubical: Cubical,
    spacing: float,
    links: PhaseRotor,
    mass: float,
    mass_direction: MultiChain,
    well: MultiChain,
) -> ChainMap:
    """The real symmetric Hamiltonian of a fermion whose `mass` points along `mass_direction` (`MassVector+` on the cells of every grade) in the potential energy `well` (`Scalar+` on the cells of every grade) combines the gauged spatial operator, the grade-alternating mass and the well."""
    grade_parity = ChainMap.parity(cubical.n_elements)
    rest = ChainMap.diagonal(tuple(mv.tsa * CellFermion * (mass * direction) for direction in mass_direction))
    return mv.sa * dirac_operator(cubical, spacing, links) - grade_parity * rest + well


def inner_product(left: MultiChain, right: MultiChain) -> Scalar:
    """The positive-definite pairing of two fermions (`[...] Scalar+`) sums `cell_duality(left) & right` over every cell."""
    return (cell_duality(left) & right).select[0]


def fermion_levels(
    hamiltonian: ChainMap,
    cubical: Cubical,
    spacing: float,
    mass: float,
    seeds: MultiChain,
    n_states: int,
    max_iter: int,
    tol: float,
    residual_bound: float,
) -> tuple[Scalar, MultiChain, Scalar]:
    """The signed energies of `hamiltonian` nearest zero (`[n_found] Scalar+`, ascending), their orthonormal states (`[n_found] MultiChain`) and residuals (`[n_found] Scalar+`): the lowest eigenpairs of the squared `hamiltonian`, found from the block `seeds` by preconditioned LOBPCG for its `n_states` lowest and split by sign on the span of the block and its image. Only eigenpairs with a residual below `residual_bound` are handed back."""
    # A free fermion's Hamiltonian squares to the lattice Laplacian plus the squared mass on every kind of cell.
    weights = 1.0 / (numerical.lattice_wavenumbers_squared(cubical, spacing) + mass ** 2)   # [*shape]

    @jax.jit
    def applied(cells: CellFermion) -> CellFermion:
        return numerical.stacked(hamiltonian(numerical.unstacked(cells, cubical)))

    @jax.jit
    def preconditioned(cells: CellFermion) -> CellFermion:
        return numerical.lattice_filter(cells, cubical, weights)

    energies, cells, residuals, norms = solvers.solve_shifted_modes(
        applied, preconditioned, numerical.stacked(seeds), 0.0, n_states, tol, max_iter,
    )
    found = (norms > 0.5) & (residuals < residual_bound)
    return energies[found], numerical.unstacked(cells[found], cubical), residuals[found]


def chiral_energies(states: MultiChain, energies: Scalar, cubical: Cubical) -> Scalar:
    """The energies as `chiral_phase` reads them on the span of the orthonormal `states` (`[n_states] MultiChain`, of `energies`, `[n_states] Scalar+`, read by the turning in `sa`) are the eigenvalues there of `handedness` times the Hamiltonian, made symmetric (`[n_states] Scalar+`, ascending), with the states brought to the vertices. Within a level they are its energy times the eigenvalues of `handedness` on its span, which are near `+1` and `-1` as far as the cells keep the two halves apart; no grouping of the states into levels is needed."""
    at_vertices = staggered.colocated(states, cubical, space_axes, mv.t)      # [n_states] Fermion+[V]
    overlaps = solvers.inner_gram(at_vertices, handedness(at_vertices))       # [n_states, n_states] Scalar+
    readout = 0.5 * (energies[:, None] + energies[None, :]) * overlaps        # [n_states, n_states] Scalar+
    values, _ = solvers.symmetric_eigh(readout)
    return values


def orbiting_superposition(
    lower: MultiChain,
    upper: MultiChain,
    places: tuple[Position, ...],
    sense: int,
    lower_share: float,
    upper_share: float,
) -> tuple[MultiChain, Scalar]:
    """A unit fermion whose density circles in the `xy` plane in the given `sense`, with the strength of its dipole: the state of the level `lower` and the state of the level `upper` (`[n_lower] MultiChain`, `[n_upper] MultiChain`, each state of unit size) that the circular dipole `x * state + sense * y * (sa * state)` couples most strongly, in the shares given. The dipole reads each cell at its middle in `places`."""
    # The two coordinates of every cell's middle in the plane of the circle, `Scalar+` on the cells of every grade.
    across = MultiChain(*((mv.x & centres) for centres in places))
    along = MultiChain(*((mv.y & centres) for centres in places))
    dipole = across * upper + sense * (along * (mv.sa * upper))               # [n_upper] MultiChain
    coupling = solvers.inner_gram(numerical.stacked(lower), numerical.stacked(dipole))   # [n_lower, n_upper] Scalar+
    lower_mix, strength, upper_mix = solvers.leading_svd(coupling)            # [n_lower, 1] Scalar+, [] Scalar+, [n_upper, 1] Scalar+
    # The mixing coefficients, held in double, in the precision of the states they combine.
    superposition = (
        lower_share * lower.map(lambda chain: (solvers.held_as(lower_mix[:, 0], chain) * chain).sum(axis=0))
        + upper_share * upper.map(lambda chain: (solvers.held_as(upper_mix[:, 0], chain) * chain).sum(axis=0))
    )
    return superposition / inner_product(superposition, superposition).square_root(), strength


def time_link_step(hamiltonian: ChainMap, cubical: Cubical, well: MultiChain, step: float) -> Callable[[MultiChain], MultiChain]:
    """One leapfrog step of size `step` of a fermion on the cells of `cubical` (`[...] MultiChain`, its moving half half a step on), compiled. Without the potential energy `well` the rate `-sa * (hamiltonian - well)` maps each half of the split `parity * (t * CellFermion * t.inverse())` into the other, and the well turns each cell in `sa` by half a step's energy on either side of each half's update, the two half links of the time link the half crosses."""
    split = ChainMap.parity(cubical.n_elements) * (mv.t * CellFermion * mv.t.inverse())
    half_turns = well.map(lambda energy: ((mv.sa * (-0.5 * step)) * energy).exp())
    return jax.jit(exact_modes.time_link_stepped(-mv.sa * (hamiltonian - well), half_turns, split, step))


def baryon_winding(mass_direction: MassVector, cubical: Cubical) -> Scalar:
    """The share of the compact three-sphere, of volume `2 pi^2`, that the mass directions of each cube sweep (`Scalar+[C]`), summing to the baryon number: `-(n ^ d_x n ^ d_y n ^ d_z n).scalar_product(sade)` of the direction read trilinearly between the cube's corners from `mass_direction` (`MassVector+[V]`), summed over the cube's Gauss points."""
    weights, shares, slopes = cube_quadrature(n_winding_points)
    corners = cubical.incidence[3, 0] * mass_direction                        # [8] MassVector+[C]
    interior = (shares * corners).sum(axis=1)                                 # [n_winding_points ** 3] MassVector+[C]
    gradients = (slopes * corners).sum(axis=2)                                # [3, n_winding_points ** 3] MassVector+[C]
    # A direction read between the corners is shorter than one; its sweep is that of the unit direction along it.
    swept = (interior ^ gradients[0] ^ gradients[1] ^ gradients[2]) / interior.scalar_norm_squared().squared()
    return -(swept.scalar_product(mass_pseudoscalar) * weights).sum(axis=0) / (2.0 * np.pi ** 2)


# --- plumbing -------------------------------------------------------------------------
def cell_coordinates(cubical: Cubical, spacing: float) -> tuple[np.ndarray, ...]:
    """The centered Cartesian coordinates of the middle of every cell of `cubical`, grade by grade (`[N[k], n_dim]` for each grade `k`)."""
    shape = np.asarray(cubical.shape)
    coordinates = []
    for grade in range(cubical.n_dim + 1):
        anchors = cubical.coordinates[cubical.anchors[grade]]                 # [N[grade], n_dim]
        # A cell reaches one step from its anchor to its far corner along each axis it spans.
        spans = (cubical.coordinates[cubical.elements[grade][:, -1]] - anchors) % shape   # [N[grade], n_dim]
        coordinates.append((anchors + 0.5 * spans - shape // 2) * spacing)
    return tuple(coordinates)


def positions(coordinates: np.ndarray) -> Position:
    """The intrinsic spatial places (`Position-[...]`, a field over its sites) with Cartesian `coordinates` (`[..., n_dim]`) from the torus's middle."""
    return (space_axes[:coordinates.shape[-1]].dual() * jnp.asarray(coordinates, dtype=context.dtype)).sum(axis=-1).field()


def edge_steps(cubical: Cubical, spacing: float) -> Position:
    """The displacement along every edge of `cubical` from its tail to its head (`Position-[E]`)."""
    # An edge that closes the torus reads its step as one whole turn less.
    steps = np.rint(cubical.d[0](cubical.coordinates.T)).T % np.asarray(cubical.shape)   # [E, n_dim]
    return positions(steps * spacing)


def mass_vector(components: np.ndarray) -> MassVector:
    """The internal mass field (`MassVector+[...]`, a field over its sites) combines the four mass-sphere basis vectors `(s, a, d, e)` with `components` (`[..., 4]`)."""
    return (mass_axes * jnp.asarray(components, dtype=context.dtype)).sum(axis=-1).field()


@cache
def cube_quadrature(n_points: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The Gauss points of a cube with `n_points` along each axis: the weight of each point (`[n_points ** 3]`), the share of each of the cube's corners in a trilinear reading at each point (`[n_points ** 3, 8]`), and the slope of that share along each axis over the cube's edge (`[3, n_points ** 3, 8]`), with the corners in the order of `Cubical.elements`."""
    nodes, node_weights = np.polynomial.legendre.leggauss(n_points)
    places = np.array(list(product(0.5 + 0.5 * nodes, repeat=3)))             # [n_points ** 3, 3]
    weights = np.array(list(product(0.5 * node_weights, repeat=3))).prod(axis=-1)   # [n_points ** 3]
    far = np.array(list(product((0, 1), repeat=3)))                           # [8, 3]
    along = np.where(far == 1, places[:, None], 1.0 - places[:, None])        # [n_points ** 3, 8, 3]
    slopes = np.stack([(2 * far[:, axis] - 1) * np.delete(along, axis, axis=-1).prod(axis=-1) for axis in range(3)])
    return weights, along.prod(axis=-1), slopes
