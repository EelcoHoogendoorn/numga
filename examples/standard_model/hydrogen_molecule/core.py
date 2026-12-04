"""This module models coupled three-dimensional covalent hydrogen molecule dynamics combining two charged topological Skyrmion protons with a shared relativistic electron cloud in an eight-dimensional real geometric algebra on a periodic cubical torus.

In the spacetime algebra `x+ y+ z+ t-` joined with the internal space `s+ a+ d+ e+`, two protons evolve on the vertices of a periodic cubical torus as one unit chiral rotor field `Chiral+[V]` in `a+ d+ e+`. Their left-invariant spatial currents determine the `L_2 + L_4` Skyrme energy, the topological baryon charge density `(L_x * L_y * L_z).select[0] / (2 pi^2)`, and the symmetric positive-definite kinetic duality map `Momentum- <- Turning+`. Conjugate nuclear momentum lives in the intrinsic complementary space `Momentum-[V]`, pairs with turning rates through `momentum & rate`, and obeys an Euler-Poincaré equation inverted directly by `inertia.solve(momentum)`. A rotor at each place is multiplied by its neighbours and by itself in the Skyrme term and has no components to hand out to cells, so the protons stay on the vertices, stepped by an alternating step of rotor and momentum.

Two spin-paired electrons occupy one orbital, held as one graded `MultiChain` of even elements of `t- s+ a+` across the vertices, edges, faces and volumes of the torus. Eight kinds of cell with four internal components each make up the even field of `x+ y+ z+ t- s+ a+`, every component on the cell its spatial blade spans: the three kinds of edge hold the components through `xt`, `yt` and `zt`. The coboundary of that cochain less the same coboundary run back through the positive duality `(t >> Electron).dual_inverse()` is the skew-adjoint spatial operator `dirac`; `sa * dirac`, the rest mass `-grade_parity * (tsa * Electron * (mass * s))` with the sign of the cell's grade, and the potential energy read on every cell make a real symmetric Hamiltonian with bound states in `(0, +mass)`. Every term either takes a difference between neighbouring cells or acts on a cell in place, so the electron steps by a leapfrog of two halves split by `grade_parity * (t * Electron * t.inverse())`, and the potential sits on the time links of that space-time lattice: each half is turned in `sa` by half a step's energy on either side of its own update (`time_link_leapfrog`). With the potential held, steps of one size compose into the leapfrog of `examples.util.exact_modes`, whose exact modes the live run starts from.

The cells' probability densities `(electron_duality(electron) & electron).select[0]`, shared evenly among each cell's corners, are the electron's charge on the vertices. The lattice Laplacian `d0.adjugate() * d0 / spacing ** 2` gives nuclear potential `phi_nuclear` and single-electron potential `phi_electron`, which `vertex_average` lifts back onto the cells of every grade, so that an electron feels `phi_nuclear + phi_electron` while protons feel the neutral total potential `phi_nuclear + 2 * phi_electron`, conserving total coupled energy and topological winding simultaneously.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import cache, partial
from itertools import product
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from examples.standard_model.hydrogen_molecule import numerical
from examples.util import solvers
from numga import Algebra, stack
from numga.backend.jax import JaxContext, derivative
from numga.chains import ChainMap, MultiChain
from numga.sparse import Sparse
from numga.topology import Cubical

jax.config.update("jax_enable_x64", True)

# Eight-dimensional spacetime (x+y+z+t-) joined with a four-dimensional compact mass sphere (s+a+d+e+).
spacetime = Algebra("x+y+z+t-")
mass_sphere = Algebra("s+a+d+e+")
isospin = Algebra("a+d+e+")
ga = spacetime * mass_sphere
context = JaxContext(ga, np.float32, execution="sparse")
mv = context.multivector

Scalar = ga.gatype.scalar()                                                   # Scalar+
SpacetimeVector = ga.gatype.vector().derive.within(spacetime)                 # Vector+
Point = SpacetimeVector.derive.dual                                           # Antivector-
Chiral = ga.gatype.rotor().derive.within(isospin)                             # Rotor+
Turning = ga.gatype.bivector().derive.within(isospin)                         # Bivector+
Momentum = Turning.derive.dual                                                # Antibivector-
Electron = ga.gatype.even().derive.within(Algebra("t-s+a+"))                  # Even+
Inertia = ga.gatype((Momentum, Turning))

# Basis axes of space and of the protons' turning.
spatial_axes = stack((mv.x, mv.y, mv.z))                                      # [3] SpacetimeVector+
turning_axes = stack((mv.de, mv.ea, mv.ad))                                   # [3] Turning+

# Positive-definite complementary duality map: `(electron_duality(e) & e).select[0]` is the density of `e`.
electron_duality = (mv.t >> Electron).dual_inverse()                          # [] Electron- <- Electron+

# The sign of the rest energy of a vertex's element, which is the electron's own parity under inversion.
rest_parity = -(mv.tsa * Electron * mv.s)                                     # [] Electron+ <- Electron+
# A positive-energy electron at rest on a vertex: `rest_parity(at_rest) == at_rest`.
at_rest = ((mv.scalar() + mv.ta) / np.sqrt(2)).cast(Electron)                 # [] Electron+

# The even field holds four copies of the electron, and each of a level's states comes in two senses of turning about
# an axis and beside its quarter turn `sa * electron`: sixteen real states for each level of two protons.
n_copies = 16
# The share of the squared mass that the preconditioner of the solve for a level's copies adds to the lattice Laplacian.
gap_share = 0.05
# Gauss points along each axis of a cube at which the protons' winding through that cube is read.
n_winding_points = 2
# The weights of the fourth-order Yoshida composition of a step from three steps.
yoshida_weights = np.array([
    1.0 / (2.0 - 2.0 ** (1.0 / 3.0)), -(2.0 ** (1.0 / 3.0)) / (2.0 - 2.0 ** (1.0 / 3.0)), 1.0 / (2.0 - 2.0 ** (1.0 / 3.0)),
])                                                                            # [3]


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
def cell_volume(cubical: Cubical, spacing: float) -> float:
    """One top cell of `cubical` with edges of length `spacing` has this scalar volume."""
    return spacing ** cubical.n_dim


def integrate(field: Scalar, cubical: Cubical, spacing: float) -> Scalar:
    """Summing vertex values weighted by `cell_volume` integrates `field` (`[...] Scalar+[V]`) over `cubical`."""
    return field.sites.sum() * cell_volume(cubical, spacing)


def site_coordinates(cubical: Cubical, spacing: float) -> np.ndarray:
    """Centered Cartesian coordinates (`[V, 3]`) locate every vertex on `cubical` with edges of length `spacing`."""
    return (cubical.coordinates - np.asarray(cubical.shape) // 2) * spacing


def site_positions(cubical: Cubical, spacing: float) -> Point:
    """Intrinsic spatial vertex displacements (`Point-[V]`) centre on the torus midpoint."""
    coords = jnp.asarray(site_coordinates(cubical, spacing), dtype=context.dtype)   # [V, 3]
    return (spatial_axes.dual() * coords).sum(axis=-1).field()


@cache
def reflection_pullback(cubical: Cubical, axes: tuple[int, ...]) -> ChainMap:
    """The pullback of a cochain by the reflection of `cubical` through its middle vertex along `axes`: every cell reads the cell its corners reflect onto, with a sign for each reflected axis it spans."""
    shape = np.asarray(cubical.shape)
    reflected = np.isin(np.arange(cubical.n_dim), axes)                       # [n_dim]
    blocks = {}
    for grade, corners in enumerate(cubical.elements):
        anchors = cubical.coordinates[cubical.anchors[grade]]                 # [N[grade], n_dim]
        # A cell reaches one step from its anchor to its far corner along each axis it spans.
        spans = (cubical.coordinates[corners[:, -1]] - anchors) % shape       # [N[grade], n_dim]
        # Along a reflected axis the far corner's image becomes the anchor.
        image_anchors = np.where(reflected, 2 * (shape // 2) - anchors - spans, anchors) % shape
        # A cell is known by the axes it spans and its anchor vertex.
        kinds = spans @ (2 ** np.arange(cubical.n_dim)) * cubical.n_vertices  # [N[grade]]
        keys = kinds + cubical.anchors[grade]
        order = np.argsort(keys)
        images = order[np.searchsorted(keys[order], kinds + np.ravel_multi_index(image_anchors.T, cubical.shape))]
        signs = (-1.0) ** (spans @ reflected)                                 # [N[grade]]
        blocks[(grade, grade)] = cubical.reading(images, grade) * signs
    return ChainMap(blocks, n_grades=cubical.n_dim + 1)


@cache
def cube_quadrature(n_points: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The Gauss points of a cube with `n_points` along each axis: the weight of each point
    (`[n_points ** 3]`), the share of each of the cube's corners in a trilinear reading at each point
    (`[n_points ** 3, 8]`), and the slope of that share along each axis over the cube's edge
    (`[3, n_points ** 3, 8]`), with the corners in the order of `Cubical.elements`."""
    nodes, node_weights = np.polynomial.legendre.leggauss(n_points)
    places = np.array(list(product(0.5 + 0.5 * nodes, repeat=3)))             # [n_points ** 3, 3]
    weights = np.array(list(product(0.5 * node_weights, repeat=3))).prod(axis=-1)   # [n_points ** 3]
    far = np.array(list(product((0, 1), repeat=3)))                           # [8, 3]
    along = np.where(far == 1, places[:, None], 1.0 - places[:, None])        # [n_points ** 3, 8, 3]
    slopes = np.stack([(2 * far[:, axis] - 1) * np.delete(along, axis, axis=-1).prod(axis=-1) for axis in range(3)])
    return weights, along.prod(axis=-1), slopes


@cache
def central_difference_operators(cubical: Cubical, spacing: float) -> tuple[Sparse, Sparse, Sparse]:
    """Three skew-adjoint centered-difference `Sparse` operators `(dx, dy, dz)` (`Scalar+[V <- V]`)
    average forward and backward edge differences of `cubical.d[0]` at every vertex along each axis."""
    d0 = cubical.d[0]                                                         # Scalar+[E <- V]
    average_adj = cubical.incidence[1, 0].mean(axis=0).adjugate()             # Scalar+[V <- E]
    edge_steps = np.rint(d0(cubical.coordinates.T)).astype(int) % np.asarray(cubical.shape)[:, None]   # [3, E]
    operators = []
    for axis in range(cubical.n_dim):
        select_axis = cubical.reading(np.flatnonzero(edge_steps[axis]), 1)    # Scalar+[V <- E]
        operators.append((average_adj * select_axis.adjugate()) * (select_axis * d0) / spacing)
    return tuple(operators)


# --- math -----------------------------------------------------------------------------
def parity_symmetry_project(
    electron: MultiChain,
    parity: float,
    cubical: Cubical,
) -> MultiChain:
    """Spatial inversion (`+1` for `sigma_g` bonding, `-1` for `sigma_u*` antibonding, `0` for an
    isolated atom) composed with the half turn about the bond axis projects an electron orbital onto
    exact molecular symmetry. Both act as pullbacks of the cochain, the inversion together with the
    electron's own parity `rest_parity`."""
    use_symmetry = jnp.abs(parity)
    inversion = reflection_pullback(cubical, (0, 1, 2))
    half_turn = reflection_pullback(cubical, (1, 2))
    inverted = rest_parity(inversion(electron))
    parity_state = (1.0 - 0.5 * use_symmetry) * electron + (0.5 * parity) * inverted
    return (1.0 - 0.5 * use_symmetry) * parity_state + (0.5 * use_symmetry) * half_turn(parity_state)


def positive_energy_part(cubical: Cubical, electron: MultiChain) -> MultiChain:
    """The part of `electron` whose rest energy is positive on every cell (`MultiChain`): the sign
    of a cell's rest energy is `rest_parity` with the sign of the cell's grade. For `sigma_u*` it is
    odd under inversion, so it vanishes identically on the vertices of the midplane."""
    grade_parity = ChainMap.parity(cubical.n_elements)
    return 0.5 * (electron + grade_parity(rest_parity(electron)))


def electron_inner(
    left: MultiChain,
    right: MultiChain,
    cubical: Cubical,
    spacing: float,
) -> Scalar:
    """Torus-integrated complementary pairing `(electron_duality(left) & right).select[0]` over the
    cells of every grade is the positive-definite real inner product between two electrons."""
    return (electron_duality(left) & right).select[0] * cell_volume(cubical, spacing)


def normalize_electron(
    electron: MultiChain,
    cubical: Cubical,
    spacing: float,
) -> MultiChain:
    """Dividing `electron` by the square root of its integrated probability enforces unit
    single-electron norm."""
    return electron / electron_inner(electron, electron, cubical, spacing).square_root()


def dirac_operator(cubical: Cubical, spacing: float) -> ChainMap:
    """The skew-adjoint spatial operator `(d - d*) / spacing` couples the cells of neighbouring grades on `cubical`."""
    coboundary = cubical.coboundary * Electron
    codifferential = electron_duality.inverse()(electron_duality(coboundary).adjugate())
    return (coboundary - codifferential) / spacing


def free_hamiltonian(cubical: Cubical, spacing: float, mass: float) -> ChainMap:
    """The real symmetric Hamiltonian of a free electron of `mass` combines `sa * dirac` with the
    grade-alternating rest mass; a potential energy `well` on the cells of every grade adds to it as
    `free_hamiltonian + well`."""
    grade_parity = ChainMap.parity(cubical.n_elements)
    return mv.sa * dirac_operator(cubical, spacing) - grade_parity * (mv.tsa * Electron * (mass * mv.s))


def vertex_densities(cubical: Cubical, electron: MultiChain) -> Scalar:
    """The probability density of `electron` gathered onto the vertices (`[...] Scalar+[V]`): each cell's density shared evenly among its corners."""
    cell_densities = electron.map(lambda chain: (electron_duality(chain) & chain).select[0])
    return cubical.vertex_average.adjugate()(cell_densities)[0]


def cell_currents(
    chiral: Chiral,
    cubical: Cubical,
    spacing: float,
) -> Turning:
    """Cube-averaged corners and staggered opposite-face differences on `cubical` form left-invariant
    spatial currents (`[3] Turning+[C]`) that prevent single-vertex topological unwinding."""
    mean = cubical.incidence[3, 0].mean(axis=0) * chiral                      # Chiral+[C]
    inverse = mean.reverse() / mean.scalar_norm_squared().clip(1e-16, None)   # Chiral+[C]
    face_means = cubical.incidence[2, 0].mean(axis=0) * chiral                # Chiral+[F]
    cube_faces = cubical.incidence[3, 2] * face_means                         # [6] Chiral+[C]
    cell_grad = (cube_faces[1::2] - cube_faces[0::2]) / spacing               # [3] Chiral+[C]
    return (inverse[None] * cell_grad).restrict[2]


def site_currents(
    chiral: Chiral,
    cubical: Cubical,
    spacing: float,
) -> Turning:
    """Centered periodic vertex differences form local left-invariant spatial currents
    (`[3] Turning+[V]`) entering the Skyrme kinetic duality map."""
    dx, dy, dz = central_difference_operators(cubical, spacing)
    central_grad = stack((dx * chiral, dy * chiral, dz * chiral), axis=0)     # [3] Chiral+[V]
    return (chiral.reverse()[None] * central_grad).restrict[2]


def baryon_density(
    chiral: Chiral,
    cubical: Cubical,
    spacing: float,
) -> Scalar:
    """The topological baryon charge density is the share of the sphere of unit rotors, of volume
    `2 pi^2`, that the rotors of each cube sweep: `(L_x * L_y * L_z).select[0]` of the currents of
    the rotor read trilinearly between the cube's corners, summed over the cube's Gauss points.
    Shared evenly among the cube's corners (`Scalar+[V]`), it integrates to `B = +2` for a proton pair."""
    weights, shares, slopes = cube_quadrature(n_winding_points)
    corners = cubical.incidence[3, 0] * chiral                                # [8] Chiral+[C]
    interior = (shares * corners).sum(axis=1)                                 # [n_winding_points ** 3] Chiral+[C]
    gradients = (slopes * corners).sum(axis=2) / spacing                      # [3, n_winding_points ** 3] Chiral+[C]
    inverse = interior.reverse() / interior.scalar_norm_squared().clip(1e-16, None)
    currents = (inverse[None] * gradients).restrict[2]                        # [3, n_winding_points ** 3] Turning+[C]
    swept = ((currents[0] * currents[1] * currents[2]).select[0] * weights).sum(axis=0)   # Scalar+[C]
    return cubical.incidence[3, 0].mean(axis=0).adjugate() * swept / (2.0 * np.pi ** 2)


def baryon_number(
    chiral: Chiral,
    cubical: Cubical,
    spacing: float,
) -> Scalar:
    """Integrating `baryon_density` over `cubical` yields the total topological baryon charge."""
    return integrate(baryon_density(chiral, cubical, spacing), cubical, spacing)


def nuclear_charge_density(
    chiral: Chiral,
    nuclear_charge: float,
    cubical: Cubical,
    spacing: float,
) -> Scalar:
    """Rescaling the vertex baryon density to exact integer topological charge `nuclear_charge` eliminates charge-leakage drift under self-Coulomb coupling."""
    density = baryon_density(chiral, cubical, spacing)                        # Scalar+[V]
    return (nuclear_charge / integrate(density, cubical, spacing)) * density


def proton_separation(
    chiral: Chiral,
    cubical: Cubical,
    spacing: float,
) -> Scalar:
    """The baryon-weighted mean distance `2 * int |x| * rho / int rho` reads live separation between
    left and right `B = 1` Skyrmion protons along the bond axis by pairing with vertex positions."""
    density = baryon_density(chiral, cubical, spacing)                        # Scalar+[V]
    positions = site_positions(cubical, spacing)                              # Point-[V]
    bond_distance = (spatial_axes[0] & positions).select[0].abs()             # Scalar+[V]
    return 2.0 * integrate(density * bond_distance, cubical, spacing) / integrate(density, cubical, spacing)


def skyrme_inertia(
    chiral: Chiral,
    params: MoleculeParameters,
    cubical: Cubical,
    spacing: float,
) -> Inertia:
    """The symmetric positive-definite site-local Skyrme kinetic duality map
    (`[V] Momentum- <- Turning+`) combines quadratic time-derivative inertia with quartic commutator
    stabilization."""
    currents = site_currents(chiral, cubical, spacing).batch()                # [3, V] Turning+
    adjoint_action = currents.commutator(Turning)                             # [3, V] Turning+ <- Turning+
    return (2.0 * params.kappa_skyrme) * (
        Turning.dual() + 4.0 * params.skyrme_c4 * adjoint_action.adjugate()(adjoint_action.dual()).sum(axis=0)
    )


def skyrme_potential_energy(
    chiral: Chiral,
    params: MoleculeParameters,
    cubical: Cubical,
    spacing: float,
) -> Scalar:
    """Geodesic edge Dirichlet energy, staggered quartic commutator stabilization on 3-cubes, and
    vertex pion mass potential integrate across `cubical` to the nuclear Skyrme potential energy."""
    tails, heads = cubical.incidence[1, 0] * chiral                           # Chiral+[E], Chiral+[E]
    # Geodesic nearest-neighbour edge energy penalizes alternating checkerboard modes.
    dirichlet = (2.0 / spacing ** 2 * (1.0 - tails.reverse().scalar_product(heads))).sites.sum()  # [] Scalar+
    currents = cell_currents(chiral, cubical, spacing)                        # [3] Turning+[C]
    quartic = (4.0 * params.skyrme_c4 * (
        currents[0].commutator(currents[1]).scalar_norm_squared()
        + currents[1].commutator(currents[2]).scalar_norm_squared()
        + currents[2].commutator(currents[0]).scalar_norm_squared()
    )).sites.sum()                                                            # [] Scalar+
    pion_potential = (2.0 * (params.pion_mass ** 2) * (1.0 - chiral.select[0])).sites.sum()  # [] Scalar+
    return params.kappa_skyrme * cell_volume(cubical, spacing) * (dirichlet + quartic + pion_potential)


def skyrme_kinetic_energy(
    chiral: Chiral,
    rate: Turning,
    params: MoleculeParameters,
    cubical: Cubical,
    spacing: float,
) -> Scalar:
    """Half the integrated complementary pairing `inertia(rate) & rate` is the total nuclear kinetic
    energy."""
    inertia = skyrme_inertia(chiral, params, cubical, spacing)                # [V] Momentum- <- Turning+
    return 0.5 * integrate((inertia(rate.batch()) & rate.batch()).field(), cubical, spacing)


def coupled_potentials(
    chiral: Chiral,
    electron: MultiChain,
    nuclear_charge: float,
    cubical: Cubical,
    spacing: float,
) -> tuple[Scalar, Scalar, Scalar, Scalar]:
    """Lattice Poisson solves for Skyrmion protons and one electron orbital yield nuclear and
    single-electron charge densities and potentials on the vertices
    `(rho_nuclear, rho_electron, phi_nuclear, phi_electron)`."""
    rho_nuclear = nuclear_charge_density(chiral, nuclear_charge, cubical, spacing)   # Scalar+[V]
    rho_electron = vertex_densities(cubical, electron)                        # Scalar+[V]
    return (
        rho_nuclear,
        rho_electron,
        numerical.lattice_poisson(rho_nuclear, cubical, spacing),
        -numerical.lattice_poisson(rho_electron, cubical, spacing),
    )


@partial(jax.jit, static_argnames=("cubical", "spacing"))
def total_energy(
    chiral: Chiral,
    momentum: Momentum,
    electron: MultiChain,
    params: MoleculeParameters,
    cubical: Cubical,
    spacing: float,
) -> tuple[Scalar, Scalar, Scalar, Scalar]:
    """Total coupled energy splits into `(total, skyrme_energy, em_energy, dirac_energy)`, conserved
    by simultaneous two-way Skyrme and Dirac evolution."""
    inertia = skyrme_inertia(chiral, params, cubical, spacing)                # [V] Momentum- <- Turning+
    rate = inertia.solve(momentum.batch()).field()                            # Turning+[V]
    skyrme_energy = (
        skyrme_kinetic_energy(chiral, rate, params, cubical, spacing)
        + skyrme_potential_energy(chiral, params, cubical, spacing)
    )

    rho_nuclear, rho_electron, phi_nuclear, phi_electron = coupled_potentials(
        chiral, electron, params.nuclear_charge, cubical, spacing,
    )
    nuclear_coulomb = 0.5 * params.alpha_em * integrate(rho_nuclear * phi_nuclear, cubical, spacing)   # [] Scalar+

    free = free_hamiltonian(cubical, spacing, params.electron_mass)
    dirac_energy = params.n_electrons * electron_inner(electron, free(electron), cubical, spacing)     # [] Scalar+

    electron_nuclear = -params.n_electrons * params.alpha_em * integrate(rho_electron * phi_nuclear, cubical, spacing)
    partner_weight = jnp.maximum(params.n_electrons - 1.0, 0.0)
    electron_electron = -0.5 * params.n_electrons * partner_weight * params.alpha_em * integrate(
        rho_electron * phi_electron, cubical, spacing,
    )                                                                         # [] Scalar+
    em_energy = nuclear_coulomb + electron_nuclear + electron_electron        # [] Scalar+
    return skyrme_energy + em_energy + dirac_energy, skyrme_energy, em_energy, dirac_energy


@partial(jax.jit, static_argnames=("cubical", "spacing"))
def solve_electron_orbital(
    chiral: Chiral,
    initial_electron: MultiChain,
    params: MoleculeParameters,
    parity: float,
    n_iterations: int,
    cubical: Cubical,
    spacing: float,
) -> tuple[MultiChain, Scalar, Scalar]:
    """Preconditioned folded-spectrum conjugate gradients with self-consistent electrostatic potential updates find a relativistic `sigma_g` (`+1`) or `sigma_u*` (`-1`) orbital, its single-electron eigenvalue, and its eigenproblem residual norm."""
    phi_nuclear = numerical.lattice_poisson(
        nuclear_charge_density(chiral, params.nuclear_charge, cubical, spacing), cubical, spacing,
    )                                                                         # Scalar+[V]
    partner_weight = jnp.maximum(params.n_electrons - 1.0, 0.0)
    shift = 0.25 * params.electron_mass
    free = free_hamiltonian(cubical, spacing, params.electron_mass)
    # The free Hamiltonian squares to the lattice Laplacian plus the squared mass on every kind of cell.
    free_energies = jnp.sqrt(numerical.lattice_wavenumbers_squared(cubical, spacing) + params.electron_mass ** 2)
    preconditioner = 1.0 / ((free_energies - shift) ** 2 + 0.15 * params.electron_mass ** 2)   # [*shape]
    parity_value = jnp.asarray(parity, dtype=context.dtype)

    def hamiltonian(cells: Electron, phi_electron: Scalar) -> Electron:
        electron = numerical.unstacked(cells, cubical)
        well = cubical.vertex_average(MultiChain(-params.alpha_em * (phi_nuclear + partner_weight * phi_electron)))
        return numerical.stacked(free(electron) + well * electron)

    cells, eigenvalue, residual = solvers.solve_self_consistent_ground_state(
        hamiltonian,
        numerical.stacked(initial_electron),
        0.0 * phi_nuclear,
        lambda state, phi_previous, mix: (
            (1.0 - mix) * phi_previous
            - mix * numerical.lattice_poisson(vertex_densities(cubical, numerical.unstacked(state, cubical)), cubical, spacing)
        ),
        shift,
        lambda left, right: electron_inner(
            numerical.unstacked(left, cubical), numerical.unstacked(right, cubical), cubical, spacing,
        ),
        lambda gradient: numerical.lattice_filter(gradient, cubical, preconditioner),
        lambda state: numerical.stacked(parity_symmetry_project(numerical.unstacked(state, cubical), parity_value, cubical)),
        n_iterations,
        12,
        0.35,
    )
    return numerical.unstacked(cells, cubical), eigenvalue, residual


def level_copies(
    hamiltonian: ChainMap,
    cubical: Cubical,
    spacing: float,
    mass: float,
    shift: float,
    parity: float,
    seeds: MultiChain,
    n_states: int,
    max_iter: int,
    tol: float,
) -> MultiChain:
    """The `n_states` states of `hamiltonian` of `parity` under inversion with energies nearest `shift` (`[n_states] MultiChain`, orthonormal over the cells) are the lowest eigenstates of the folded `(hamiltonian - shift) ** 2`, found from the block `seeds` by preconditioned LOBPCG whose every search direction is projected onto that parity. States of one level come out as some orthonormal basis of that level."""
    inversion = reflection_pullback(cubical, (0, 1, 2))
    preconditioner = 1.0 / (numerical.lattice_wavenumbers_squared(cubical, spacing) + gap_share * mass ** 2)   # [*shape]

    @jax.jit
    def folded(cells: Electron) -> Electron:
        shifted = numerical.stacked(hamiltonian(numerical.unstacked(cells, cubical))) - shift * cells
        return numerical.stacked(hamiltonian(numerical.unstacked(shifted, cubical))) - shift * shifted

    @jax.jit
    def preconditioned(cells: Electron) -> Electron:
        filtered = numerical.unstacked(numerical.lattice_filter(cells, cubical, preconditioner), cubical)
        return numerical.stacked(0.5 * (filtered + parity * rest_parity(inversion(filtered))))

    _, cells, _ = solvers.lobpcg(folded, preconditioned, numerical.stacked(seeds), n_states, max_iter, tol)
    return numerical.unstacked(cells, cubical)


def time_link_leapfrog(
    electron: MultiChain,
    rate: ChainMap,
    split: ChainMap,
    potential_turn: Callable[[MultiChain, Scalar], MultiChain],
    step: Scalar,
) -> MultiChain:
    """One leapfrog step of size `step` of an electron whose two halves under `split` start and end at one instant: `rate` maps each half into the other, and `potential_turn(state, half_step)` turns a state in `sa` by `half_step` of its potential energy. The moving half is kicked by half a step, both halves cross half a link of the potential, the resting half is kicked by a whole step, both cross the other half link, and the moving half is kicked by the other half step, so each half is turned by half links on either side of its own update. With the potential held, steps of one size compose into the leapfrog with the potential on its time links, the moving half held half a step on between them."""
    resting = 0.5 * (electron + split(electron))
    moving = 0.5 * (electron - split(electron))
    turned = potential_turn(resting + moving + (0.5 * step) * rate(resting), 0.5 * step)
    resting = 0.5 * (turned + split(turned))
    moving = 0.5 * (turned - split(turned))
    turned = potential_turn(resting + step * rate(moving) + moving, 0.5 * step)
    resting = 0.5 * (turned + split(turned))
    return turned + (0.5 * step) * rate(resting)


def held_potential_step(
    params: MoleculeParameters,
    cubical: Cubical,
    spacing: float,
    well: MultiChain,
    step_dt: float,
) -> Callable[[MultiChain], MultiChain]:
    """The electron's part of one step of `advance_coupled` of size `step_dt` with the protons held and the potential energy held at `well` (`Scalar+` on the cells of every grade), compiled (`[...] MultiChain`): the six leapfrog steps of the composition, each with the potential on its time links."""
    split = ChainMap.parity(cubical.n_elements) * (mv.t * Electron * mv.t.inverse())
    # Without the potential, the rate maps each half of `split` strictly into the other.
    free_rate = -mv.sa * free_hamiltonian(cubical, spacing, params.electron_mass)

    def held_turn(state: MultiChain, half_step: Scalar) -> MultiChain:
        return well.map(lambda energy: ((mv.sa * (-half_step)) * energy).exp()) * state

    @jax.jit
    def stepped(electron: MultiChain) -> MultiChain:
        for weight in yoshida_weights:
            for _ in range(2):
                electron = time_link_leapfrog(electron, free_rate, split, held_turn, 0.5 * weight * step_dt)
        return electron

    return stepped


def skyrme_torque(
    chiral: Chiral,
    rate: Turning,
    momentum: Momentum,
    phi_electron: Scalar,
    params: MoleculeParameters,
    cubical: Cubical,
    spacing: float,
) -> Momentum:
    """Pulls back the coupled Skyrme-plus-electrostatic Lagrangian variation and coadjoint transport
    into intrinsic nuclear momentum rate `Momentum-[V]`."""
    rho_nuclear = nuclear_charge_density(chiral, params.nuclear_charge, cubical, spacing)
    phi_total = numerical.lattice_poisson(rho_nuclear, cubical, spacing) + params.n_electrons * phi_electron
    zero_turning = (0.0 * turning_axes.sum(axis=0))[None].broadcast_to((cubical.n_vertices,)).field()  # Turning+[V]

    def lagrangian_at_shift(theta: Turning) -> Scalar:
        shifted = (chiral * theta.exp()).normalized()                         # Chiral+[V]
        kinetic = skyrme_kinetic_energy(shifted, rate, params, cubical, spacing)   # [] Scalar+
        potential = skyrme_potential_energy(shifted, params, cubical, spacing)     # [] Scalar+
        coulomb = params.alpha_em * integrate(
            nuclear_charge_density(shifted, params.nuclear_charge, cubical, spacing) * phi_total,
            cubical, spacing,
        )                                                                     # [] Scalar+
        return kinetic - (potential + coulomb)

    torque = derivative(lagrangian_at_shift)(zero_turning).adjugate()(mv.scalar().dual()) / cell_volume(cubical, spacing)
    coadjoint = 2.0 * rate.batch().commutator(Turning).adjugate()(momentum.batch()).field()  # Momentum-[V]
    return torque + coadjoint


@partial(jax.jit, static_argnames=("cubical", "spacing", "n_substeps"))
def advance_coupled(
    chiral: Chiral,
    momentum: Momentum,
    electron: MultiChain,
    params: MoleculeParameters,
    cubical: Cubical,
    spacing: float,
    step_dt: float,
    n_substeps: int,
    damping: float,
) -> tuple[Chiral, Momentum, MultiChain]:
    """Fourth-order Yoshida composition of a symplectic Strang-split step compiled inside
    `jax.lax.fori_loop`: the staggered leapfrog on the electron's cells with its potential on the
    time links (`time_link_leapfrog`) paired with generalized symplectic Lie-Verlet on the `Spin(3)`
    Skyrmion protons."""
    weights = jnp.asarray(yoshida_weights, dtype=context.dtype)
    partner_weight = jnp.maximum(params.n_electrons - 1.0, 0.0)
    split = ChainMap.parity(cubical.n_elements) * (mv.t * Electron * mv.t.inverse())
    # Without the potential, the rate maps each half of `split` strictly into the other.
    free_rate = -mv.sa * free_hamiltonian(cubical, spacing, params.electron_mass)

    def potential_turn(state: MultiChain, phi_nuc: Scalar, half_h: Scalar) -> MultiChain:
        phi_e = -numerical.lattice_poisson(vertex_densities(cubical, state), cubical, spacing)   # Scalar+[V]
        well = cubical.vertex_average(MultiChain(-params.alpha_em * (phi_nuc + partner_weight * phi_e)))
        return well.map(lambda energy: ((mv.sa * (-half_h)) * energy).exp()) * state

    def electron_leapfrog(electron_start: MultiChain, phi_nuc: Scalar, h: Scalar) -> MultiChain:
        # A turn in `sa` keeps the density of every cell and so the electron's own potential, which each turn reads
        # from the state it turns; every stage undoes itself, and the step is time-reversible.
        return time_link_leapfrog(electron_start, free_rate, split, lambda state, half_h: potential_turn(state, phi_nuc, half_h), h)

    def strang_step(carry: tuple[Chiral, Momentum, MultiChain], h: Scalar) -> tuple[Chiral, Momentum, MultiChain]:
        cur_chiral, cur_momentum, cur_electron = carry
        # Opening half-step staggered leapfrog on the electron at fixed nuclear potential.
        phi_nuc_0 = numerical.lattice_poisson(
            nuclear_charge_density(cur_chiral, params.nuclear_charge, cubical, spacing), cubical, spacing,
        )
        mid_electron = electron_leapfrog(cur_electron, phi_nuc_0, 0.5 * h)

        # Full-step generalized symplectic Lie-Verlet on `Spin(3)` protons at fixed electron potential.
        phi_elec_mid = -numerical.lattice_poisson(vertex_densities(cubical, mid_electron), cubical, spacing)
        damp_half = jnp.exp(-0.5 * damping * h)
        p0 = damp_half * cur_momentum

        def half_kick_pass(_, p_half: Momentum) -> Momentum:
            r_half = skyrme_inertia(cur_chiral, params, cubical, spacing).solve(p_half.batch()).field()
            return p0 + (0.5 * h) * skyrme_torque(cur_chiral, r_half, p_half, phi_elec_mid, params, cubical, spacing)

        p_half = jax.lax.fori_loop(0, 2, half_kick_pass, p0)
        rate_0 = skyrme_inertia(cur_chiral, params, cubical, spacing).solve(p_half.batch()).field()
        chiral_1 = cur_chiral * (h * rate_0).exp()
        rate_1 = skyrme_inertia(chiral_1, params, cubical, spacing).solve(p_half.batch()).field()
        next_chiral = (cur_chiral * ((0.5 * h) * (rate_0 + rate_1)).exp()).normalized()
        rate_end = skyrme_inertia(next_chiral, params, cubical, spacing).solve(p_half.batch()).field()
        next_momentum = damp_half * (
            p_half + (0.5 * h) * skyrme_torque(next_chiral, rate_end, p_half, phi_elec_mid, params, cubical, spacing)
        )

        # Closing half-step staggered leapfrog on the electron at updated nuclear potential.
        phi_nuc_1 = numerical.lattice_poisson(
            nuclear_charge_density(next_chiral, params.nuclear_charge, cubical, spacing), cubical, spacing,
        )
        next_electron = electron_leapfrog(mid_electron, phi_nuc_1, 0.5 * h)
        return next_chiral, next_momentum, next_electron

    def substep(_, carry):
        return jax.lax.fori_loop(0, 3, lambda k, st: strang_step(st, weights[k] * step_dt), carry)

    return jax.lax.fori_loop(0, n_substeps, substep, (chiral, momentum, electron))


def coupled_evolution(
    initial_chiral: Chiral,
    initial_momentum: Momentum,
    initial_electron: MultiChain,
    params: MoleculeParameters,
    cubical: Cubical,
    spacing: float,
    step_dt: float,
    n_substeps: int,
    n_frames: int,
    damping: float,
) -> Iterator[tuple[Chiral, Momentum, MultiChain]]:
    """Each yielded tuple `(chiral, momentum, electron)` advances the coupled Skyrme-proton and
    relativistic-electron system by `n_substeps` symplectic Strang-split Lie-Verlet and staggered
    leapfrog steps."""
    state = (initial_chiral.normalized(), initial_momentum, initial_electron)
    for frame in range(n_frames):
        yield state
        if frame < n_frames - 1:
            state = advance_coupled(*state, params, cubical, spacing, step_dt, n_substeps, damping)
