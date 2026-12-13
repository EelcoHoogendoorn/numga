"""This module models a planar relativistic electron on a periodic cubical torus whose mass vector
lives in a three-dimensional internal space `(s, a, d)`.

The electron is modelled as an even element of the internal algebra `t- s+ a+ d+` carried on the
vertices, edges, and faces of a two-dimensional periodic cubical torus. Its charge turns states in
the internal plane `sa` from the left, and the coboundary minus its metric adjugate builds the
skew-adjoint spatial operator `dirac`. Multiplying `dirac` by `sa` forms the symmetric kinetic
Hamiltonian, whose square equals `-dirac * dirac`.

An internal mass vector `m` in `(s, a, d)` multiplies the electron from the right through
`-parity * (tsa * Electron * m)`, anticommuting with the kinetic term when uniform so the squared
energy of a constant-mass level equals the squared mass plus the eigenvalue of `-dirac * dirac`.
Starting from a planar vortex in `(s, a)` whose magnitude vanishes at its cores, filling the cores
along the third internal direction `d` raises the mass magnitude everywhere to a constant value on
the two-sphere `S^2`, yielding either a topologically trivial texture (`Q = 0`, same sign of `d` in
all cores) or a baby Skyrmion (`Q = 2`, opposite signs of `d` in vortices and antivortices).

The local symmetric involution `sector_involution = t * Electron * sad` commutes with the
Hamiltonian for every mass field in `(s, a, d)` and anticommutes with the bipartite parity split
`parity * (t * Electron * t.inverse())`. Every eigenstate `(E, psi)` in its `+1` eigenspace
therefore pairs with an exact orthogonal partner `(-E, split(psi))` in its `-1` eigenspace, halving
the sparse eigensolve dimension without approximation.
"""

from __future__ import annotations

from functools import cache
from itertools import product

import numpy as np
from scipy.sparse import block_diag
from scipy.sparse.linalg import eigsh

from examples.standard_model.compactified_mass import numerical
from numga import Algebra, NumpyContext, stack
from numga.chains import ChainMap, MultiChain
from numga.topology import Cubical

# Planar geometry on the two-dimensional torus.
space = Algebra("x+y+")
smv = NumpyContext(space).multivector
SpacePoint = space.gatype.antivector()                                        # Antivector-
SpaceScalar = space.gatype.scalar()                                           # Scalar+

# Internal time-and-mass algebra `t-s+a+d+`: charge turns in `sa`, mass points in `(s, a, d)`.
ga = Algebra("t-s+a+d+")
ctx = NumpyContext(ga)
mv = ctx.multivector
Scalar = ga.gatype.scalar()                                                   # Scalar+
Electron = ga.gatype.even()                                                   # Even+
MassVector = ga.gatype.vector().derive.within(Algebra("s+a+d+"))              # Vector+

# Positive-definite metric pairing on even internal states: `(electron_metric(e) & e).select[0] == ||e||^2`.
electron_metric = (mv.t >> Electron).dual_inverse()                           # [] Electron- <- Electron+
electron_metric_inv = electron_metric.inverse()                               # [] Electron+ <- Electron-
# Commuting symmetric involution splitting the eight internal components into two exact four-component sectors.
sector_involution = mv.t * Electron * mv.sad                                  # [] Electron+ <- Electron+
# Oriented unit volume of the three-dimensional internal mass space `(s, a, d)`.
mass_volume = mv.sad                                                          # [] Trivector+
# Every planar Kähler–Dirac level carries this many real copies across the eight internal components and two tastes.
n_copies = 16
# Gauss points along each axis of a face at which the mass direction's `S^2` Skyrmion winding is read.
n_winding_points = 3


# --- plumbing -------------------------------------------------------------------------
def cell_centre_coordinates(cubical: Cubical, spacing: float) -> tuple[np.ndarray, ...]:
    """The unwrapped periodic coordinates (`[V, 2]`, `[E, 2]`, `[F, 2]`) locate all vertices, edge
    midpoints, and face centres on `cubical`."""
    vertex_coords = cubical.coordinates.astype(float)                         # [V, 2]
    edges = cubical.elements[1]                                               # [E, 2]
    edge_step = (vertex_coords[edges[:, 1]] - vertex_coords[edges[:, 0]]) % np.asarray(cubical.shape)
    edge_coords = vertex_coords[edges[:, 0]] + 0.5 * edge_step                # [E, 2]
    face_coords = vertex_coords[cubical.anchors[2]] + 0.5                     # [F, 2]
    return vertex_coords * spacing, edge_coords * spacing, face_coords * spacing


@cache
def square_quadrature(n_points: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The Gauss points of a square face with `n_points` along each axis: the weight of each point
    (`[n_points ** 2]`), the share of each of the face's four corners in a bilinear reading at each
    point (`[n_points ** 2, 4]`), and the slope of that share along each axis over the face's edge
    (`[2, n_points ** 2, 4]`), with the corners in the order of `Cubical.elements`."""
    nodes, node_weights = np.polynomial.legendre.leggauss(n_points)
    places = np.array(list(product(0.5 + 0.5 * nodes, repeat=2)))             # [n_points ** 2, 2]
    weights = np.array(list(product(0.5 * node_weights, repeat=2))).prod(axis=-1)   # [n_points ** 2]
    far = np.array(list(product((0, 1), repeat=2)))                           # [4, 2]
    along = np.where(far == 1, places[:, None], 1.0 - places[:, None])        # [n_points ** 2, 4, 2]
    slopes = np.stack([(2 * far[:, axis] - 1) * np.delete(along, axis, axis=-1).prod(axis=-1) for axis in range(2)])
    return weights, along.prod(axis=-1), slopes


def sector_eigsh(
    hamiltonian: ChainMap,
    template: MultiChain,
    n_states: int,
) -> tuple[Scalar, MultiChain]:
    """The `n_states` (even) lowest-`|E|` ascending eigenvalues (`[n_states] Scalar+`) and exact
    orthonormal eigenstates (`[n_states] MultiChain`) of `hamiltonian` on `template`, solved in the
    `+1` eigenspace of `t * Electron * sad` and paired with their `-E` partners in the `-1` sector."""
    local_ctx = template.context
    local_mv = local_ctx.multivector
    local_electron = local_ctx.algebra.gatype.even()
    local_sector = local_mv.t * local_electron * local_mv.sad
    sector_values, sector_states = local_sector.eigh()
    basis = np.asarray(sector_states[sector_values > 0].kernel, dtype=np.float64).T   # [8, 4]
    matrix = numerical._chainmap_to_csc(hamiltonian, template).astype(np.float64)
    counts = tuple(chain.structural_shape[0] for chain in template)
    projector = block_diag([basis] * sum(counts), format="csc")
    reduced = (projector.T @ matrix @ projector).tocsc()
    start = np.random.default_rng(0).standard_normal(reduced.shape[0])
    half_values, half_vectors = eigsh(reduced, k=n_states // 2, sigma=0.0, which="LM", v0=start)
    plus_modes = template.unpack((projector @ half_vectors).T)
    # The bipartite parity split anticommutes with both `hamiltonian` and `t * Electron * sad`, mapping `(E, +1) -> (-E, -1)`.
    parity_split = ChainMap.parity(counts) * (local_mv.t * local_electron * local_mv.t.inverse())
    minus_modes = parity_split(plus_modes)
    all_values = np.concatenate((half_values, -half_values))                  # [n_states]
    order = np.argsort(all_values)                                            # [n_states]
    combined = MultiChain(*(
        stack((plus_modes[grade], minus_modes[grade]), axis=0).reshape((-1,) + plus_modes[grade].shape[1:])
        for grade in range(3)
    ))
    energies = local_mv.scalar(all_values[order, None])                       # [n_states] Scalar+
    modes = combined.map(lambda chain: chain[order])
    return energies, modes


# --- math -----------------------------------------------------------------------------
def dirac_operator(cubical: Cubical, spacing: float) -> ChainMap:
    """The skew-adjoint kinetic operator `(d - d*) / spacing` acts on `cubical`."""
    covariant = cubical.coboundary * Electron
    codifferential = electron_metric_inv(electron_metric(covariant).adjugate())
    return (covariant - codifferential) / spacing


def filling_hamiltonian(cubical: Cubical, spacing: float, mass_chain: MultiChain) -> ChainMap:
    """The real symmetric Hamiltonian of a planar electron whose internal mass vector in `(s, a, d)`
    is `mass_chain` combines `sa * dirac` with the alternating-parity mass coupling."""
    dirac = dirac_operator(cubical, spacing)
    parity = ChainMap.parity(cubical.n_elements)
    mass_map = ChainMap.diagonal(tuple(mv.tsa * Electron * mass_chain[k] for k in range(3)))
    return mv.sa * dirac - parity * mass_map


def filling_levels(
    cubical: Cubical,
    spacing: float,
    masses: list[MultiChain],
    n_states: int,
) -> tuple[Scalar, list[MultiChain]]:
    """The lowest-`|E|` energies (`[n_cases, n_states] Scalar+`) and electron states (`list[MultiChain]`)
    are solved for each graded internal mass vector field in `masses`."""
    dirac = dirac_operator(cubical, spacing)
    kinetic = mv.sa * dirac
    parity = ChainMap.parity(cubical.n_elements)
    template = MultiChain.zeros(ctx, cubical.n_elements, Electron)
    all_energies, all_modes = [], []
    for mass_chain in masses:
        mass_map = ChainMap.diagonal(tuple(mv.tsa * Electron * mass_chain[k] for k in range(3)))
        hamiltonian = kinetic - parity * mass_map
        energies, modes = sector_eigsh(hamiltonian, template, n_states)
        all_energies.append(energies)
        all_modes.append(modes)
    return stack(all_energies), all_modes


def vertex_densities(cubical: Cubical, electrons: MultiChain) -> Scalar:
    """Lifts vertex, edge, and face electron probability densities evenly onto vertices (`[...] Scalar+[V]`)."""
    cell_densities = electrons.map(lambda chain: (electron_metric(chain) & chain).select[0])
    return cubical.vertex_average.adjugate()(cell_densities)[0]


def band_density(cubical: Cubical, electrons: MultiChain, energies: Scalar, n_band: int) -> Scalar:
    """The mean lifted vertex probability density (`Scalar+[V]`) of the `n_band` states nearest zero
    energy is invariant under basis rotations within degenerate multiplets."""
    order = energies.abs().argsort()[:n_band]                                 # [n_band]
    densities = vertex_densities(cubical, electrons.map(lambda chain: chain[order]))   # [n_band] Scalar+[V]
    return densities.mean(axis=0)                                             # Scalar+[V]


def inverse_participation(densities: Scalar) -> Scalar:
    """The inverse participation ratio (`[...] Scalar+`) of a positive vertex probability density
    field equals `1 / V` for a uniform state and rises toward `1` as density concentrates."""
    shares = densities / densities.sites.sum()                                # [...] Scalar+[V]
    return shares.squared().sites.sum()                                       # [...] Scalar+


def skyrmion_winding(mass_direction: MassVector, cubical: Cubical) -> Scalar:
    """The share of the internal two-sphere, of area `4 pi`, that the mass directions of each face
    sweep (`Scalar+[F]`), summing to the `S^2` Skyrmion winding number `Q`:
    `(n ^ d_x n ^ d_y n).scalar_product(~sad) / |n|^3` of the bilinearly read direction from
    `mass_direction` (`MassVector+[V]`), summed over each face's Gauss points."""
    weights, shares, slopes = square_quadrature(n_winding_points)
    corners = cubical.incidence[2, 0] * mass_direction                        # [4] MassVector+[F]
    interior = (shares * corners).sum(axis=1)                                 # [n_winding_points ** 2] MassVector+[F]
    gradients = (slopes * corners).sum(axis=2)                                # [2, n_winding_points ** 2] MassVector+[F]
    # A direction read between corners is shorter than one; dividing by `|n|^3` measures the unit direction's solid angle.
    norm_sq = interior.scalar_norm_squared()                                  # [n_winding_points ** 2] Scalar+[F]
    swept = (interior ^ gradients[0] ^ gradients[1]) / (norm_sq * norm_sq.square_root())
    return (swept.scalar_product(~mass_volume) * weights).sum(axis=0) / (4.0 * np.pi)
