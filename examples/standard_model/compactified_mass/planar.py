"""This module models a planar relativistic electron on a periodic cubical torus whose mass is an internal direction.

The electron is modelled as an even element of the internal algebra `t- s+ a+` carried on the
vertices, edges, and faces of a two-dimensional periodic cubical torus. Its charge turns states in
the internal plane `sa` from the left, so a magnetic potential places an internal rotor on every
edge, and the gauged coboundary minus its metric adjugate builds the skew-adjoint kinetic operator
`dirac`. Multiplying `dirac` by `sa` forms the symmetric kinetic Hamiltonian, whose square equals
`-dirac * dirac`.

An internal mass vector `m` in the plane `(s, a)` multiplies the electron from the right through
`-parity * (tsa * Electron * m)`, anticommuting with the kinetic term when uniform so the squared
energy of a constant-mass level equals the squared mass plus the eigenvalue of `-dirac * dirac`. A
position-dependent mass direction that winds around two points in `(s, a)` binds zero-energy states
inside the mass gap, and a round well mixing an electric potential with a dip in the mass along `s`
splits orbiting states of opposite spin-orbit alignment with opposite signs that cancel at equal
shares.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.standard_model.compactified_mass import numerical
from numga import Algebra, NumpyContext, stack, where
from numga.chains import ChainMap, MultiChain
from numga.sparse import Sparse
from numga.topology import Cubical

# Planar geometry on the two-dimensional torus.
space = Algebra("x+y+")
smv = NumpyContext(space).multivector
SpacePoint = space.gatype.antivector()                                        # Antivector-
SpaceScalar = space.gatype.scalar()                                           # Scalar+

# Internal time-and-mass algebra `t-s+a+`: charge turns in `sa`, mass points in `(s, a)`.
ga = Algebra("t-s+a+")
ctx = NumpyContext(ga)
mv = ctx.multivector
Scalar = ga.gatype.scalar()                                                   # Scalar+
Electron = ga.gatype.even()                                                   # Even+
MassVector = ga.gatype.vector().derive.within(Algebra("s+a+"))                # Vector+
PhaseRotor = (mv.scalar() + mv.sa).gatype                                     # Rotor+

# Positive-definite metric pairing on even internal states: `electron_metric(e) & e == ||e||^2`.
electron_metric = (mv.t >> Electron).dual_inverse()                           # [] Electron- <- Electron+
electron_metric_inv = electron_metric.inverse()                               # [] Electron+ <- Electron-
# Every planar Kähler–Dirac level carries this many real copies across the four internal components and two tastes.
n_copies = 8


# --- plumbing -------------------------------------------------------------------------
def periodic_displacements(displacements: SpacePoint, box_span: float) -> SpacePoint:
    """Wraps torus coordinate differences onto `[-box_span / 2, box_span / 2)` along each planar axis."""
    half_box = 0.5 * box_span
    displacements = displacements + where(
        (smv.x & displacements) < -half_box, 0 * displacements + box_span * smv.x.dual(), 0 * displacements
    )
    displacements = displacements + where(
        (smv.y & displacements) < -half_box, 0 * displacements + box_span * smv.y.dual(), 0 * displacements
    )
    displacements = displacements - where(
        (smv.x & displacements) >= half_box, 0 * displacements + box_span * smv.x.dual(), 0 * displacements
    )
    return displacements - where(
        (smv.y & displacements) >= half_box, 0 * displacements + box_span * smv.y.dual(), 0 * displacements
    )


def cell_centres(cubical: Cubical, positions: SpacePoint, box_span: float) -> tuple[SpacePoint, ...]:
    """The unwrapped midpoint positions (`SpacePoint-[V, E, F]`) locate all vertices, edges, and faces on `cubical`."""
    centres = [positions]
    for grade in range(1, cubical.n_dim + 1):
        anchors = positions.batch()[cubical.anchors[grade]].field()           # SpacePoint-[N[grade]]
        corner_offsets = periodic_displacements(cubical.incidence[grade, 0] * positions - anchors[None], box_span)
        centres.append(anchors + corner_offsets.mean(axis=0))
    return tuple(centres)


def cell_centre_coordinates(cubical: Cubical, spacing: float) -> tuple[np.ndarray, ...]:
    """The unwrapped periodic coordinates (`[V, 2]`, `[E, 2]`, `[F, 2]`) locate all vertices, edge
    midpoints, and face centres on `cubical`."""
    vertex_coords = cubical.coordinates.astype(float)                         # [V, 2]
    edges = cubical.elements[1]                                               # [E, 2]
    edge_step = (vertex_coords[edges[:, 1]] - vertex_coords[edges[:, 0]]) % np.asarray(cubical.shape)
    edge_coords = vertex_coords[edges[:, 0]] + 0.5 * edge_step                # [E, 2]
    face_coords = vertex_coords[cubical.anchors[2]] + 0.5                     # [F, 2]
    return vertex_coords * spacing, edge_coords * spacing, face_coords * spacing


def y_edge_indicator(cubical: Cubical) -> Scalar:
    """This indicator scalar (`Scalar+[E]`) equals one on edges directed along `y` and zero on edges along `x`."""
    coords = cubical.coordinates                                              # [V, 2]
    edges = cubical.elements[1]                                               # [E, 2]
    step_y = (coords[edges[:, 1], 1] - coords[edges[:, 0], 1]) % cubical.shape[1]   # [E]
    return mv.scalar((step_y > 0).astype(float)[:, None]).field()             # Scalar+[E]


def edge_selectors(cubical: Cubical, positions: SpacePoint, spacing: float, box_span: float) -> tuple[Sparse, Sparse, Sparse, Sparse]:
    """The returned tuple holds axis-restricted edge readers `(x_read, y_read)` and their tail-vertex bijections `(x_tail, y_tail)`."""
    edge_steps = periodic_displacements(cubical.d[0] * positions, box_span)   # SpacePoint-[E]
    is_x = np.asarray((smv.x & edge_steps).abs() > 0.5 * spacing)             # [E]
    is_y = np.asarray((smv.y & edge_steps).abs() > 0.5 * spacing)             # [E]
    x_read = cubical.reading(np.flatnonzero(is_x), 1)                         # Scalar+[V <- E]
    y_read = cubical.reading(np.flatnonzero(is_y), 1)                         # Scalar+[V <- E]
    x_tail = x_read * cubical.incidence[1, 0][0]                              # Scalar+[V <- V]
    y_tail = y_read * cubical.incidence[1, 0][0]                              # Scalar+[V <- V]
    return x_read, y_read, x_tail, y_tail


def landau_link_angles(cubical: Cubical, n_flux: int) -> SpaceScalar:
    """The link phase angles (`SpaceScalar+[E]`) in `sa` thread `n_flux` quanta of magnetic flux
    uniformly across `cubical`. Edges along `y` turn in proportion to the coordinate along `x`, and
    closing seam edges along `x` absorb the periodic jump."""
    coords = cubical.coordinates.astype(float)                                # [V, 2]
    positions = (smv.x.dual() * coords[:, 0] + smv.y.dual() * coords[:, 1]).field()  # SpacePoint-[V]
    edge_steps = cubical.d[0] * positions                                     # SpacePoint-[E]
    tail_positions = cubical.incidence[1, 0][0] * positions                   # SpacePoint-[E]
    step_x = smv.x & edge_steps                                               # SpaceScalar+[E]
    tail_x = smv.x & tail_positions                                           # SpaceScalar+[E]
    tail_y = smv.y & tail_positions                                           # SpaceScalar+[E]
    flux = 2.0 * np.pi * n_flux / cubical.n_vertices
    seam_angles = where(step_x < 0, -flux * cubical.shape[0] * tail_y, 0 * tail_y)  # SpaceScalar+[E]
    return where(step_x.abs() > 0.5, seam_angles, flux * tail_x)              # SpaceScalar+[E]


# --- math -----------------------------------------------------------------------------
def dirac_operator(cubical: Cubical, spacing: float, links: PhaseRotor | None) -> ChainMap:
    """The skew-adjoint kinetic operator `(d_A - d_A*) / spacing` acts on `cubical`, gauged by
    per-edge phase rotors `links` (`[E] PhaseRotor+`) when provided."""
    if links is None:
        covariant = cubical.coboundary * Electron
    else:
        covariant = ChainMap.coboundary(cubical, links * Electron)
    codifferential = electron_metric_inv(electron_metric(covariant).adjugate())
    return (covariant - codifferential) / spacing


def planar_hodge_star(cubical: Cubical, positions: SpacePoint, spacing: float, box_span: float) -> ChainMap:
    """The planar Hodge star on `cubical` maps `0 -> 2` with `+1`, `2 -> 0` with `-1`, `x`-edges to
    `y`-edges with `-1`, and `y`-edges to `x`-edges with `+1`, acting as a quarter-turn spin plane."""
    x_read, y_read, x_tail, y_tail = edge_selectors(cubical, positions, spacing, box_span)
    face_anchor = cubical.anchor[2, 0]                                        # Scalar+[F <- V]
    edge_star = (
        x_read.adjugate() * (x_tail * y_tail.adjugate()) * y_read
        - y_read.adjugate() * (y_tail * x_tail.adjugate()) * x_read
    )                                                                         # Scalar+[E <- E]
    return ChainMap({(2, 0): face_anchor, (0, 2): -face_anchor.adjugate(), (1, 1): edge_star}, n_grades=3)


def grade_derivatives(cubical: Cubical, positions: SpacePoint, spacing: float, box_span: float) -> tuple[ChainMap, ChainMap]:
    """The skew-adjoint central differences `(dx, dy)` act uniformly across vertices, edges, and faces."""
    x_read, y_read, x_tail, y_tail = edge_selectors(cubical, positions, spacing, box_span)
    face_anchor = cubical.anchor[2, 0]                                        # Scalar+[F <- V]
    x_shift = x_tail.adjugate() * (x_read * cubical.incidence[1, 0][1])       # Scalar+[V <- V]
    y_shift = y_tail.adjugate() * (y_read * cubical.incidence[1, 0][1])       # Scalar+[V <- V]
    dx_v = (x_shift - x_shift.adjugate()) / (2.0 * spacing)                   # Scalar+[V <- V]
    dy_v = (y_shift - y_shift.adjugate()) / (2.0 * spacing)                   # Scalar+[V <- V]

    def lift(op_v: Sparse) -> ChainMap:
        op_e = (
            x_read.adjugate() * (x_tail * op_v * x_tail.adjugate()) * x_read
            + y_read.adjugate() * (y_tail * op_v * y_tail.adjugate()) * y_read
        )
        op_f = face_anchor * op_v * face_anchor.adjugate()
        return ChainMap({(0, 0): op_v, (1, 1): op_e, (2, 2): op_f}, n_grades=3)

    return lift(dx_v), lift(dy_v)


def landau_levels(cubical: Cubical, spacing: float, n_flux: int, n_levels: int) -> Scalar:
    """The lowest `n_levels` eigenvalues (`[n_levels] Scalar+`) of `-dirac * dirac` on `cubical`
    threaded by `n_flux` quanta of magnetic flux give the squared kinetic Landau energies."""
    angles = ctx.include_from_algebra(landau_link_angles(cubical, n_flux).batch())  # [E] Scalar+
    links = (angles * mv.sa).exp()                                            # [E] PhaseRotor+
    dirac = dirac_operator(cubical, spacing, links)
    laplacian = -(dirac * dirac)
    template = MultiChain.zeros(ctx, cubical.n_elements, Electron)
    eigenvalues, _ = numerical.chain_eigsh(laplacian, template, n_levels, shift=-1e-4)
    return eigenvalues


def winding_mass_levels(
    cubical: Cubical,
    spacing: float,
    masses: list[MultiChain],
    n_states: int,
) -> tuple[Scalar, list[MultiChain]]:
    """The lowest-`|E|` energies (`[n_cases, n_states] Scalar+`) and electron states (`list[MultiChain]`)
    are solved for each graded internal mass vector field in `masses`."""
    dirac = dirac_operator(cubical, spacing, None)
    kinetic = mv.sa * dirac
    parity = ChainMap.parity(cubical.n_elements)
    template = MultiChain.zeros(ctx, cubical.n_elements, Electron)
    all_energies, all_modes = [], []
    for mass_chain in masses:
        mass_map = ChainMap.diagonal(tuple(mv.tsa * Electron * mass_chain[k] for k in range(3)))
        hamiltonian = kinetic - parity * mass_map
        energies, modes = numerical.chain_eigsh(hamiltonian, template, n_states, shift=0.0)
        all_energies.append(energies)
        all_modes.append(modes)
    return stack(all_energies), all_modes


def well_levels(
    cubical: Cubical,
    spacing: float,
    masses: list[MultiChain],
    potentials: list[MultiChain],
    floor: float,
    n_states: int,
) -> tuple[Scalar, list[MultiChain]]:
    """The lowest `n_states` energies above `floor` (`[n_cases, n_states] Scalar+`) and electron
    states (`list[MultiChain]`) are solved for each graded mass and potential well."""
    dirac = dirac_operator(cubical, spacing, None)
    kinetic = mv.sa * dirac
    parity = ChainMap.parity(cubical.n_elements)
    template = MultiChain.zeros(ctx, cubical.n_elements, Electron)
    all_energies, all_modes = [], []
    for mass_chain, pot_chain in zip(masses, potentials):
        mass_map = ChainMap.diagonal(tuple(mv.tsa * Electron * (mass_chain[k] * mv.s) for k in range(3)))
        pot_map = ChainMap.diagonal(tuple(pot_chain[k] * Electron for k in range(3)))
        hamiltonian = kinetic - parity * mass_map + pot_map
        energies, modes = numerical.chain_eigsh(hamiltonian, template, n_states, shift=floor)
        all_energies.append(energies)
        all_modes.append(modes)
    return stack(all_energies), all_modes


def orbit_spin_alignments(
    cubical: Cubical,
    spacing: float,
    positions: SpacePoint,
    box_span: float,
    electrons: MultiChain,
) -> Scalar:
    """The spin-orbit alignment (`[n_states] Scalar+`) of each electron state about the origin of
    `positions` is positive when orbiting with its spin and negative when orbiting against it."""
    centres = cell_centres(cubical, positions, box_span)
    dx, dy = grade_derivatives(cubical, positions, spacing, box_span)
    hodge = planar_hodge_star(cubical, positions, spacing, box_span)
    coord_x = tuple(ctx.include_from_algebra(smv.x & centre) for centre in centres)
    coord_y = tuple(ctx.include_from_algebra(smv.y & centre) for centre in centres)
    orbit_op = ChainMap.diagonal(tuple(-coord_y[k] for k in range(3))) * dx + ChainMap.diagonal(coord_x) * dy
    spin_modes = hodge(electrons) * 0.5
    orbit_modes = orbit_op(electrons)
    return (
        (electron_metric(spin_modes[0]) & orbit_modes[0]).select[0].sites.sum()
        + (electron_metric(spin_modes[1]) & orbit_modes[1]).select[0].sites.sum()
        + (electron_metric(spin_modes[2]) & orbit_modes[2]).select[0].sites.sum()
    )


def vertex_densities(cubical: Cubical, electrons: MultiChain) -> Scalar:
    """Lifts vertex, edge, and face electron probability densities evenly onto vertices (`[...] Scalar+[V]`)."""
    cell_densities = electrons.map(lambda chain: (electron_metric(chain) & chain).select[0])
    return cubical.vertex_average.adjugate()(cell_densities)[0]


def boosted_packets(
    cubical: Cubical,
    places: tuple[SpacePoint, ...],
    envelope: tuple[Scalar, ...],
    mass: float,
    rapidity: float,
) -> MultiChain:
    """Two planar electron packets (`[2] MultiChain(Electron+)`) under `envelope` start along `y`
    with the same current rapidity. The first carries the travelling phase lag of that motion and
    the second carries the uniform phase of an electron at rest."""
    is_y = y_edge_indicator(cubical)                                          # Scalar+[E]
    momentum = mass * np.sinh(rapidity)
    rest_weight = np.cosh(rapidity / 2.0)
    move_weight = -np.sinh(rapidity / 2.0)
    vertex_lag = ctx.include_from_algebra(momentum * (smv.y & places[0]))     # Scalar+[V]
    edge_lag = ctx.include_from_algebra(momentum * (smv.y & places[1]))       # Scalar+[E]
    # An electron at rest swings between `1` and `ts` at rate `mass`; in motion that swing lags along `y` by `momentum`.
    vertex_swing = vertex_lag.cos() + vertex_lag.sin() * mv.ts                # Even+[V]
    edge_swing = edge_lag.cos() + edge_lag.sin() * mv.ts                      # Even+[E]
    zero_face = MultiChain.zeros(ctx, cubical.n_elements, Electron)[2]        # Even+[F]
    gliding = MultiChain(
        (envelope[0] * (rest_weight * vertex_swing)).cast(Electron),
        (envelope[1] * is_y * (move_weight * edge_swing)).cast(Electron),
        zero_face,
    )
    trembling = MultiChain(
        (envelope[0] * (rest_weight * mv.scalar())).cast(Electron),
        (envelope[1] * is_y * (move_weight * mv.scalar())).cast(Electron),
        zero_face,
    )
    return MultiChain(*(stack((gliding[k], trembling[k])) for k in range(3)))


def electron_states(
    cubical: Cubical,
    spacing: float,
    mass: float,
    electron: MultiChain,
    step: float,
    n_steps: int,
    stride: int,
) -> Iterator[MultiChain]:
    """Yields `electron` (`[...] MultiChain(Electron+)`) every `stride` leapfrog steps of free planar
    motion with uniform `mass`, alternating the two bipartite halves split by
    `parity * (t * Electron * t.inverse())`."""
    dirac = dirac_operator(cubical, spacing, None)
    parity = ChainMap.parity(cubical.n_elements)
    rate = dirac - parity * (mv.t * Electron * (mass * mv.s))
    split = parity * (mv.t * Electron * mv.t.inverse())
    # The time-evolution rate maps each bipartite half strictly into the other.
    rate_moving = 0.5 * (rate - split * rate)
    rate_resting = 0.5 * (rate + split * rate)
    yield electron
    for index in range(1, n_steps + 1):
        electron = electron + step * rate_moving(electron)
        electron = electron + step * rate_resting(electron)
        if index % stride == 0:
            yield electron


def packet_centres(places: tuple[SpacePoint, ...], electrons: list[MultiChain]) -> Scalar:
    """The mean height along `y` of each electron's probability density above the origin of `places`
    is computed frame by frame (`[n_frames, ...] Scalar+`)."""
    y_coords = tuple(ctx.include_from_algebra(smv.y & centre) for centre in places)
    heights = []
    for electron in electrons:
        densities = electron.map(lambda chain: (electron_metric(chain) & chain).select[0])
        numerator = sum((densities[k] * y_coords[k]).sites.sum() for k in range(3))
        denominator = sum(densities[k].sites.sum() for k in range(3))
        heights.append(numerator / denominator)
    return stack(heights)
