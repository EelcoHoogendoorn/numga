"""Three-dimensional gluon fields and coupled three-colour quarks evolve on a periodic cubical torus
in a real six-dimensional colour algebra.

Three colour directions `r, g, b`, each paired with a phase direction `u, v, w`, span a six-dimensional
Euclidean space with fifteen rotation planes. Leaving the three-quark volume `rgb - rvw - ugw - uvb`
unchanged isolates the eight gluon planes, and a duality map reads intrinsic colour charges from quark
densities, quark currents, and face loop rotors onto those eight planes.

On a periodic cubical torus, each edge carries a colour rotor link and a chromoelectric bivector in
the gluon planes, while each vertex carries a quark and its momentum as intrinsic antivectors. An
edge reads its two ends through `topology.incidence[1, 0]` and a face reads its four edges in cyclic
order through `topology.incidence[2, 1]`, so the rotor around a face is the product of its four
links. Symplectic stepping with a time-reversible Cayley link drift conserves total energy and keeps
the covariant divergence of the electric field matched to the quark colour charge at every vertex.

In lattice gauge theory, these correspond to SU(3) link matrices and chromoelectric fields evolving
under the Kogut-Susskind Hamiltonian coupled to a gauged Klein-Gordon field.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np

from examples.util.solvers import conjugate_gradient
from numga import Algebra, stack
from numga.backend.jax import JaxContext
from numga.topology import Cubical

jax.config.update("jax_enable_x64", True)

# Six-dimensional real colour algebra pairing colours (r, g, b) with phase partners (u, v, w).
ga = Algebra("r+g+b+u+v+w+")
context = JaxContext(ga, execution="dense")
mv = context.multivector

Scalar = ga.gatype.scalar()                                                   # Scalar+
Quark = ga.gatype.antivector()                                                # Antivector-
GluonPlane = ga.gatype.bivector()                                             # Bivector+
ColorCharge = ga.gatype.antibivector()                                        # Antibivector-
ColorRotor = ga.gatype.even()                                                 # Even+

# Fifteen independent rotation planes span six-dimensional colour space.
n_planes = 15

# Quarter-turn phase plane, extrinsic baryon volume, six-dimensional volume element, and charge conjugation.
phase_plane = mv.ru + mv.gv + mv.bw                                           # [] Bivector+
baryon_volume = mv.rgb - mv.rvw - mv.ugw - mv.uvb                             # [] Trivector+
colour_volume = mv.rgbuvw                                                     # [] Pseudoscalar+
charge_conjugation = mv.uvw                                                   # [] Trivector+
colour_planes = stack((mv.r, mv.g, mv.b))                                     # [3] Vector+
phase_planes = stack((mv.u, mv.v, mv.w))                                      # [3] Vector+
colour_directions = colour_planes.dual()                                      # [3] Antivector-

# Stabilizer obstruction isolating the eight su(3) gluon planes out of the fifteen planes of SO(6).
stabilizer = GluonPlane.commutator(baryon_volume)                             # [] Trivector+ <- Bivector+
obstruction = stabilizer.adjugate()(stabilizer.dual())                        # [] Antibivector- <- Bivector+
obstruction_values, all_planes = (GluonPlane & obstruction(GluonPlane)).eigh()  # [n_planes] Scalar+, [n_planes] Bivector+
gluons = all_planes[:8]                                                       # [8] Bivector+

# Duality map reading intrinsic colour charges onto the eight su(3) gluon planes.
su3_charge_map = (gluons * (gluons & ColorCharge)).sum(axis=0)                # [] Bivector+ <- Antibivector-

# Orthonormal su(3) gluon basis grouped into three colour-exchange doublets and two Cartan planes.
rg_planes = stack(((mv.rg + mv.uv) / np.sqrt(2), (mv.rv + mv.gu) / np.sqrt(2)))   # [2] Bivector+
gb_planes = stack(((mv.gb + mv.vw) / np.sqrt(2), (mv.gw + mv.bv) / np.sqrt(2)))   # [2] Bivector+
rb_planes = stack(((mv.br + mv.wu) / np.sqrt(2), (mv.bu + mv.rw) / np.sqrt(2)))   # [2] Bivector+
cartan_planes = stack((
    (mv.ru - mv.gv) / np.sqrt(2),
    (mv.ru + mv.gv - 2 * mv.bw) / np.sqrt(6),
))                                                                            # [2] Bivector+
channel_planes = stack((rg_planes, gb_planes, rb_planes, cartan_planes))      # [4, 2] Bivector+
rg_plane = rg_planes[0]                                                       # [] Bivector+
gb_plane = gb_planes[0]                                                       # [] Bivector+
rb_plane = rb_planes[0]                                                       # [] Bivector+


# --- math -----------------------------------------------------------------------------
@jax.jit
def link_exponential(potential: GluonPlane, factor: jax.Array | float) -> ColorRotor:
    """Exponentiating bivector potentials gives unit colour link rotors (`Even+[E]`)."""
    return (potential * factor).exp(n=3)


def plaquettes(topology: Cubical, links: ColorRotor) -> ColorRotor:
    """The rotor around each face is the product of its four edge links taken out along the first
    edge, on along the second, and back against the two opposite edges."""
    out, on, back, home = topology.incidence[2, 1] * links                    # Even+[F], Even+[F], Even+[F], Even+[F]
    return out * on * back.reverse() * home.reverse()


def plaquette_force(plaquette: ColorRotor) -> GluonPlane:
    """Joining the three colour directions with their images under each face rotor and reading that
    intrinsic colour charge onto the gluon planes gives the restoring pull of each face."""
    # Because SU(3) rotors commute with phase_plane, the three colour directions supply half of the 6D pairing.
    rotated_quarks = (plaquette >> colour_directions).select[5]               # [3] Antivector-[F]
    plaquette_charge = (colour_directions & rotated_quarks).sum(axis=0)       # Antibivector-[F]
    return 2 * su3_charge_map(plaquette_charge)


def covariant_divergence(topology: Cubical, spacing: float, links: ColorRotor, electric: GluonPlane) -> GluonPlane:
    """At each vertex, the covariant divergence gathers the chromoelectric field on outgoing edges
    less the field on incoming edges carried back across their links."""
    tail, head = topology.incidence[1, 0]                                     # Scalar+[E <- V], Scalar+[E <- V]
    arriving = (links.reverse() >> electric).select[2]                        # Bivector+[E]
    return (tail.adjugate() * electric - head.adjugate() * arriving) / spacing


def covariant_gradient(topology: Cubical, spacing: float, links: ColorRotor, potential: GluonPlane) -> GluonPlane:
    """On each edge, the covariant gradient subtracts the potential at the tail from the potential
    at the head carried back across the edge's link."""
    tail, head = topology.incidence[1, 0]                                     # Scalar+[E <- V], Scalar+[E <- V]
    return ((links >> (head * potential)).select[2] - tail * potential) / spacing


def covariant_laplacian(topology: Cubical, spacing: float, links: ColorRotor, quark: Quark) -> Quark:
    """At each vertex, the covariant Laplacian sums across every incident edge the neighbouring
    quark carried across the link minus the quark at that vertex."""
    tail, head = topology.incidence[1, 0]                                     # Scalar+[E <- V], Scalar+[E <- V]
    from_head = (links >> (head * quark)).select[5] - tail * quark            # Antivector-[E]
    from_tail = (links.reverse() >> (tail * quark)).select[5] - head * quark  # Antivector-[E]
    return (tail.adjugate() * from_head + head.adjugate() * from_tail) / spacing ** 2


def matter_color_current(topology: Cubical, spacing: float, links: ColorRotor, quark: Quark) -> GluonPlane:
    """Joining the quark at each edge's tail with the quark at its head carried across the link and
    reading that charge onto the gluon planes gives the quark colour current along every edge."""
    tail, head = topology.incidence[1, 0]                                     # Scalar+[E <- V], Scalar+[E <- V]
    return su3_charge_map((links >> (head * quark)).select[5] & (tail * quark)) / spacing


def yang_mills_kick(topology: Cubical, spacing: float, links: ColorRotor, coupling: jax.Array | float) -> GluonPlane:
    """Gathering the restoring pulls of every face back onto its four edges gives the chromoelectric
    acceleration, whose covariant divergence vanishes at every vertex."""
    around = topology.incidence[2, 1]                                         # [4] Scalar+[F <- E]
    out, on, back, home = around * links                                      # Even+[F], Even+[F], Even+[F], Even+[F]
    field = plaquette_force(out * on * back.reverse() * home.reverse())       # Bivector+[F]
    # A face pushes on the two edges at its origin as it is, and on the two opposite ones carried
    # back across the edge between.
    forces = (
        around[0].adjugate() * field + around[1].adjugate() * (out.reverse() >> field).select[2]
        - around[2].adjugate() * (home.reverse() >> field).select[2] - around[3].adjugate() * field
    )                                                                         # Bivector+[E]
    return -forces / (2.0 * coupling * spacing ** 3)


def maxwell_kick(topology: Cubical, spacing: float, potential: GluonPlane) -> GluonPlane:
    """Gathering the potential's circulation around every face back onto its edges gives the
    electric acceleration of a field without colour self-interaction."""
    return topology.d[1].adjugate() * (topology.d[1] * potential) / spacing ** 2


@cache
def compiled_covariant_gauss_solver(topology: Cubical, spacing: float, n_iterations: int):
    """The returned solver uses conjugate gradients to find a longitudinal chromoelectric field
    whose covariant divergence matches `rhs`."""

    @jax.jit
    def solve(links: ColorRotor, rhs: GluonPlane) -> GluonPlane:
        potential = conjugate_gradient(
            lambda phi: -covariant_divergence(topology, spacing, links, covariant_gradient(topology, spacing, links, phi)),
            rhs,
            lambda left, right: (left & right.dual()).sites.sum(),
            n_iterations,
        )
        return -covariant_gradient(topology, spacing, links, potential)

    return solve


@cache
def compiled_maxwell_stepper(topology: Cubical, spacing: float, step_dt: float, n_substeps: int):
    """The returned symplectic Störmer-Verlet stepper advances a non-interacting gluon field by
    `n_substeps` steps of size `step_dt`."""

    @jax.jit
    def advance(potential: GluonPlane, electric: GluonPlane) -> tuple[GluonPlane, GluonPlane]:
        electric = electric + 0.5 * step_dt * maxwell_kick(topology, spacing, potential)  # Bivector+[E]
        potential = potential - step_dt * electric                            # Bivector+[E]

        def body(_, carry):
            potential, electric = carry
            electric = electric + step_dt * maxwell_kick(topology, spacing, potential)    # Bivector+[E]
            potential = potential - step_dt * electric                        # Bivector+[E]
            return potential, electric

        potential, electric = jax.lax.fori_loop(0, n_substeps - 1, body, (potential, electric))
        electric = electric + 0.5 * step_dt * maxwell_kick(topology, spacing, potential)  # Bivector+[E]
        return potential, electric

    return advance


@cache
def compiled_yang_mills_stepper(topology: Cubical, spacing: float, step_dt: float, n_substeps: int):
    """The returned symplectic Störmer-Verlet stepper advances a self-interacting gluon field with
    a time-reversible Cayley link drift that preserves Gauss's law at every vertex."""

    @jax.jit
    def advance(
        links: ColorRotor,
        electric: GluonPlane,
        coupling: jax.Array | float,
    ) -> tuple[ColorRotor, GluonPlane]:
        half_step = -0.5 * coupling * spacing * step_dt
        electric = electric + 0.5 * step_dt * yang_mills_kick(topology, spacing, links, coupling)  # Bivector+[E]
        links = (electric * half_step).exp_cayley() * links                   # Even+[E]

        def body(_, carry):
            links, electric = carry
            electric = electric + step_dt * yang_mills_kick(topology, spacing, links, coupling)    # Bivector+[E]
            links = (electric * half_step).exp_cayley() * links               # Even+[E]
            return links, electric

        links, electric = jax.lax.fori_loop(0, n_substeps - 1, body, (links, electric))
        electric = electric + 0.5 * step_dt * yang_mills_kick(topology, spacing, links, coupling)  # Bivector+[E]
        return links, electric

    return advance


@cache
def compiled_coupled_qcd_stepper(topology: Cubical, spacing: float, mass: float, step_dt: float, n_substeps: int):
    """The returned symplectic Störmer-Verlet stepper advances coupled gluon and three-colour quark
    fields while preserving Gauss's law at every vertex."""
    mass_squared = mass ** 2

    def gauge_force(links: ColorRotor, quark: Quark, coupling: jax.Array | float) -> GluonPlane:
        return yang_mills_kick(topology, spacing, links, coupling) + coupling * matter_color_current(topology, spacing, links, quark)

    def quark_force(links: ColorRotor, quark: Quark) -> Quark:
        return covariant_laplacian(topology, spacing, links, quark) - mass_squared * quark

    @jax.jit
    def advance(
        links: ColorRotor,
        electric: GluonPlane,
        quark: Quark,
        quark_momentum: Quark,
        coupling: jax.Array | float,
    ) -> tuple[ColorRotor, GluonPlane, Quark, Quark]:
        half_step = -0.5 * coupling * spacing * step_dt
        electric = electric + 0.5 * step_dt * gauge_force(links, quark, coupling)   # Bivector+[E]
        quark_momentum = quark_momentum + 0.5 * step_dt * quark_force(links, quark)   # Antivector-[V]
        links = (electric * half_step).exp_cayley() * links                   # Even+[E]
        quark = quark + step_dt * quark_momentum                              # Antivector-[V]

        def body(_, carry):
            links, electric, quark, quark_momentum = carry
            electric = electric + step_dt * gauge_force(links, quark, coupling)   # Bivector+[E]
            quark_momentum = quark_momentum + step_dt * quark_force(links, quark)   # Antivector-[V]
            links = (electric * half_step).exp_cayley() * links               # Even+[E]
            quark = quark + step_dt * quark_momentum                          # Antivector-[V]
            return links, electric, quark, quark_momentum

        links, electric, quark, quark_momentum = jax.lax.fori_loop(
            0, n_substeps - 1, body, (links, electric, quark, quark_momentum),
        )
        electric = electric + 0.5 * step_dt * gauge_force(links, quark, coupling)   # Bivector+[E]
        quark_momentum = quark_momentum + 0.5 * step_dt * quark_force(links, quark)   # Antivector-[V]
        return links, electric, quark, quark_momentum

    return advance


def maxwell_evolution(
    initial_potential: GluonPlane,
    initial_electric: GluonPlane,
    topology: Cubical,
    spacing: float,
    step_dt: float,
    n_substeps: int,
    n_frames: int,
) -> Iterator[tuple[GluonPlane, GluonPlane]]:
    """This generator yields `n_frames` states `(potential, electric)` of non-interacting field
    evolution."""
    stepper = compiled_maxwell_stepper(topology, spacing, step_dt, n_substeps)
    potential, electric = initial_potential, initial_electric                 # Bivector+[E], Bivector+[E]
    for frame in range(n_frames):
        yield potential, electric
        if frame < n_frames - 1:
            potential, electric = stepper(potential, electric)


def yang_mills_evolution(
    initial_links: ColorRotor,
    initial_electric: GluonPlane,
    coupling: float,
    topology: Cubical,
    spacing: float,
    step_dt: float,
    n_substeps: int,
    n_frames: int,
) -> Iterator[tuple[ColorRotor, GluonPlane]]:
    """This generator yields `n_frames` states `(links, electric)` of self-interacting gluon field
    evolution."""
    stepper = compiled_yang_mills_stepper(topology, spacing, step_dt, n_substeps)
    coupling_scalar = jnp.float64(coupling)
    # Widen sparse initial blade support once to the full gauge-carry type without retyping.
    electric = initial_electric + 0.0 * yang_mills_kick(topology, spacing, initial_links, coupling_scalar)  # Bivector+[E]
    links = initial_links + 0.0 * ((0.0 * electric).exp_cayley() * initial_links)                          # Even+[E]
    for frame in range(n_frames):
        yield links, electric
        if frame < n_frames - 1:
            links, electric = stepper(links, electric, coupling_scalar)


def coupled_qcd_evolution(
    initial_links: ColorRotor,
    initial_electric: GluonPlane,
    initial_quark: Quark,
    initial_quark_momentum: Quark,
    coupling: float,
    mass: float,
    topology: Cubical,
    spacing: float,
    step_dt: float,
    n_substeps: int,
    n_frames: int,
) -> Iterator[tuple[ColorRotor, GluonPlane, Quark, Quark]]:
    """This generator yields `n_frames` states `(links, electric, quark, quark_momentum)` of coupled
    gluon and three-colour quark evolution."""
    stepper = compiled_coupled_qcd_stepper(topology, spacing, mass, step_dt, n_substeps)
    coupling_scalar = jnp.float64(coupling)
    electric = initial_electric + 0.0 * yang_mills_kick(topology, spacing, initial_links, coupling_scalar)  # Bivector+[E]
    links = initial_links + 0.0 * ((0.0 * electric).exp_cayley() * initial_links)                          # Even+[E]
    lap_zero = 0.0 * covariant_laplacian(topology, spacing, links, initial_quark)                          # Antivector-[V]
    quark, quark_momentum = initial_quark + lap_zero, initial_quark_momentum + lap_zero                    # Antivector-[V], Antivector-[V]
    for frame in range(n_frames):
        yield links, electric, quark, quark_momentum
        if frame < n_frames - 1:
            links, electric, quark, quark_momentum = stepper(links, electric, quark, quark_momentum, coupling_scalar)


def channel_energies(topology: Cubical, electric: GluonPlane, magnetic: GluonPlane, channels: ColorCharge) -> Scalar:
    """Each vertex sums the electric energy density on outgoing edges and the magnetic energy
    density on incident faces, projected onto each channel's pair of gluon planes."""
    tail, origin = topology.incidence[1, 0][0], topology.incidence[2, 0][0]   # Scalar+[E <- V], Scalar+[F <- V]
    return 0.5 * (
        tail.adjugate() * (electric & channels).squared().sum(axis=1)
        + origin.adjugate() * (magnetic & channels).squared().sum(axis=1)
    )


@cache
def compiled_maxwell_observables(topology: Cubical, spacing: float):
    """The returned diagnostic reads the `(rg, gb, rb)` channel energy densities, total field
    energy, and integrated `rb` energy of the non-interacting field."""
    cell = spacing ** topology.n_dim
    collision_channels = channel_planes[:3].dual()                            # [3, 2] Antibivector-

    @jax.jit
    def measure(potential: GluonPlane, electric: GluonPlane) -> tuple[Scalar, Scalar, Scalar]:
        magnetic = topology.d[1] * potential / spacing                        # Bivector+[F]
        energies = channel_energies(topology, electric, magnetic, collision_channels)   # [3] Scalar+[V]
        total_energy = 0.5 * cell * (electric.scalar_norm_squared().sites.sum() + magnetic.scalar_norm_squared().sites.sum())   # [] Scalar+
        return energies, total_energy, cell * energies[2].sites.sum()

    return measure


@cache
def compiled_yang_mills_observables(topology: Cubical, spacing: float):
    """The returned diagnostic reads the four gluon channel energy densities, total Hamiltonian
    energy, integrated `rb` energy, and Gauss-law residual."""
    cell = spacing ** topology.n_dim
    dual_channels = channel_planes.dual()                                     # [4, 2] Antibivector-

    @jax.jit
    def measure(
        links: ColorRotor,
        electric: GluonPlane,
        coupling: jax.Array | float,
    ) -> tuple[Scalar, Scalar, Scalar, Scalar]:
        loops = plaquettes(topology, links)                                   # Even+[F]
        # Colour-plane and direction Wilson pairing gives the real plaquette energy directly.
        wilson_pairing = (colour_planes & (loops >> colour_directions)).sum(axis=0)   # Scalar+[F]
        electric_energy = 0.5 * cell * electric.scalar_norm_squared().sites.sum()   # [] Scalar+
        magnetic_energy = ((3.0 - wilson_pairing) / ((coupling ** 2) * spacing)).sites.sum()   # [] Scalar+
        magnetic = plaquette_force(loops) / (2.0 * coupling * spacing ** 2)   # Bivector+[F]
        energies = channel_energies(topology, electric, magnetic, dual_channels)   # [4] Scalar+[V]
        gauss = covariant_divergence(topology, spacing, links, electric).scalar_norm_squared().batch().max().square_root()  # [] Scalar+
        return energies, electric_energy + magnetic_energy, cell * energies[2].sites.sum(), gauss

    return measure


@cache
def compiled_coupled_observables(topology: Cubical, spacing: float, mass: float):
    """The returned diagnostic reads quark colour densities, gluon channel energy densities, quark
    colour shares, Gauss-law residual, total energy, and quark energy."""
    cell = spacing ** topology.n_dim
    mass_squared = mass ** 2
    yang_mills_observables = compiled_yang_mills_observables(topology, spacing)

    @jax.jit
    def measure(
        links: ColorRotor,
        electric: GluonPlane,
        quark: Quark,
        quark_momentum: Quark,
        coupling: jax.Array | float,
    ) -> tuple[Scalar, Scalar, Scalar, Scalar, Scalar, Scalar]:
        energies, gauge_energy, _, _ = yang_mills_observables(links, electric, coupling)
        # Local gauge-covariant quark probability densities across all three colours (r, g, b).
        colour_densities = (colour_planes & quark).squared() + (phase_planes & quark).squared()   # [3] Scalar+[V]
        colour_totals = colour_densities.sites.sum()                          # [3] Scalar+
        colour_shares = colour_totals / colour_totals.sum(axis=0).clip(1e-12, 1e30)   # [3] Scalar+
        # Hamiltonian matter energy and discrete non-abelian Gauss's law residual.
        tail, head = topology.incidence[1, 0]                                 # Scalar+[E <- V], Scalar+[E <- V]
        covariant_steps = (links >> (head * quark)).select[5] - tail * quark  # Antivector-[E]
        hopping_energy = 0.5 * spacing * covariant_steps.scalar_norm_squared().sites.sum()   # [] Scalar+
        matter_energy = (
            0.5 * cell * (quark_momentum.scalar_norm_squared() + mass_squared * quark.scalar_norm_squared()).sites.sum()
            + hopping_energy
        )                                                                     # [] Scalar+
        gauss_field = covariant_divergence(topology, spacing, links, electric) - coupling * su3_charge_map(quark_momentum & quark)   # Bivector+[V]
        gauss = gauss_field.scalar_norm_squared().batch().max().square_root()  # [] Scalar+
        return colour_densities, energies, colour_shares, gauss, gauge_energy + matter_energy, matter_energy

    return measure
