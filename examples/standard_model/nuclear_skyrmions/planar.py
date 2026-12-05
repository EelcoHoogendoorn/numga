"""Two nucleons in the plane modelled as knots in a field of internal planes on a periodic cubical torus.

The pion field is modelled as a unit bivector of a three-dimensional internal space at every vertex of a
periodic cubical torus (`Cubical.torus`), approaching the vacuum plane far from any nucleon. Its static
energy sums the squared step `cubical.d[0] * pion` along each edge, the squared plane swept by two
opposing-edge means across each face, and the field's departure from the vacuum at each vertex. At a face's
four corners (`cubical.incidence[2, 0]`) the field spans a patch of the sphere of internal planes, and those
patches sum over the torus to an integer winding number that no continuous change alters, with winding one
representing a nucleon. The quartic Skyrme term stabilizes each knot against shrinking through the torus and
contributes to the field's inertia, so each vertex's turning inertia depends on incident edge steps through
`cubical.incidence[1, 0]`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import jax
import numpy as np

from examples.util.integrators import evolve_adjoint_lie_midpoint
from numga import Algebra
from numga.backend.jax import JaxContext, derivative
from numga.extensor import Extensor
from numga.topology import Cubical

jax.config.update("jax_enable_x64", True)

# The plane, and the internal space whose planes the pion field takes.
space, internal = Algebra("x+y+"), Algebra("a+d+e+")
ga = space * internal
mv = JaxContext(ga, execution="sparse").multivector
Scalar = ga.gatype.scalar()                                                   # Scalar+
Pion = ga.gatype.bivector().derive.within(internal)                           # Bivector+
Rate = Pion                                                                   # Bivector+
Momentum = Rate.derive.dual                                                   # Antibivector-

# The plane the field takes far from every nucleon.
vacuum = mv.ad                                                                # [] Pion+

State = tuple[Extensor, Extensor]


# --- math -----------------------------------------------------------------------------
def windings(cubical: Cubical, pion: Pion) -> Scalar:
    """The winding in each face (`[...] Scalar+[F]`), measuring the share of the sphere of internal planes
    covered by the field at the face's four corners."""
    origin, up, across, far = (corner * pion for corner in cubical.incidence[2, 0])
    # One plus the quotient of two planes is the rotor that carries one to the other the short way. Round a face
    # the four carry its first plane back to itself, turned in itself by twice the part of the sphere they went round.
    loop = (
        (1 + origin * up.inverse())
        * (1 + up * far.inverse())
        * (1 + far * across.inverse())
        * (1 + across * origin.inverse())
    )
    return origin.reverse().scalar_product(2 * loop.normalized().log()) / (4 * np.pi)


def potential_energy(cubical: Cubical, spacing: float, pion_mass: float, pion: Pion) -> Scalar:
    """The static field energy (`[...] Scalar+`) summing edge steps, planes swept across faces, and
    departure from the vacuum at vertices."""
    steps = (cubical.d[0] * pion) / spacing                                   # [...] Pion+[E]
    out, on, back, home = (edge * steps for edge in cubical.incidence[2, 1])
    # A face's step along each axis is the mean of its two opposite edges along that axis.
    across_x = (out + back) / 2                                               # [...] Pion+[F]
    across_y = (home + on) / 2                                                # [...] Pion+[F]
    swept = across_x.commutator(across_y)                                     # [...] Pion+[F]
    departure = 1 - vacuum.reverse().scalar_product(pion)                     # [...] Scalar+[V]
    return (
        steps.scalar_norm_squared().sites.sum()
        + swept.scalar_norm_squared().sites.sum()
        + 2 * pion_mass ** 2 * departure.sites.sum()
    ) * spacing ** 2


def inertias(cubical: Cubical, spacing: float, pion: Pion) -> Extensor:
    """The momentum of each vertex's rate of turning (`[...] (Momentum- <- Rate+)[V]`)."""
    steps = (cubical.d[0] * pion) / spacing                                   # [...] Pion+[E]
    tail, head = cubical.incidence[1, 0]                                      # Scalar+[E <- V], Scalar+[E <- V]
    # A rate moves the field by its commutator with it, and that motion sweeps a plane with each incident edge step.
    at_tail = tail * pion                                                     # [...] Pion+[E]
    at_head = head * pion                                                     # [...] Pion+[E]
    swept_tail = steps.commutator(at_tail.commutator(Rate))                   # [...] (Pion+ <- Rate+)[E]
    swept_head = steps.commutator(at_head.commutator(Rate))                   # [...] (Pion+ <- Rate+)[E]
    swept = (
        tail.adjugate() * at_tail.commutator(steps.commutator(swept_tail)).dual()
        + head.adjugate() * at_head.commutator(steps.commutator(swept_head)).dual()
    ) / 2                                                                     # [...] (Momentum- <- Rate+)[V]
    return 2 * spacing ** 2 * (Rate.dual() + swept)


def state_rates(cubical: Cubical, spacing: float, pion_mass: float) -> Callable[[Pion, Momentum], tuple[Rate, Momentum]]:
    """The turning rate and momentum rate (`[...] Rate+[V], [...] Momentum-[V]`) as a function of
    the unit pion field and its conjugate momentum."""
    def rates(pion: Pion, momentum: Momentum) -> tuple[Rate, Momentum]:
        inertia = inertias(cubical, spacing, pion)                            # [...] (Momentum- <- Rate+)[V]
        rate = inertia.batch().solve(momentum.batch()).field()                # [...] Rate+[V]

        def lagrangian(turn: Rate) -> Scalar:
            turned = (turn / 2).exp() >> pion                                 # [...] Pion+[V]
            kinetic = ((inertias(cubical, spacing, turned)(rate) & rate) / 2).sites.sum()   # [...] Scalar+
            return kinetic - potential_energy(cubical, spacing, pion_mass, turned)

        # The torque on each vertex is the change of the Lagrangian for each turn of that vertex at a fixed rate.
        torque = derivative(lagrangian)(rate * 0).adjugate()(mv.scalar().dual())   # [...] Momentum-[V]
        # A rate carries the momentum round with the field, as it carries the field.
        return rate, torque + rate.commutator(momentum)
    return rates


def energies(cubical: Cubical, spacing: float, pion_mass: float, state: State) -> Scalar:
    """The total energy of each case (`[...] Scalar+`)."""
    pion, momentum = state
    rate = inertias(cubical, spacing, pion).batch().solve(momentum.batch()).field()   # [...] Rate+[V]
    kinetic = ((momentum & rate) / 2).sites.sum()                             # [...] Scalar+
    return kinetic + potential_energy(cubical, spacing, pion_mass, pion)


def field_states(
    cubical: Cubical,
    spacing: float,
    pion_mass: float,
    initial: State,
    step: float,
    n_substeps: int,
    n_frames: int,
) -> Iterator[State]:
    """The field and its momentum (`([...] Pion+[V], [...] Momentum-[V])`) at each of `n_frames`
    moments, `n_substeps` symplectic adjoint Lie-midpoint steps of `step` apart."""
    rates = state_rates(cubical, spacing, pion_mass)
    yield from evolve_adjoint_lie_midpoint(initial[0], initial[1], rates, step, n_substeps, n_frames)
