"""Colour charge in the strong force is modelled in a real six-dimensional algebra of three colours and
their phases.

Three colour directions `r, g, b`, each paired with a phase direction `u, v, w`, span a six-dimensional
space with fifteen rotation planes. A quark is modelled as an intrinsic antivector and an antiquark as a
vector, read against each other by `antiquark & quark`. Three quarks, one of each colour, combine as their
join `first & second & third`, which pairs with a three-quark volume. The rotations that leave that volume
unchanged turn in eight of the fifteen planes, and those eight planes carry the gluon field. A quark's
colour charge is its join with its own quarter turn in the phase plane, read on a gluon plane, and the pull
between two carriers of colour comes from applying each gluon plane to both carriers and summing over all
eight planes.
"""

from __future__ import annotations

import numpy as np

from numga import Algebra, NumpyContext, stack

# Three colours (r, g, b), each paired with a phase direction (u, v, w).
ga = Algebra("r+g+b+u+v+w+")
mv = NumpyContext(ga).multivector

Scalar = ga.gatype.scalar()                                                   # Scalar+
Antiquark = ga.gatype.vector()                                                # Vector+
Quark = ga.gatype.antivector()                                                # Antivector-
GluonPlane = ga.gatype.bivector()                                             # Bivector+
ColourCharge = ga.gatype.antibivector()                                       # Antibivector-
ColourRotor = ga.gatype.even()                                                # Even+

# The plane in which every colour turns into its phase, and the volume three quarks of different colours fill.
colour_phase = mv.ru + mv.gv + mv.bw                                          # [] Bivector+
baryon_volume = mv.rgb - mv.rvw - mv.ugw - mv.uvb                             # [] Trivector+
# The same volume a quarter turn on in the phase plane.
baryon_phase = baryon_volume * mv.rgbuvw                                      # [] Trivector+
# The reflection of the three phase directions, which takes a quark's charge to an antiquark's.
charge_conjugation = mv.uvw                                                   # [] Trivector+

antiquarks = stack((mv.r, mv.g, mv.b))                                        # [3] Vector+
phase_antiquarks = stack((mv.u, mv.v, mv.w))                                  # [3] Vector+
quarks = antiquarks.dual()                                                    # [3] Antivector-
phase_quarks = phase_antiquarks.dual()                                        # [3] Antivector-

# How a turn in each plane changes the three-quark volume, and that change paired with itself.
stabilizer = GluonPlane.commutator(baryon_volume)                             # [] Trivector+ <- Bivector+
obstruction = stabilizer.adjugate()(stabilizer.dual())                        # [] Antibivector- <- Bivector+

# The two gluon planes that turn no colour into another, and that commute with each other.
neutral_planes = stack((
    (mv.ru - mv.gv) / 2,
    (mv.ru + mv.gv - 2 * mv.bw) / (2 * np.sqrt(3)),
))                                                                            # [2] Bivector+
# The gluon planes that turn red into green, green into blue and blue into red, each with its partner a quarter
# turn on in the phase plane.
changing_planes = stack((
    stack((mv.rg + mv.uv, mv.rv + mv.gu)),
    stack((mv.gb + mv.vw, mv.gw + mv.bv)),
    stack((mv.br + mv.wu, mv.bu + mv.rw)),
)) / np.sqrt(2)                                                               # [3, 2] Bivector+


# --- math -----------------------------------------------------------------------------
def planes_by_change() -> tuple[Scalar, GluonPlane]:
    """The fifteen rotation planes are sorted by how much a turn in each changes the three-quark volume
    (`[...] Scalar+`, `[...] Bivector+`), putting the eight planes that leave it unchanged first."""
    return (GluonPlane & obstruction(GluonPlane)).eigh()


def colour_charges(quarks: Quark) -> ColourCharge:
    """Each quark's colour charge (`[...] Antibivector-`) is its join with its own quarter turn in the phase
    plane, read on a gluon plane by `plane & charge`."""
    return quarks & -colour_phase.commutator(quarks)


def gluon_charges() -> Scalar:
    """A turn in either neutral plane maps each colour-changing gluon plane to its partner scaled by that
    gluon's charge (`[3, 2] Scalar+`)."""
    return neutral_planes[None, :].commutator(changing_planes[:, :1]) & changing_planes[:, 1:].dual()


def charge_strengths(gluons: GluonPlane) -> tuple[Scalar, Scalar]:
    """Summing the squared commutator actions over the eight gluon planes gives the total colour charge of
    each quark (`[3] Scalar+`) and each gluon (`[8] Scalar+`)."""
    generators = gluons / np.sqrt(2)                                          # [8] Bivector+
    of_quarks = generators[:, None].commutator(quarks[None, :]).scalar_norm_squared().sum(axis=0)   # [3] Scalar+
    of_gluons = (
        generators[:, None].commutator(generators[None, :]).scalar_norm_squared().sum(axis=0)
        / generators.scalar_norm_squared()
    )                                                                         # [8] Scalar+
    return of_quarks, of_gluons


def exchange_factors(gluons: GluonPlane) -> Scalar:
    """Exchanging one gluon across a two-carrier colour map gives the binding pull (`[4] Scalar+`), negative
    for attraction and positive for repulsion, for a colour-neutral quark-antiquark pair, two quarks of
    different colours, a coloured quark-antiquark pair, and two quarks of the same colour."""
    generators = gluons / np.sqrt(2)                                          # [8] Bivector+
    # A quark with an antiquark is a map from quarks to quarks: every colour with its own, or red with green's.
    neutral_pair = (quarks * (antiquarks & Quark) + phase_quarks * (phase_antiquarks & Quark)).sum(axis=0)   # [] Antivector- <- Antivector-
    coloured_pair = quarks[0] * (antiquarks[1] & Quark) + phase_quarks[0] * (phase_antiquarks[1] & Quark)   # [] Antivector- <- Antivector-
    pairs = stack((neutral_pair, coloured_pair))                              # [2] Antivector- <- Antivector-
    pair_exchange = generators[:, None].commutator(pairs[None, :](generators[:, None].commutator(Quark))).sum(axis=0)   # [2] Antivector- <- Antivector-
    pair_factors = pair_exchange.scalar_product(pairs).contract() / pairs.scalar_norm_squared().contract()   # [2] Scalar+

    # Two quarks are a map from antiquarks to quarks: red and green swapped with a change of sign, or red twice.
    different = (
        quarks[0] * (Antiquark & quarks[1]) - quarks[1] * (Antiquark & quarks[0])
        - phase_quarks[0] * (Antiquark & phase_quarks[1]) + phase_quarks[1] * (Antiquark & phase_quarks[0])
    )                                                                         # [] Antivector- <- Vector+
    alike = quarks[0] * (Antiquark & quarks[0]) - phase_quarks[0] * (Antiquark & phase_quarks[0])   # [] Antivector- <- Vector+
    twos = stack((different, alike))                                          # [2] Antivector- <- Vector+
    two_exchange = generators[:, None].commutator(twos[None, :](generators[:, None].commutator(Antiquark))).sum(axis=0)   # [2] Antivector- <- Vector+
    two_factors = two_exchange.scalar_product(twos).contract() / twos.scalar_norm_squared().contract()   # [2] Scalar+
    return stack((pair_factors[0], two_factors[0], pair_factors[1], two_factors[1]))


def baryon_readings(first: Quark, second: Quark, third: Quark) -> Scalar:
    """Joining three quarks and pairing with the three-quark volume and its quarter-turn partner gives the two
    colour-neutral baryon readings (`[2, ...] Scalar+`)."""
    return stack((baryon_volume, baryon_phase)) & (first & second & third)


def loop_of_turns(first: GluonPlane, second: GluonPlane, angle: float) -> ColourRotor:
    """Applying turns by `angle` in two gluon planes and undoing them in the same order leaves a residual
    colour rotor (`[...] Even+`) that is the identity when the planes commute."""
    first_turn = (first * (angle / 2)).exp()                                  # [...] Even+
    second_turn = (second * (angle / 2)).exp()                                # [...] Even+
    return second_turn.reverse() * first_turn.reverse() * second_turn * first_turn
