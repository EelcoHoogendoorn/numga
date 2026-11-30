"""A lepton behaves as a fourth colour in a real algebra of four fermion directions and their phases.

Three colours `r, g, b` and a lepton `l`, each paired with a phase direction `u, v, w, p`, span an
eight-dimensional space with twenty-eight rotation planes. A fermion is modelled as an intrinsic
antivector of that algebra, and four fermions, one of each kind, form their join, read by a
four-fermion volume. The rotations that leave that volume unchanged turn in fifteen of the planes.
The three-quark volume sorts those fifteen planes into the eight gluon planes, six planes that turn
a quark into a lepton, and one plane that turns no fermion into another and reads baryon number
less lepton number, equal to a third on each quark and minus one on the lepton because the four
charges on any invariant plane sum to zero.
"""

from __future__ import annotations

import numpy as np

from numga import Algebra, NumpyContext, concatenate, stack

# Three colours (r, g, b) and a lepton (l), each paired with a phase direction (u, v, w, p).
ga = Algebra("r+g+b+l+u+v+w+p+")
mv = NumpyContext(ga).multivector

Scalar = ga.gatype.scalar()                                                   # Scalar+
GaugePlane = ga.gatype.bivector()                                             # Bivector+

# The plane in which every fermion turns into its phase.
phase_plane = mv.ru + mv.gv + mv.bw + mv.lp                                   # [] Bivector+
# The volume four fermions of different kinds fill, and the same a quarter turn on in the phase plane.
quartet_volume = (
    mv.rgbl
    - mv.rgwp - mv.rvbp - mv.rvwl - mv.ugbp - mv.ugwl - mv.uvbl
    + mv.uvwp
)                                                                             # [] Quadvector+
quartet_volumes = stack((quartet_volume, -phase_plane.commutator(quartet_volume) / 4))   # [2] Quadvector+
# The volume three quarks of different colours fill.
baryon_volume = mv.rgb - mv.rvw - mv.ugw - mv.uvb                             # [] Trivector+

antifermions = stack((mv.r, mv.g, mv.b, mv.l))                                # [4] Vector+
fermions = antifermions.dual()                                                # [4] Antivector-
# A fermion's charge is its join with its own quarter turn in the phase plane, read on a plane by `plane & charge`.
fermion_charges = fermions & -phase_plane.commutator(fermions)                # [4] Antibivector-

# The plane that reads baryon number less lepton number.
b_minus_l = (mv.ru + mv.gv + mv.bw) / 3 - mv.lp                               # [] Bivector+
# The planes that turn a red, a green and a blue quark into the lepton, each with its partner a quarter turn on.
turning_planes = stack((
    stack((mv.rl + mv.up, mv.rp + mv.lu)),
    stack((mv.gl + mv.vp, mv.gp + mv.lv)),
    stack((mv.bl + mv.wp, mv.bp + mv.lw)),
)) / np.sqrt(2)                                                               # [3, 2] Bivector+

# The three planes that turn no fermion into another, on which every charge can be read at once.
neutral_planes = stack((
    (mv.ru - mv.gv) / 2,
    (mv.ru + mv.gv - 2 * mv.bw) / (2 * np.sqrt(3)),
    (mv.ru + mv.gv + mv.bw - 3 * mv.lp) / (2 * np.sqrt(6)),
))                                                                            # [3] Bivector+
# The planes that turn one colour into another, each with its partner a quarter turn on.
colour_planes = stack((
    stack((mv.rg + mv.uv, mv.rv + mv.gu)),
    stack((mv.gb + mv.vw, mv.gw + mv.bv)),
    stack((mv.br + mv.wu, mv.bu + mv.rw)),
)) / np.sqrt(2)                                                               # [3, 2] Bivector+
# The reflection of the four phase directions, which takes a fermion's charge to its antiparticle's.
charge_conjugation = mv.uvwp                                                  # [] Quadvector+

# How a turn in each plane changes the four-fermion volume, and that change paired with itself.
quartet_stabilizer = GaugePlane.commutator(quartet_volume)                    # [] Quadvector+ <- Bivector+
quartet_obstruction = quartet_stabilizer.adjugate()(quartet_stabilizer.dual())   # [] Antibivector- <- Bivector+


# --- math -----------------------------------------------------------------------------
def planes_by_change() -> tuple[Scalar, GaugePlane]:
    """Eigenvalues and eigenplanes of `quartet_obstruction` (`[...] Scalar+`, `[...] Bivector+`)
    sort the twenty-eight rotation planes by how much each changes the four-fermion volume, placing
    the fifteen invariant planes first at zero."""
    return (GaugePlane & quartet_obstruction(GaugePlane)).eigh()


def planes_by_kind(unified: GaugePlane, tolerance: float) -> tuple[Scalar, GaugePlane, GaugePlane, GaugePlane]:
    """Restricting the three-quark volume change to `unified` (`[...] Bivector+`) sorts the fifteen
    invariant planes (`[...] Scalar+`) into the eight gluon planes (`[8] Bivector+`), the six planes
    that turn a quark into a lepton (`[6] Bivector+`), and the plane reading baryon less lepton
    number (`[1] Bivector+`)."""
    within_unified = (unified * (GaugePlane & unified.dual())).sum(axis=0)    # [] Bivector+ <- Bivector+
    baryon_change = GaugePlane.commutator(baryon_volume)(within_unified)      # [] Trivector+ <- Bivector+
    baryon_obstruction = baryon_change.adjugate()(baryon_change.dual())       # [] Antibivector- <- Bivector+
    # Planes outside the fifteen keep their larger change (8 or 32), so the fifteen sort into 0, 2, and 3.
    changes, planes = (GaugePlane & (baryon_obstruction + quartet_obstruction)(GaugePlane)).eigh()
    return (
        changes[changes < 5], planes[changes < tolerance],
        planes[(changes > 1) & (changes < 2.5)], planes[(changes > 2.5) & (changes < 5)],
    )


def generation_charges(weak_isospin: np.ndarray) -> tuple[Scalar, Scalar, Scalar]:
    """Left-handed hypercharge, right-handed hypercharge, and electric charge (`[2, 4] Scalar+`
    for each) follow from `weak_isospin` (`[2]`) and baryon less lepton number across the three
    quark colours and the lepton."""
    baryon_less_lepton = b_minus_l & fermion_charges                          # [4] Scalar+
    left = 0 * weak_isospin[:, None] + baryon_less_lepton[None, :] / 2        # [2, 4] Scalar+
    right = weak_isospin[:, None] + baryon_less_lepton[None, :] / 2           # [2, 4] Scalar+
    return left, right, weak_isospin[:, None] + left


def generation_sums(weak_isospin: np.ndarray, without_right_neutrino: np.ndarray) -> tuple[Scalar, Scalar, Scalar]:
    """Four anomaly sums over one generation split into the quark share and the lepton share
    (`[4] Scalar+` each), alongside the cubic baryon-less-lepton sum with the right-handed neutrino
    omitted (`[] Scalar+`)."""
    baryon_less_lepton = b_minus_l & fermion_charges                          # [4] Scalar+
    left, right, electric = generation_charges(weak_isospin)

    def shares(kinds: slice) -> Scalar:
        return stack((
            baryon_less_lepton[kinds].sum(axis=0),
            electric[:, kinds].sum(axis=(0, 1)),
            (left[0, kinds] / 2).sum(axis=0),
            (left[:, kinds] ** 3 - right[:, kinds] ** 3).sum(axis=(0, 1)),
        ))

    cubes = (0 * weak_isospin[:, None] + baryon_less_lepton[None, :]) ** 3    # [2, 4] Scalar+
    return shares(slice(0, 3)), shares(slice(3, 4)), (cubes - without_right_neutrino * cubes).sum(axis=(0, 1))


def plane_charges() -> tuple[Scalar, Scalar]:
    """Commutators with the three neutral planes give the charges (`[..., 3] Scalar+`) and baryon
    less lepton number (`[...] Scalar+`) of the twelve planes that turn one fermion into another."""
    pairs = concatenate((colour_planes, turning_planes), axis=0)              # [6, 2] Bivector+
    # A turn in a neutral plane takes each plane to its partner, scaled by that plane's charge.
    neutral_readings = neutral_planes[None, :].commutator(pairs[:, :1]) & pairs[:, 1:].dual()   # [6, 3] Scalar+
    number = b_minus_l.commutator(pairs[:, 0]) & pairs[:, 1].dual()           # [6] Scalar+
    return concatenate((neutral_readings, -neutral_readings), axis=0), concatenate((number, -number), axis=0)


def charge_strengths(planes: GaugePlane) -> tuple[Scalar, Scalar]:
    """Summing the repeated commutator across `planes` (`[...] Bivector+`) gives the quadratic
    charge strength on each fermion (`[4] Scalar+`) and on each plane (`[...] Scalar+`)."""
    generators = planes / np.sqrt(2)                                          # [...] Bivector+
    fermion_action = -generators[:, None].commutator(generators[:, None].commutator(fermions[None, :])).sum(axis=0)   # [4] Antivector-
    fermion_strengths = (fermions.dual() & fermion_action) / (fermions.dual() & fermions)   # [4] Scalar+
    plane_action = -generators[:, None].commutator(generators[:, None].commutator(generators[None, :])).sum(axis=0)   # [...] Bivector+
    return fermion_strengths, (plane_action & generators.dual()) / (generators & generators.dual())
