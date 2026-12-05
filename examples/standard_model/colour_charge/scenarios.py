"""Scenario settings and entry point generate the three colour-charge figures for the rotation planes that
leave three quarks unchanged, the charges of quarks, antiquarks, and gluons on the two neutral planes, and
the single-gluon binding pulls between two carriers of colour."""

from __future__ import annotations

import numpy as np

from examples.standard_model.colour_charge import core
from numga import stack

# Below this a plane's change of the three-quark volume counts as none.
tolerance = 1e-10
# The angles of a turn of colour in two gluon planes at once, used to show what such a turn leaves unchanged.
turn_angles = np.array([0.7, 0.42])


def main() -> None:
    from examples.standard_model.colour_charge import render
    from examples.util.animation import save_figure

    changes, planes = core.planes_by_change()                                 # [...] Scalar+, [...] Bivector+
    gluons = planes[changes < tolerance]                                      # [8] Bivector+
    save_figure(render.planes_figure(changes), "colour_charge_gluon_planes")

    quark_charges = core.neutral_planes[None, :] & core.colour_charges(core.quarks)[:, None]   # [3, 2] Scalar+
    antiquark_charges = core.neutral_planes[None, :] & (core.charge_conjugation >> core.colour_charges(core.quarks))[:, None]   # [3, 2] Scalar+
    gluon_charges = core.gluon_charges()                                      # [3, 2] Scalar+
    save_figure(render.charges_figure(quark_charges, antiquark_charges, gluon_charges), "colour_charge_charges")

    of_quarks, of_gluons = core.charge_strengths(gluons)                      # [3] Scalar+, [8] Scalar+
    factors = core.exchange_factors(gluons)                                   # [4] Scalar+
    save_figure(render.binding_figure(of_quarks[0], of_gluons[0], factors), "colour_charge_binding")

    # checks
    # Eight of the fifteen planes leave the three-quark volume unchanged.
    assert len(gluons) == 8
    # A gluon that turns one colour into another carries the first colour's charge less the second's.
    next_colour = stack((quark_charges[1], quark_charges[2], quark_charges[0]))   # [3, 2] Scalar+
    assert ((gluon_charges - (quark_charges - next_colour)).abs() < tolerance).all()
    # Two turns in planes that do not commute, done and undone in turn, leave a turn over, and that turn too leaves
    # three quarks unchanged.
    loop = core.loop_of_turns(core.changing_planes[0, 0], core.changing_planes[1, 0], turn_angles[0])   # [] Even+
    assert (loop - 1).scalar_norm_squared() > 1e-4
    assert ((loop >> core.baryon_volume) - core.baryon_volume).scalar_norm_squared() < tolerance
    # Reflecting the phase directions in a charge and in the plane that reads it changes nothing; reflecting the
    # charge alone turns a quark's reading into an antiquark's.
    charge = core.colour_charges(core.quarks)[0]                              # [] Antibivector-
    reading = core.colour_phase & charge                                      # [] Scalar+
    both = (core.charge_conjugation >> core.colour_phase) & (core.charge_conjugation >> charge)   # [] Scalar+
    alone = core.colour_phase & (core.charge_conjugation >> charge)           # [] Scalar+
    assert (both - reading).abs() < tolerance and (alone + reading).abs() < tolerance
    # A quark and an antiquark with no colour between them attract twice as strongly as two quarks of different colours.
    assert ((factors - np.array([-4 / 3, -2 / 3, 1 / 6, 1 / 3])).abs() < 1e-8).all()


if __name__ == "__main__":
    main()
