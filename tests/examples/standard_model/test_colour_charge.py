"""Colour charge in the strong force: the eight gluon planes, the charges on the two neutral planes, and the
single-gluon binding pulls between two carriers."""

import matplotlib.pyplot as plt
import numpy as np

from examples.standard_model.colour_charge import core, render, scenarios
from numga import stack


def test_eight_planes_leave_three_quarks_unchanged():
    changes, planes = core.planes_by_change()
    gluons = planes[changes < scenarios.tolerance]
    assert len(gluons) == 8
    assert (gluons.commutator(core.colour_phase).scalar_norm_squared() < scenarios.tolerance).all()
    turn = ((scenarios.turn_angles * gluons[[2, 5]]).sum(axis=0) / 2).exp()
    turned = (turn >> core.quarks).cast(core.Quark)
    before = core.baryon_readings(*core.quarks)
    after = core.baryon_readings(*turned)
    assert ((after - before).abs() < scenarios.tolerance).all()
    plt.close(render.planes_figure(changes))


def test_a_gluon_carries_one_colour_less_another():
    quark_charges = core.neutral_planes[None, :] & core.colour_charges(core.quarks)[:, None]
    antiquark_charges = core.neutral_planes[None, :] & (core.charge_conjugation >> core.colour_charges(core.quarks))[:, None]
    gluon_charges = core.gluon_charges()
    next_colour = stack((quark_charges[1], quark_charges[2], quark_charges[0]))
    assert ((gluon_charges - (quark_charges - next_colour)).abs() < scenarios.tolerance).all()
    assert ((quark_charges + antiquark_charges).abs() < scenarios.tolerance).all()
    plt.close(render.charges_figure(quark_charges, antiquark_charges, gluon_charges))


def test_the_pull_between_two_carriers_of_colour():
    changes, planes = core.planes_by_change()
    gluons = planes[changes < scenarios.tolerance]
    of_quarks, of_gluons = core.charge_strengths(gluons)
    factors = core.exchange_factors(gluons)
    assert ((of_quarks - 4 / 3).abs() < 1e-8).all() and ((of_gluons - 3).abs() < 1e-8).all()
    assert ((factors - np.array([-4 / 3, -2 / 3, 1 / 6, 1 / 3])).abs() < 1e-8).all()
    plt.close(render.binding_figure(of_quarks[0], of_gluons[0], factors))
