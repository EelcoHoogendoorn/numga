"""A lepton as a fourth colour: invariant planes of four fermions and generation charge cancellation."""

import matplotlib.pyplot as plt
import numpy as np

from examples.standard_model.fourth_colour import core, render, scenarios


def test_fifteen_planes_leave_four_fermions_unchanged():
    changes, planes = core.planes_by_change()
    unified = planes[changes < scenarios.tolerance]
    unified_changes, gluons, leptoquarks, number_plane = core.planes_by_kind(unified, scenarios.tolerance)
    assert (len(unified), len(gluons), len(leptoquarks), len(number_plane)) == (15, 8, 6, 1)
    assert (core.quartet_stabilizer(core.turning_planes).scalar_norm_squared() < scenarios.tolerance).all()
    carried = core.b_minus_l.commutator(core.turning_planes[:, 0]) & core.turning_planes[:, 1].dual()
    assert ((carried - 4 / 3).abs() < scenarios.tolerance).all()
    plt.close(render.planes_figure(changes, unified_changes))


def test_a_generation_balances():
    left, right, electric = core.generation_charges(scenarios.weak_isospin)
    assert ((electric - np.array([[2 / 3, 2 / 3, 2 / 3, 0], [-1 / 3, -1 / 3, -1 / 3, -1]])).abs() < scenarios.tolerance).all()
    quark_sums, lepton_sums, missing_neutrino = core.generation_sums(
        scenarios.weak_isospin, scenarios.without_right_neutrino,
    )
    assert ((quark_sums + lepton_sums).abs() < scenarios.tolerance).all()
    assert (missing_neutrino + 1).abs() < scenarios.tolerance
    plt.close(render.balance_figure(quark_sums, lepton_sums, missing_neutrino))


def test_charges_of_fermions_and_planes_draw():
    changes, planes = core.planes_by_change()
    unified = planes[changes < scenarios.tolerance]
    fermion_strengths, plane_strengths = core.charge_strengths(unified)
    assert ((fermion_strengths - 15 / 8).abs() < scenarios.tolerance).all()
    assert ((plane_strengths - 4).abs() < scenarios.tolerance).all()
    fermion_charges = core.neutral_planes[None, :] & core.fermion_charges[:, None]
    antiparticle_charges = core.neutral_planes[None, :] & (core.charge_conjugation >> core.fermion_charges)[:, None]
    plane_charges, plane_numbers = core.plane_charges()
    assert ((plane_charges.squared().sum(axis=-1) - 1).abs() < 1e-8).all()
    plt.close(render.charges_figure(fermion_charges, antiparticle_charges, plane_charges, plane_numbers, 48))
