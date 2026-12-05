"""Scenario parameters and the entry point draw three figures for a lepton as a fourth colour,
showing the rotation planes sorted by invariant volume, the generation anomaly balance between
quarks and leptons, and the three-dimensional charge geometry of the fermions and gauge planes."""

from __future__ import annotations

import numpy as np

from examples.standard_model.fourth_colour import core

# Below this threshold a plane's change of a volume counts as zero.
tolerance = 1e-10
# Weak isospin of the upper and lower members of each fermion doublet.
weak_isospin = np.array([0.5, -0.5])
# Mask keeping every right-handed fermion except the right-handed neutrino.
without_right_neutrino = np.array([[1, 1, 1, 0], [1, 1, 1, 1]])
# Turn angle in the plane that rotates a red quark into the lepton.
turn_angle = 0.7
# Pixels along each side of one view in the charge polytope figure.
charges_px = 320


def main() -> None:
    from examples.standard_model.fourth_colour import render
    from examples.util.animation import save_figure

    changes, planes = core.planes_by_change()                                 # [...] Scalar+, [...] Bivector+
    unified = planes[changes < tolerance]                                     # [...] Bivector+
    unified_changes, gluons, leptoquarks, number_plane = core.planes_by_kind(unified, tolerance)
    save_figure(render.planes_figure(changes, unified_changes), "fourth_colour_planes")

    left, right, electric = core.generation_charges(weak_isospin)             # [2, 4] Scalar+, [2, 4] Scalar+, [2, 4] Scalar+
    quark_sums, lepton_sums, missing_neutrino = core.generation_sums(weak_isospin, without_right_neutrino)
    save_figure(render.balance_figure(quark_sums, lepton_sums, missing_neutrino), "fourth_colour_balance")

    fermion_charges = core.neutral_planes[None, :] & core.fermion_charges[:, None]   # [4, 3] Scalar+
    antiparticle_charges = core.neutral_planes[None, :] & (core.charge_conjugation >> core.fermion_charges)[:, None]
    plane_charges, plane_numbers = core.plane_charges()                       # [..., 3] Scalar+, [...] Scalar+
    save_figure(
        render.charges_figure(fermion_charges, antiparticle_charges, plane_charges, plane_numbers, charges_px),
        "fourth_colour_charges",
    )
    gluon_strengths = core.charge_strengths(gluons)                           # [4] Scalar+, [8] Scalar+
    unified_strengths = core.charge_strengths(unified)                        # [4] Scalar+, [...] Scalar+

    # checks
    # Quadratic charge strengths under the eight gluons (4/3 on quarks, 0 on lepton, 3 on gluons)
    # and under all fifteen unified planes (15/8 on fermions, 4 on planes).
    assert ((gluon_strengths[0][:3] - 4 / 3).abs() < tolerance).all() and gluon_strengths[0][3].abs() < tolerance
    assert ((gluon_strengths[1] - 3).abs() < tolerance).all()
    assert ((unified_strengths[0] - 15 / 8).abs() < tolerance).all() and ((unified_strengths[1] - 4).abs() < tolerance).all()
    # The twelve plane charges sit at unit radius, six of them with zero baryon less lepton number.
    assert ((plane_charges.squared().sum(axis=-1) - 1).abs() < 1e-8).all()
    assert int((plane_numbers.abs() < tolerance).sum()) == 6
    # Fifteen planes preserve four fermions: eight gluons, six quark-lepton planes, and baryon less lepton number.
    assert (len(unified), len(gluons), len(leptoquarks), len(number_plane)) == (15, 8, 6, 1)
    # Quark electric charges are 2/3 and -1/3, and lepton electric charges are 0 and -1.
    assert ((electric - np.array([[2 / 3, 2 / 3, 2 / 3, 0], [-1 / 3, -1 / 3, -1 / 3, -1]])).abs() < tolerance).all()
    # Quark and lepton shares cancel in every sum, and omitting the right-handed neutrino leaves -1.
    assert ((quark_sums + lepton_sums).abs() < tolerance).all() and (missing_neutrino + 1).abs() < tolerance


if __name__ == "__main__":
    main()
