"""This module tests the Morse binding-well check for the three-dimensional hydrogen molecule."""

from __future__ import annotations

import numpy as np

from examples.standard_model.hydrogen_molecule import core, scenarios


def test_morse_binding_well_requires_negative_interior_minimum():
    """The binding-well check accepts a bonding curve below the antibonding curve with a strictly
    negative interior minimum, and rejects ordered repulsive curves, positive-only wells, endpoint
    minima, and curves that cross above the antibonding branch."""
    separations = np.array([3.1, 4.1, 5.2, 6.2, 7.2])                         # [5]
    antibonding = core.mv.scalar() * np.array([0.30, 0.22, 0.18, 0.16, 0.15]) # [5] Scalar+

    # Bound covalent curve with a strictly negative interior minimum below both endpoints.
    bound_bonding = core.mv.scalar() * np.array([0.08, 0.02, -0.005, -0.004, -0.001])   # [5] Scalar+
    r_eq, min_energy, is_bound = scenarios.binding_well(separations, bound_bonding, antibonding)
    assert is_bound
    assert r_eq == 5.2
    assert min_energy < 0

    # Ordered purely repulsive unbound curves (`bonding < antibonding` everywhere, nonnegative).
    repulsive_bonding = core.mv.scalar() * np.array([0.20, 0.14, 0.09, 0.05, 0.02])     # [5] Scalar+
    assert (repulsive_bonding < antibonding).all()
    assert not scenarios.binding_well(separations, repulsive_bonding, antibonding)[2]

    # Ordered positive curve with an interior minimum that stays above two separated atoms.
    positive_well = core.mv.scalar() * np.array([0.12, 0.05, 0.01, 0.03, 0.06])         # [5] Scalar+
    assert (positive_well < antibonding).all()
    assert not scenarios.binding_well(separations, positive_well, antibonding)[2]

    # Negative curves whose minimum sits on a boundary endpoint or ties an endpoint.
    left_endpoint = core.mv.scalar() * np.array([-0.05, -0.03, -0.02, -0.01, 0.01])     # [5] Scalar+
    right_endpoint = core.mv.scalar() * np.array([0.04, 0.01, -0.01, -0.03, -0.05])     # [5] Scalar+
    tied_endpoint = core.mv.scalar() * np.array([0.04, -0.05, -0.02, -0.03, -0.05])     # [5] Scalar+
    for curve in (left_endpoint, right_endpoint, tied_endpoint):
        assert (curve < antibonding).all()
        assert not scenarios.binding_well(separations, curve, antibonding)[2]

    # Negative interior minimum that rises above the antibonding curve at one separation.
    crossing_antibonding = core.mv.scalar() * np.array([0.05, 0.22, 0.18, 0.16, 0.15])  # [5] Scalar+
    assert not scenarios.binding_well(separations, bound_bonding, crossing_antibonding)[2]

    # The curves remain ordered here, but both channels dip below the dissociation threshold.
    second_well = core.mv.scalar() * np.array([0.30, 0.22, -0.003, 0.16, 0.15])  # [5] Scalar+
    assert (bound_bonding < second_well).all()
    assert not scenarios.binding_well(separations, bound_bonding, second_well)[2]
