"""This module defines the periodic cubical torus, electron mass, magnetic flux quanta, and entry point for planar Landau levels."""

from __future__ import annotations

import numpy as np

from examples.standard_model.compactified_mass import planar
from numga.topology import Cubical

# Square periodic cubical torus of unit spacing, electron mass, and magnetic flux quanta through the torus.
n_sites, spacing = 32, 1.0
mass = 0.1
n_flux = 2
# Copies per physical Landau level and number of Landau levels shown.
n_copies = planar.n_copies
n_shown_levels = 4


def main() -> None:
    import matplotlib.pyplot as plt

    from examples.standard_model.compactified_mass import planar_render
    from examples.util.animation import save_figure

    cubical = Cubical.torus((n_sites, n_sites))
    positions = planar.smv.vector(cubical.coordinates.astype(float) * spacing).dual().field()  # SpacePoint-[V]
    angles = planar.landau_link_angles(cubical, n_flux)                       # SpaceScalar+[E]
    links_fig = planar_render.links_figure(cubical, positions, spacing, angles)
    save_figure(links_fig, "compactified_mass_landau_links")
    plt.close(links_fig)

    # The lowest level holds one state per flux quantum and copy, and each higher level twice as many.
    lowest = n_flux * n_copies
    n_states = lowest * (2 * n_shown_levels - 1)
    eigenvalues = planar.landau_levels(cubical, spacing, n_flux, n_states)    # [n_states] Scalar+
    energies = (mass ** 2 + eigenvalues).square_root()                        # [n_states] Scalar+
    field = 2 * np.pi * n_flux / (n_sites * spacing) ** 2
    levels_fig = planar_render.levels_figure(energies, mass, field)
    save_figure(levels_fig, "compactified_mass_landau_levels")
    plt.close(levels_fig)

    # checks
    # The lowest level sits at the rest energy and holds half as many states as the level above it.
    assert ((energies[:lowest] - mass).abs() < 1e-2 * mass).all()
    assert (energies[lowest] - energies[lowest - 1]) > 10 * (energies[lowest - 1] - energies[0])
    assert (energies[3 * lowest] - energies[3 * lowest - 1]) > 4 * (energies[3 * lowest - 1] - energies[lowest])


if __name__ == "__main__":
    main()
