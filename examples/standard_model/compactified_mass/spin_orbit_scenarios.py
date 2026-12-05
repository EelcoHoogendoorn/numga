"""This module defines the periodic cubical torus and mixed potential and mass well scenario for planar spin-orbit splitting."""

from __future__ import annotations

import numpy as np

from examples.standard_model.compactified_mass import planar
from numga import stack
from numga.chains import MultiChain
from numga.topology import Cubical

# Square periodic cubical torus of unit spacing and asymptotic electron mass.
n_sites, spacing = 16, 1.0
mass = 1.0
# Well depth, Gaussian width in lattice steps, and shares of the well carried by a dip in the mass.
depth, width = 0.6, 3.0
fractions = np.linspace(0.0, 1.0, 5)                                          # [n_fractions]
# Ground level and the two orbiting first-excited levels, each carrying `planar.n_copies` states.
n_levels = 3
n_states = n_levels * planar.n_copies


def round_well(cubical: Cubical) -> tuple[planar.SpacePoint, MultiChain]:
    """The returned pair holds centered vertex places (`SpacePoint-[V]`) and the round-well energy
    across vertices, edges, and faces (`MultiChain(Scalar+)`)."""
    middle = (np.asarray(cubical.shape) - 1) / 2.0 * spacing
    box_span = cubical.shape[0] * spacing
    positions = planar.smv.vector(cubical.coordinates * spacing - middle).dual().field()  # SpacePoint-[V]
    centres = planar.cell_centres(cubical, positions, box_span)
    well = MultiChain(*(
        planar.ctx.include_from_algebra(-depth * (-0.5 * (centre.antinorm() / width).squared()).exp())
        for centre in centres
    ))
    return positions, well


def main() -> None:
    import matplotlib.pyplot as plt

    from examples.standard_model.compactified_mass import planar_render
    from examples.util.animation import save_figure

    cubical = Cubical.torus((n_sites, n_sites))
    box_span = n_sites * spacing
    positions, well = round_well(cubical)
    masses = [well.map(lambda c, f=float(frac): mass + f * c) for frac in fractions]
    potentials = [well.map(lambda c, f=float(frac): (1.0 - f) * c) for frac in fractions]
    energies, electron_sets = planar.well_levels(cubical, spacing, masses, potentials, mass - depth, n_states)

    levels = energies[..., ::planar.n_copies]                                 # [n_fractions, n_levels] Scalar+
    alignments = stack([
        planar.orbit_spin_alignments(cubical, spacing, positions, box_span, electrons)
        for electrons in electron_sets
    ])                                                                        # [n_fractions, n_states] Scalar+
    level_alignments = alignments.reshape(len(fractions), n_levels, planar.n_copies).sum(axis=-1)
    ground, lower, upper = levels[:, 0], levels[:, 1], levels[:, 2]           # [n_fractions] Scalar+ each
    upper_with_spin = level_alignments[:, 2] > level_alignments[:, 1]         # [n_fractions]
    splittings = (2 * upper_with_spin - 1) * (upper - lower) / ((upper + lower) / 2 - ground)

    densities = planar.vertex_densities(cubical, electron_sets[0])            # [n_states] Scalar+[V]
    by_level = densities.reshape(n_levels, planar.n_copies).sum(axis=1)       # [n_levels] Scalar+[V]
    levels_fig = planar_render.densities_figure(cubical, positions, by_level)
    save_figure(levels_fig, "compactified_mass_spin_orbit_levels")
    plt.close(levels_fig)
    split_fig = planar_render.splittings_figure(fractions, splittings)
    save_figure(split_fig, "compactified_mass_spin_orbit")
    plt.close(split_fig)

    # checks
    # A pure potential well binds anti-aligned orbit lower, a pure mass well binds aligned orbit lower,
    # and equal shares cancel the splitting.
    assert splittings[0] > 0 and splittings[-1] < 0
    assert splittings[len(fractions) // 2].abs() < 1e-3


if __name__ == "__main__":
    main()
