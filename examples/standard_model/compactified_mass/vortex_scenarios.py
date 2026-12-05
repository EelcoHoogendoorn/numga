"""This module defines the periodic cubical torus and vortex-antivortex pair in the planar electron's internal mass direction."""

from __future__ import annotations

import numpy as np

from examples.standard_model.compactified_mass import planar
from numga import stack
from numga.chains import MultiChain
from numga.topology import Cubical

mv = planar.mv

# Square periodic cubical torus of unit spacing, asymptotic mass, and vortex core width.
n_sites, spacing = 32, 1.0
mass = 0.5
core_width = 2.0
# Turns of the internal mass direction around the first vortex (and back around the second).
windings = np.array([0, 1, 2])                                                # [n_windings]
# Levels nearest zero energy, each carrying `planar.n_copies` states.
n_levels = 5
n_states = n_levels * planar.n_copies
# Periodic image sum half-width for the vortex-antivortex angle field.
n_images = 3


def vortex_pair(cubical: Cubical) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """The returned pair holds per-grade mass magnitudes and vortex-antivortex turning angles
    (`[V]`, `[E]`, `[F]`) across vertices, edges, and faces of `cubical`."""
    period = cubical.shape[0] * spacing
    middle = (period / 2.0 + spacing / 4.0) * (1.0 + 1j)
    centres = (middle - period / 4.0, middle + period / 4.0)
    shifts = period * np.arange(-n_images, n_images + 1)[:, None]             # [2 * n_images + 1, 1]
    sizes_per_grade, angles_per_grade = [], []
    for coords in planar.cell_centre_coordinates(cubical, spacing):
        places = coords[:, 0] + 1j * coords[:, 1]                             # [N[k]]
        first, second = (np.sinh(np.pi * (places - centre - shifts) / period).prod(axis=0) for centre in centres)
        angles = np.angle(first / second)                                     # [N[k]]
        steps = [
            (np.stack(((places - centre).real, (places - centre).imag)) + period / 2.0) % period - period / 2.0
            for centre in centres
        ]
        sizes = mass * np.prod([np.tanh(np.hypot(*step) / core_width) for step in steps], axis=0)
        sizes_per_grade.append(sizes)
        angles_per_grade.append(angles)
    return tuple(sizes_per_grade), tuple(angles_per_grade)


def winding_masses(cubical: Cubical) -> list[MultiChain]:
    """The graded internal mass vector fields (`list[MultiChain(MassVector+)]`) turn `s` in the
    internal plane `sa` for each winding in `windings`."""
    sizes_per_grade, angles_per_grade = vortex_pair(cubical)
    cases = []
    for winding in windings:
        grades = []
        for sizes, angles in zip(sizes_per_grade, angles_per_grade):
            directions = (mv.sa * (-winding * angles / 2.0)).exp() >> mv.s    # [N[k]] MassVector+
            grades.append((sizes * directions).field())                       # MassVector+[N[k]]
        cases.append(MultiChain(*grades))
    return cases


def main() -> None:
    import matplotlib.pyplot as plt

    from examples.standard_model.compactified_mass import planar_render
    from examples.util.animation import save_figure

    cubical = Cubical.torus((n_sites, n_sites))
    positions = planar.smv.vector(cubical.coordinates.astype(float) * spacing).dual().field()  # SpacePoint-[V]
    masses = winding_masses(cubical)
    energies, electron_sets = planar.winding_mass_levels(cubical, spacing, masses, n_states)
    in_gap = energies.abs() < mass / 2.0                                      # [n_windings, n_states]
    bound = stack([
        (in_gap[case] * planar.vertex_densities(cubical, electrons)).sum(axis=0)
        for case, electrons in enumerate(electron_sets)
    ])                                                                        # [n_windings] Scalar+[V]

    vertex_masses = stack([case[0] for case in masses])                       # [n_windings] MassVector+[V]
    masses_fig = planar_render.masses_figure(cubical, positions, vertex_masses, mass)
    save_figure(masses_fig, "compactified_mass_vortex_masses")
    plt.close(masses_fig)
    gap_fig = planar_render.gap_figure(windings, energies, mass)
    save_figure(gap_fig, "compactified_mass_vortex_levels")
    plt.close(gap_fig)
    bound_fig = planar_render.densities_figure(cubical, positions, bound)
    save_figure(bound_fig, "compactified_mass_vortex_bound")
    plt.close(bound_fig)

    # checks
    # Each turn of the winding holds one level's worth of states in the gap, and without winding the gap is empty.
    assert (in_gap.sum(axis=-1) == windings * planar.n_copies).all()
    assert (energies.abs()[in_gap] < 0.05 * mass).all()
    assert (energies.abs()[~in_gap] > 0.6 * mass).all()


if __name__ == "__main__":
    main()
