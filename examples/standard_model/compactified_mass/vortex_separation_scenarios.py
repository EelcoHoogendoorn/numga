"""A vortex and an antivortex approach one another in a periodic square. A second field
with the same mass at every site keeps its direction fixed throughout.
"""

from __future__ import annotations

from collections.abc import Iterator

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
# Levels nearest zero energy, each carrying `planar.n_copies` real states.
n_levels = 5
n_states = n_levels * planar.n_copies
# Periodic image sum half-width for the vortex-antivortex angle field.
n_images = 3
# Separation sweep from half a period down to annihilation, clustered toward small separations.
n_separations = 25
separation_exponent = 1.5
separations = (n_sites * spacing / 2.0) * np.linspace(1.0, 0.0, n_separations) ** separation_exponent  # [n_separations]
frame_duration_ms = 40


# --- plumbing -------------------------------------------------------------------------
def vortex_pair(cubical: Cubical, separation: float) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """The returned pair holds per-grade mass magnitudes and vortex-antivortex turning angles
    (`[V]`, `[E]`, `[F]`) across vertices, edges, and faces of `cubical` at `separation`."""
    period = cubical.shape[0] * spacing
    middle = (period / 2.0 + spacing / 4.0) * (1.0 + 1j)
    centres = (middle - separation / 2.0, middle + separation / 2.0)
    shifts = period * np.arange(-n_images, n_images + 1)[:, None]             # [2 * n_images + 1, 1]
    sizes_per_grade, angles_per_grade = [], []
    for coords in planar.cell_centre_coordinates(cubical, spacing):
        places = coords[:, 0] + 1j * coords[:, 1]                             # [N[k]]
        first, second = (
            np.sinh(np.pi * (places - centre - shifts) / period).prod(axis=0)
            for centre in centres
        )
        angles = np.angle(first / second)                                     # [N[k]]
        steps = [
            (np.stack(((places - centre).real, (places - centre).imag)) + period / 2.0) % period - period / 2.0
            for centre in centres
        ]
        sizes = mass * np.prod([np.tanh(np.hypot(*step) / core_width) for step in steps], axis=0)
        sizes_per_grade.append(sizes)
        angles_per_grade.append(angles)
    return tuple(sizes_per_grade), tuple(angles_per_grade)


# --- math -----------------------------------------------------------------------------
def pair_masses(cubical: Cubical, separation: float) -> tuple[MultiChain, MultiChain]:
    """The graded internal mass vector fields (`MultiChain(MassVector+)`) for the unit-winding
    vortex-antivortex pair and its zero-winding magnitude control at `separation`."""
    sizes_per_grade, angles_per_grade = vortex_pair(cubical, separation)
    winding_grades, control_grades = [], []
    for sizes, angles in zip(sizes_per_grade, angles_per_grade):
        directions = (mv.sa * (-angles / 2.0)).exp() >> mv.s                  # [N[k]] MassVector+
        winding_grades.append((sizes * directions).field())                   # MassVector+[N[k]]
        control_grades.append((sizes * mv.s).cast(planar.MassVector).field())  # MassVector+[N[k]]
    return MultiChain(*winding_grades), MultiChain(*control_grades)


def lowest_mode_density(cubical: Cubical, energies: planar.Scalar, electrons: MultiChain) -> planar.Scalar:
    """The summed vertex probability density (`Scalar+[V]`) of the `planar.n_copies` electron states
    nearest zero energy forms a basis-invariant profile of the bound-mode subspace."""
    nearest = energies.abs().argsort()[:planar.n_copies]                      # [8]
    densities = planar.vertex_densities(cubical, electrons)                   # [...] Scalar+[V]
    return densities[nearest].sum(axis=0)                                     # Scalar+[V]


def separation_states(
    cubical: Cubical,
    sweep: np.ndarray,
    n_modes: int,
) -> Iterator[tuple[planar.MassVector, planar.Scalar, planar.Scalar, planar.Scalar]]:
    """Yields `(vertex_mass, bound_density, winding_energies, control_energies)` at each separation
    in `sweep` for the unit-winding pair and its zero-winding magnitude control."""
    for separation in sweep:
        winding_mass, control_mass = pair_masses(cubical, float(separation))
        energies, electron_sets = planar.winding_mass_levels(cubical, spacing, [winding_mass, control_mass], n_modes)
        winding_energies, control_energies = energies[0], energies[1]         # [n_modes] Scalar+, [n_modes] Scalar+
        bound_density = lowest_mode_density(cubical, winding_energies, electron_sets[0])  # Scalar+[V]
        yield winding_mass[0], bound_density, winding_energies, control_energies


# --- plumbing -------------------------------------------------------------------------
def main() -> None:
    import matplotlib.pyplot as plt

    from examples.standard_model.compactified_mass import vortex_separation_render
    from examples.util.animation import save_animation, save_figure

    cubical = Cubical.torus((n_sites, n_sites))
    positions = planar.smv.vector(cubical.coordinates.astype(float) * spacing).dual().field()  # SpacePoint-[V]
    winding_list, control_list = [], []

    def streamed_fields() -> Iterator[tuple[planar.MassVector, planar.Scalar]]:
        for vertex_mass, bound_density, winding_energies, control_energies in separation_states(
            cubical, separations, n_states
        ):
            winding_list.append(winding_energies)
            control_list.append(control_energies)
            yield vertex_mass, bound_density

    frames = vortex_separation_render.separation_frames(cubical, positions, mass, streamed_fields())
    save_animation(frames, "compactified_mass_vortex_separation_modes", frame_duration_ms)

    winding_energies = stack(winding_list)                                    # [n_separations, n_states] Scalar+
    control_energies = stack(control_list)                                    # [n_separations, n_states] Scalar+
    levels_fig = vortex_separation_render.levels_figure(separations, winding_energies, control_energies, mass)
    save_figure(levels_fig, "compactified_mass_vortex_separation_levels")
    plt.close(levels_fig)

    # Splitting table across the separation sweep.
    lowest_winding = winding_energies.abs().min(axis=-1) / mass               # [n_separations] Scalar+
    lowest_control = control_energies.abs().min(axis=-1) / mass               # [n_separations] Scalar+
    print(f"{'separation':>10}  {'winding=1 |E|/m':>16}  {'winding=0 |E|/m':>16}")
    for separation, split_val, ctrl_val in zip(separations, lowest_winding.to_array(), lowest_control.to_array()):
        print(f"{separation:10.3f}  {split_val:16.6f}  {ctrl_val:16.6f}")

    # Exponential overlap fit in the well-separated tunneling tail (`|E| / m < 0.1`, away from wrap-around).
    separated = (separations >= 8.0) & (separations <= 14.5)                  # [n_separations]
    log_split = np.log(lowest_winding.to_array()[separated])                  # [...]
    decay_slope, intercept = np.polyfit(separations[separated], log_split, 1)
    fit_r2 = 1.0 - np.sum((log_split - (decay_slope * separations[separated] + intercept)) ** 2) / np.sum(
        (log_split - log_split.mean()) ** 2
    )
    print(f"exponential overlap decay rate (8 <= d <= 14.5): {-decay_slope:.4f} (bulk mass = {mass:.4f}, R^2 = {fit_r2:.5f})")

    # checks
    # At half a period, all eight mid-gap modes sit near zero energy while the rest stay outside the gap.
    far_in_gap = winding_energies[0].abs() < mass / 2.0                       # [n_states]
    assert far_in_gap.sum() == planar.n_copies
    assert (winding_energies[0].abs()[far_in_gap] < 0.05 * mass).all()
    # Decreasing separation pushes the lowest bound level strictly upward into the zero-winding bulk edge.
    lowest_values = lowest_winding.to_array()                                 # [n_separations]
    assert np.all(np.diff(lowest_values) >= -1e-6)
    assert lowest_winding[-1] > 0.6
    # At zero separation, the cancelled pair matches the zero-winding control and its gap stays empty throughout.
    assert np.allclose(
        np.sort(winding_energies[-1].abs().to_array()),
        np.sort(control_energies[-1].abs().to_array()),
        atol=1e-10,
    )
    assert (lowest_control > 0.6).all()


if __name__ == "__main__":
    main()
