"""Loaded transparent plates seen between polarizers: a disk squeezed across its diameter, a disk pressed at three
points, a plate with a hole pulled along its length, and a box of beads pressed by a lid, in one wavelength and in white
light, as the load rises and as the polariscope turns."""

from __future__ import annotations

from collections.abc import Iterator

import jax.numpy as jnp
import numpy as np

from numga import concatenate, stack
from examples.optics.photoelasticity import core, gpu, pile


# Disk radius and plate thickness in mm, stress-optic coefficient of polycarbonate in inverse MPa.
disk_radius = 20.0
thickness = 6.0
stress_optic = 7e-5
# Hole radius and half-width of the plate's square window in mm, and the remote tension in MPa.
hole_radius = 10.0
hole_extent = 30.0
far_tension = 1.5
# Pixels per side of a picture, and samples per pixel side averaged into each pixel.
n_pixels = 300
supersample = 2
# Half-width of the window around a disk, in disk radii.
disk_margin = 1.06
# Visible wavelengths in nm, and the one wavelength of monochromatic views.
wavelengths = np.arange(400, 701, 10)
monochrome = np.array([550])
# Peak loads, force per mm of thickness in N/mm, and the angles of the rim points they press on.
squeeze_load = 80.0
squeeze_angles = np.array([np.pi / 2, -np.pi / 2])
triple_load = 60.0
triple_angles = np.pi / 2 + np.array([0, 2 * np.pi / 3, 4 * np.pi / 3])
# Angles of the crossed linear polariscopes, from the plate's x direction.
polarizer_angles = np.deg2rad([0, 22.5])
# Loading runs as a smooth ramp over this many frames; the turning polariscope sweeps a quarter turn.
n_load_frames = 125
n_turn_frames = 100
duration_ms = 40
n_colors = 256
# A box of rubbery beads: the smallest and largest radius in mm, their count and how many the pour lays side by side,
# the box's half-width in mm, the beads' density in g/mm^3, and the seed of their sizes and places.
bead_radii = np.array([6.5, 11.0])
n_beads = 180
n_poured_columns = 10
box_half_width = 120.0
bead_density = 1.1e-3
pour_seed = 3
# Contact stiffness across and along a contact in N/mm and their damping in g/ms, the friction coefficient of rubber
# on rubber, the lid's mass in g and the damping of its guide in g/ms, about critical for the lid resting on the pile,
# gravity in mm/ms^2, and the time step in ms. Stronger damping along a contact turns a light bead's spin faster than
# the time step can follow.
contact_stiffness = 150.0
contact_damping = 12.0
shear_stiffness = 75.0
shear_damping = 6.0
friction = 0.9
lid_mass = 200.0
lid_damping = 1200.0
gravity = 9.81e-3
dt = 0.02
# Steps per frame; the pile settles unrecorded for this many frames' time, then the lid's load runs through one cycle
# up to its peak in N and back at a steady rate, turning over this share of the cycle at the peak, and rests at nothing
# for this many frames. The first presses shift beads for good, so the lid presses the settled pile through this many
# cycles unrecorded before the cycle shown, which then ends where it starts.
n_frame_steps = 200
n_settle_frames = 250
n_press_frames = 200
n_rest_frames = 20
n_shakedown_cycles = 2
peak_lid_load = 400.0
peak_turn = 0.1
# Each bead reads its strongest contacts, and the light is computed for this many samples at a time. The pile's square
# picture has this many pixels a side, over the box and a margin in mm.
n_strongest = 6
n_light_samples = 200_000
# The stress frozen into a bead's rim in MPa, a third of an order through the plate, growing as this power of the
# distance from the centre; and the share of the light the beads' material passes, slightly warm.
edge_stress = 0.4
edge_power = 8.0
bead_tint = np.array([0.94, 0.92, 0.87])
# Birefringence frozen into the sheet the beads were cut from, as the stress difference that would match it in MPa,
# along an axis drawn at random for each bead; 0.65 MPa, half a wave of green through the plate, lets every unstressed
# bead pass light between crossed polarizers.
frozen_stress = 0.0
# A circular polariscope's light depends on the stress difference alone, so it is charted once, at this many stress
# differences up to the largest in MPa, at wavelengths 1 nm apart.
n_chart = 8192
chart_reach = 100.0
chart_wavelengths = np.linspace(400, 700, 301)
n_pile_pixels = 400
pile_margin = 6.0


# --- math -----------------------------------------------------------------------------
def delay_per_stress(wavelength: np.ndarray) -> np.ndarray:
    """A principal stress delays light of `wavelength` in nm by this phase per MPa across the plate's thickness."""
    return 2 * np.pi * stress_optic * thickness / (wavelength * 1e-6)


def sample_grid(extent: float) -> core.Planar:
    """Sample centres, `supersample` to a pixel's side, fill the square window of half-width `extent`
    (`[n_pixels * supersample, n_pixels * supersample] Planar-`)."""
    n_samples = n_pixels * supersample
    centres = (np.arange(n_samples) + 0.5) * (2 * extent / n_samples) - extent
    return core.mv.x.dual() * centres[None, :] + core.mv.y.dual() * centres[:, None]


def pressed_disk(angles: np.ndarray, load: float) -> tuple[core.Planar, core.Stress]:
    """A disk pressed toward its centre with `load` at the rim points at `angles` has this stress over its window,
    nothing outside the disk (`[n_samples, n_samples] Planar-`, `Traction- <- Cut+`)."""
    positions = sample_grid(disk_margin * disk_radius)                          # [n_samples, n_samples] Planar-
    turns = (core.mv.xy * (-angles / 2)).exp()                                  # [n_loads] Rotor+
    contacts = disk_radius * (turns >> core.mv.x.dual())                        # [n_loads] Planar-
    forces = -load * (turns >> core.mv.x)                                       # [n_loads] Cut+
    inside = positions.antinorm().real() < disk_radius                          # [n_samples, n_samples]
    stress = core.disk_stress(positions, disk_radius, contacts, forces) * inside  # [n_samples, n_samples] Traction- <- Cut+
    return positions, stress


def pulled_plate() -> tuple[core.Planar, core.Stress]:
    """A plate with a hole pulled along x by `far_tension` has Kirsch's stress over its window, nothing inside the hole
    (`[n_samples, n_samples] Planar-`, `Traction- <- Cut+`)."""
    positions = sample_grid(hole_extent)                                        # [n_samples, n_samples] Planar-
    pull_direction = core.mv.x.dual()                                           # [] Planar-
    remote = far_tension * pull_direction * (core.Cut & pull_direction)         # [] Traction- <- Cut+
    outside = positions.antinorm().real() >= hole_radius                        # [n_samples, n_samples]
    stress = core.kirsch_stress(positions, hole_radius, remote) * outside       # [n_samples, n_samples] Traction- <- Cut+
    return positions, stress


def polariscope_paths(directions: core.Planar, axes: core.Planar) -> core.Scalar:
    """Crossed linear polariscopes along `axes` (`[n_axes] Planar-`) and a circular polariscope along the first give
    each principal path its amplitude (`[n_axes + 1, ..., 2] Scalar+`)."""
    analysers = core.quarter_turn >> axes                                       # [n_axes] Planar-
    entrance, exit = core.quarter_wave_plates(axes[0])                          # [] Field+ <- Field+, Field+ <- Field+
    linear = stack([core.principal_paths(directions, core.axis_field(axis), core.Field, analyser)
                    for axis, analyser in zip(axes, analysers)])                # [n_axes, ..., 2] Scalar+
    circular = core.principal_paths(directions, entrance(core.axis_field(axes[0])), exit, analysers[0])
    return concatenate((linear, circular[None]))                                # [n_axes + 1, ..., 2] Scalar+


def loading(principal: core.Scalar, paths: core.Scalar, loads: np.ndarray, wavelength: np.ndarray) -> Iterator[core.Scalar]:
    """Yields the spectra (`[..., n_wavelengths] Scalar+`) transmitted as the stress scales with each of `loads`."""
    return (core.transmitted(principal * load, paths, delay_per_stress(wavelength)) for load in loads)


def turning(principal: core.Scalar, directions: core.Planar, angles: np.ndarray,
            wavelength: np.ndarray) -> Iterator[core.Scalar]:
    """Yields the spectra (`[..., n_wavelengths] Scalar+`) a crossed linear polariscope transmits as it turns through
    `angles`."""
    for angle in angles:
        axis = (core.mv.xy * (-angle / 2)).exp() >> core.mv.x.dual()           # [] Planar-
        paths = core.principal_paths(directions, core.axis_field(axis), core.Field, core.quarter_turn >> axis)
        yield core.transmitted(principal, paths, delay_per_stress(wavelength))


def poured() -> tuple[pile.Pile, pile.Beads]:
    """Beads of sizes drawn at random between the two radii, laid in staggered rows above the floor of the box, at
    rest, with the lid above them."""
    generator = np.random.default_rng(pour_seed)
    radii = generator.uniform(*bead_radii, n_beads)
    masses = np.pi * radii**2 * thickness * bead_density
    n_rows = n_beads // n_poured_columns
    spacing = 2 * bead_radii.max() + 2
    across = (np.arange(n_poured_columns) - (n_poured_columns - 1) / 2) * spacing
    across = across + generator.uniform(-1, 1, (n_rows, n_poured_columns)) * (spacing / 2 - bead_radii.max())
    up = spacing * (np.arange(n_rows)[:, None] + 0.5) + 0 * across              # [n_rows, n_poured_columns]
    positions = pile.mv.x.dual() * across.reshape(-1) + pile.mv.y.dual() * up.reshape(-1)   # [n_beads] Planar-
    lid = pile.mv.scalar([spacing * (n_rows + 0.5)])                            # [] Scalar+
    beads = pile.Beads(radii, masses, masses * radii**2 / 2, box_half_width, contact_stiffness, contact_damping,
                       shear_stiffness, shear_damping, friction, lid_mass, lid_damping)
    resting = 0 * (pile.mv.x & positions)                                       # [n_beads] Scalar+
    return pile.Pile(positions, 0 * positions, resting, resting[:, None] * np.zeros(n_beads + 4), lid, 0 * lid), beads


def pressing(state: pile.Pile, beads: pile.Beads) -> Iterator[pile.Pile]:
    """Yields the pile at every frame as the lid's load rises at a steady rate from nothing to `peak_lid_load`, turns
    smoothly, falls back as steadily and rests at nothing, one cycle; before it, unrecorded, the poured beads settle under
    gravity and the lid presses them through the same cycle `n_shakedown_cycles` times."""
    # The lid falls onto the pile freely; the press's guide damps it once the press begins.
    falling = beads._replace(lid_damping=0.0)
    for _ in range(n_settle_frames):
        state = pile.advance(state, falling, np.zeros(2), gravity, dt, n_frame_steps)
    elapsed = np.minimum(np.arange(n_press_frames + n_rest_frames + 1), n_press_frames)
    # The share of the half cycle still to go to the peak, rounded off into a parabola within `peak_turn` of it.
    from_peak = np.abs(2 * elapsed / n_press_frames - 1)
    rounded = np.where(from_peak < peak_turn, (from_peak**2 + peak_turn**2) / (2 * peak_turn), from_peak)
    loads = peak_lid_load * (1 - rounded) / (1 - peak_turn / 2)
    for _ in range(n_shakedown_cycles):
        for start, end in zip(loads[:-1], loads[1:]):
            state = pile.advance(state, beads, np.array([start, end]), gravity, dt, n_frame_steps)
    for start, end in zip(loads[:-1], loads[1:]):
        yield state
        state = pile.advance(state, beads, np.array([start, end]), gravity, dt, n_frame_steps)


# --- plumbing -------------------------------------------------------------------------
def difference_chart() -> tuple[np.ndarray, core.Scalar]:
    """The spectra a circular polariscope transmits (`[n_chart, n_wavelengths] Scalar+`) through stress differences
    from nothing to `chart_reach` (`[n_chart]`), whatever their principal directions."""
    differences = np.linspace(0, chart_reach, n_chart)
    axis = core.mv.x.dual()                                                     # [] Planar-
    principal = (core.mv.x & axis) * np.stack([0 * differences, differences], axis=-1)   # [n_chart, 2] Scalar+
    directions = stack((axis, core.mv.y.dual()))                                # [2] Planar-
    entrance, exit = core.quarter_wave_plates(axis)                             # [] Field+ <- Field+, Field+ <- Field+
    paths = core.principal_paths(directions, entrance(core.axis_field(axis)), exit, core.quarter_turn >> axis)
    return differences, core.transmitted(principal, paths, delay_per_stress(chart_wavelengths))


def lowered(value):
    """The same value in the real NumPy context the GPU pass reads."""
    return gpu.real.context.extensor(value.gatype, np.asarray(value.kernel))


def bead_light(state: pile.Pile, beads: pile.Beads, view, chart: np.ndarray, chart_step: float) -> tuple:
    """Each bead's stress from its strongest contacts and its rim, its light between crossed and between parallel
    circular polarizers through `view` (linear, `[rows, columns, 3]` each), and the lid's height for drawing the box;
    `chart` holds the crossed light of stress differences `chart_step` apart."""
    pushes, pressing, friction, _ = pile.contacts(state, beads, dt)             # [n_beads, n_beads + 4] Cut+, Scalar+, Scalar+
    strongest = (-pressing).argsort(axis=-1)[:, :n_strongest]
    rows = np.arange(n_beads)[:, None]
    pushes, pressing, friction = pushes[rows, strongest], pressing[rows, strongest], friction[rows, strongest]
    radii = np.asarray(beads.radii)
    # Each contact presses on the bead's rim toward its centre, and its friction pulls along the rim; the stress takes
    # the force per mm of thickness.
    contacts = -radii[:, None] * pushes.dual()                                  # [n_beads, n_strongest] Planar-
    forces = (pressing * pushes + friction * (pile.quarter_turn >> pushes)) / thickness   # [n_beads, n_strongest] Cut+
    # Each bead's frozen birefringence, along its own axis turned twice against the reference direction.
    axis_angles = np.random.default_rng(pour_seed).uniform(0, np.pi, n_beads)
    axes = (gpu.real.xy * (-axis_angles / 2)).exp() >> gpu.real.x.dual()       # [n_beads] Planar-
    frozen = frozen_stress * (axes * gpu.real.x.dual()) * (axes * gpu.real.x.dual())   # [n_beads] Even+
    crossed, parallel = gpu.pile_light(lowered(state.positions), radii, lowered(contacts), lowered(forces), chart,
                                       chart_step, edge_stress, edge_power, frozen, bead_tint, box_half_width,
                                       float(np.asarray(state.lid.to_array())), view, supersample)
    return crossed, parallel, state.lid


def pile_extent() -> tuple[float, float, float, float]:
    """The square window about the box, from just below its floor."""
    side = 2 * (box_half_width + pile_margin)
    return -side / 2, side / 2, -pile_margin, side - pile_margin


def pile_animation() -> None:
    """Saves the pile of beads in white light, between crossed and between parallel polarizers, as the lid presses it."""
    from examples.util.animation import save_animation
    from examples.optics.photoelasticity import render

    state, beads = poured()
    view = render.pile_view(pile_extent(), n_pile_pixels)
    differences, spectra = difference_chart()
    chart = render.chart_light(spectra, chart_wavelengths)                      # [n_chart, 3]
    frames = (bead_light(state, beads, view, chart, differences[1]) for state in pressing(state, beads))
    save_animation(render.pile_animation(frames, view, box_half_width), "photoelastic_pile_pressing", duration_ms,
                   n_colors)


def white_pixels(principal: core.Scalar, paths: core.Scalar) -> np.ndarray:
    """The sRGB pixels (`[n_pixels, n_pixels, 3]`) of one view in white light, its spectra computed a block of pixel
    rows at a time to bound their memory."""
    from examples.optics.photoelasticity import render

    n_block = 50 * supersample
    return np.concatenate([render.colours(core.transmitted(principal[start:start + n_block],
                                                           paths[start:start + n_block],
                                                           delay_per_stress(wavelengths)), wavelengths, supersample)
                           for start in range(0, principal.shape[0], n_block)])


def views(name: str, positions: core.Planar, stress: core.Stress, outline_radius: float) -> None:
    """Saves the plate's crossed linear and circular polariscope views in one wavelength and in white light."""
    import matplotlib.pyplot as plt
    from examples.util.animation import save_figure
    from examples.optics.photoelasticity import render

    principal, directions = core.principal_stresses(stress)                     # [..., 2] Scalar+, Planar-
    axes = (core.mv.xy * (-polarizer_angles / 2)).exp() >> core.mv.x.dual()     # [2] Planar-
    paths = polariscope_paths(directions, axes)                                 # [3, ..., 2] Scalar+

    intensities = core.transmitted(principal, paths, delay_per_stress(monochrome))[..., 0]  # [3, ...] Scalar+
    figure = render.polariscope_figure(positions, intensities, outline_radius, supersample)
    save_figure(figure, f"photoelastic_{name}_monochrome")
    plt.close(figure)

    pixels = np.stack([white_pixels(principal, view) for view in paths])         # [3, n_pixels, n_pixels, 3]
    figure = render.plate_figure(positions, pixels, outline_radius)
    save_figure(figure, f"photoelastic_{name}_white")
    plt.close(figure)

    figure = render.plate_figure(positions, pixels[-1:], outline_radius)
    save_figure(figure, f"photoelastic_{name}_white_circular")
    plt.close(figure)


def stills() -> None:
    """Saves the still views of every scene."""
    for name, angles, load in [("squeezed_disk", squeeze_angles, squeeze_load),
                               ("triple_disk", triple_angles, triple_load)]:
        positions, stress = pressed_disk(angles, load)
        views(name, positions, stress, disk_radius)
    positions, stress = pulled_plate()
    views("hole", positions, stress, hole_radius)


def animations() -> None:
    """Saves the loading and turning animations of the squeezed disk in white light."""
    from examples.util.animation import save_animation
    from examples.optics.photoelasticity import render

    positions, stress = pressed_disk(squeeze_angles, squeeze_load)
    principal, directions = core.principal_stresses(stress)                     # [..., 2] Scalar+, Planar-
    axis = core.mv.x.dual()                                                     # [] Planar-
    entrance, exit = core.quarter_wave_plates(axis)                             # [] Field+ <- Field+, Field+ <- Field+
    circular = core.principal_paths(directions, entrance(core.axis_field(axis)), exit, core.quarter_turn >> axis)

    loads = np.linspace(0, 1, n_load_frames)                                    # [n_load_frames]
    frames = loading(principal, circular, loads, wavelengths)
    save_animation(render.white_light_animation(positions, frames, wavelengths, disk_radius, supersample),
                   "photoelastic_squeezed_disk_loading", duration_ms, n_colors)

    angles = np.linspace(0, np.pi / 2, n_turn_frames, endpoint=False)           # [n_turn_frames]
    frames = turning(principal, directions, angles, wavelengths)
    save_animation(render.white_light_animation(positions, frames, wavelengths, disk_radius, supersample),
                   "photoelastic_squeezed_disk_turning", duration_ms, n_colors)


def main() -> None:
    stills()
    animations()
    pile_animation()


if __name__ == "__main__":
    main()
