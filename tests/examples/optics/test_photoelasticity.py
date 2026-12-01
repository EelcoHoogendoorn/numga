"""The loaded plates satisfy mechanical equilibrium on their free rims, and their light obeys the stress-optic law."""

import matplotlib.pyplot as plt
import numpy as np

from numga import stack
from examples.optics.photoelasticity import core, pile, render, scenarios


round_off = 1e-9


def uniform_stress(along_x: float, along_y: float, shear: float) -> core.Stress:
    """Symmetric uniform in-plane stress built from normal components along `x` and `y` and `shear`."""
    x_dir, y_dir = core.mv.x.dual(), core.mv.y.dual()
    return (along_x * x_dir * (core.Cut & x_dir)
            + along_y * y_dir * (core.Cut & y_dir)
            + shear * (x_dir * (core.Cut & y_dir) + y_dir * (core.Cut & x_dir)))


def test_free_rims_and_stress_concentrations():
    radius = 1.4
    tension = 2.3
    load = 3.0
    n_samples = 8
    angles = np.linspace(0, 2 * np.pi, n_samples, endpoint=False) + 0.1
    cuts = (core.mv.xy * (-angles / 2)).exp() >> core.mv.x
    rim = radius * cuts.dual()
    remote = uniform_stress(1.7, -0.4, 0.6)
    axial = uniform_stress(tension, 0.0, 0.0)
    tangent_cuts = core.quarter_turn >> stack([core.mv.x, core.mv.y])

    hole_traction = core.kirsch_stress(rim, radius, remote)(cuts)
    hole_rim = core.kirsch_stress(radius * stack([core.mv.x, core.mv.y]).dual(), radius, axial)
    hoop = (tangent_cuts & hole_rim(tangent_cuts)).real()

    # Three loads toward the centre with a tangential part each, in balance of force and moment.
    turns = (core.mv.xy * (-np.array([0.3, 2.0, 4.1]) / 2)).exp()
    inward, along = -(turns >> core.mv.x), (core.quarter_turn * turns) >> core.mv.x
    pressing, sliding = np.array([1.0, 0.28432042, 0.23255672]), np.array([0.3, -0.60053992, 0.30053992])
    contacts, forces = radius * (turns >> core.mv.x.dual()), load * (pressing * inward + sliding * along)
    disk_traction = core.disk_stress((1 - 1e-12) * rim, np.array(radius), contacts, forces)(cuts)
    # Two opposite loads leave a tension of load / (pi * radius) across the loaded diameter at the centre.
    squeezed = core.disk_stress(0 * core.mv.x.dual(), np.array(radius), radius * stack([core.mv.y, -core.mv.y]).dual(),
                                load * stack([-core.mv.y, core.mv.y]))

    assert (hole_traction.antinorm().real() < round_off).all()
    assert ((hoop - tension * np.array([-1, 3])).abs() < round_off).all()
    assert (disk_traction.antinorm().real() < 1e-6).all()
    assert abs((core.mv.x & squeezed(core.mv.x)).real().to_array() - load / (np.pi * radius)) < round_off


def test_polariscopes_follow_the_retardance_law_and_ignore_the_mean_stress():
    n_orientations = 5
    angles = np.linspace(0, np.pi, n_orientations, endpoint=False)
    retardances = np.array([0.0, 0.83, np.pi, 7.1])
    turns = (core.mv.xy * (-angles[:, None] / 2)).exp()
    base = uniform_stress(1.0, 0.0, 0.0)
    stress = (turns >> base(turns << core.Cut)) * retardances[None, :]
    principal, directions = core.principal_stresses(stress)
    axis = core.mv.x.dual()
    entrance, exit = core.quarter_wave_plates(axis)

    linear = core.principal_paths(directions, core.axis_field(axis), core.Field, core.quarter_turn >> axis)
    circular = core.principal_paths(directions, entrance(core.axis_field(axis)), exit, core.quarter_turn >> axis)
    linear_power = core.transmitted(principal, linear, np.ones(1))[..., 0].real()
    circular_power = core.transmitted(principal, circular, np.ones(1))[..., 0].real()
    shifted_power = core.transmitted(principal + 3.7, circular, np.ones(1))[..., 0].real()
    phase_intensity = np.sin(retardances / 2)**2

    assert ((linear_power - np.sin(2 * angles[:, None])**2 * phase_intensity).abs() < round_off).all()
    assert ((circular_power - phase_intensity).abs() < round_off).all()
    assert ((shifted_power - circular_power).abs() < round_off).all()


def test_pile_steps_and_lights_its_beads(monkeypatch):
    for name, count in [("n_beads", 4), ("n_poured_columns", 2), ("n_strongest", 3), ("n_chart", 16), ("supersample", 1)]:
        monkeypatch.setattr(scenarios, name, count)
    state, beads = scenarios.poured()
    state = pile.advance(state, beads, np.array([0.0, 1.0]), scenarios.gravity, scenarios.dt, 1)
    view = render.pile_view(scenarios.pile_extent(), 8)
    differences, spectra = scenarios.difference_chart()
    chart = render.chart_light(spectra, scenarios.chart_wavelengths)

    light = scenarios.bead_light(state, beads, view, chart, differences[1])
    frame = next(render.pile_animation([light], view, scenarios.box_half_width))
    assert frame.shape == (8, 2 * 8 + render.panel_gap, 3)


def test_render_plates():
    centres = np.array([-2.0, -0.7, 0.7, 2.0])
    positions = core.mv.x.dual() * centres[None, :] + core.mv.y.dual() * centres[:, None]
    stress = core.kirsch_stress(positions, 1.0, uniform_stress(10.0, 0.0, 0.0))
    principal, directions = core.principal_stresses(stress)
    axis = core.mv.x.dual()
    paths = core.principal_paths(directions, core.axis_field(axis), core.Field, core.quarter_turn >> axis)
    wavelengths = np.array([450.0, 550.0, 650.0])
    spectra = core.transmitted(principal, paths, 0.1 * 550 / wavelengths)

    for figure in [render.stress_figure(positions, principal[..., 1] - principal[..., 0], 1.0, 1),
                   render.polariscope_figure(positions, spectra[None, ..., 1], 1.0, 1),
                   render.white_light_figure(positions, [spectra], wavelengths, 1.0, 1)]:
        figure.canvas.draw()
        plt.close(figure)

    frame = next(render.white_light_animation(positions, [spectra], wavelengths, 1.0, 1))
    assert frame.shape == (4, 4, 3)

    differences = principal[..., 1] - principal[..., 0]
    chart_spectra = core.transmitted(principal.reshape(16, 2), paths.reshape(16, 2), 0.1 * 550 / wavelengths)
    chart = (np.linspace(0, 20, 16), chart_spectra)
    shares = core.transmitted(core.mv.scalar([[0], [np.pi]]), paths[None], np.ones(1))[..., 0]
    for figure in [render.chart_figure(chart, wavelengths, (2, 6)),
                   render.charted_figure(positions, differences, shares, chart, wavelengths, 1.0, 1)]:
        figure.canvas.draw()
        plt.close(figure)
    frame = next(render.charted_animation(positions, [differences], shares[0], chart, wavelengths, 1.0, 1))
    assert frame.shape == (4, 4, 3)
