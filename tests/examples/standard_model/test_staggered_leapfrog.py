"""The staggered leapfrog of a field on the cells of a cubical torus."""

import numpy as np

from examples.standard_model.staggered_leapfrog import core, render, scenarios
from examples.util import staggered
from numga import stack
from numga.chains import ChainMap, MultiChain
from numga.topology import Cubical


def test_staggered_leapfrog_steps_and_draws():
    cubical = Cubical.torus((4, 4))
    mv = core.mv
    links = (scenarios.link_angles(cubical) * mv.sa).exp()
    split, dirac, mass_term = core.leapfrog(cubical, ChainMap.coboundary(cubical, links * core.Electron), core.Electron,
                                            scenarios.well_masses(cubical), scenarios.spacing)
    rate = dirac - mass_term
    assert not (split * rate + rate * split)
    electron = scenarios.packet(cubical, mv.scalar(), core.Electron)
    first, last = core.field_states(electron, split, rate, scenarios.step, 1, 1)
    kept = stack([(core.electron_duality(field) & (field + scenarios.step * 0.5 * (rate(field) - split(rate(field))))).select[0]
                  for field in (first, last)])
    assert (kept[1] / kept[0] - 1).abs() < 1e-10
    half_turns = scenarios.potential(cubical).map(lambda energy: (mv.sa * (-0.5 * scenarios.step) * energy).exp())
    list(core.time_link_states(electron, split, rate, half_turns, scenarios.step, 1, 1))
    core.largest_rate(rate, electron, 1)
    compact = Cubical.torus((4, 2))
    coboundary = core.scaled_coboundary(compact, core.Electron, scenarios.spanning(compact, 1), scenarios.uniform_masses(compact, 0.5))
    compact_split, compact_dirac, _ = core.leapfrog(compact, coboundary, core.Electron, scenarios.uniform_masses(compact, 0.0), 1.0)
    wave = MultiChain.zeros(core.ctx, compact.n_elements, core.Electron) + MultiChain(scenarios.winding_wave(compact, 1.0) * mv.scalar())
    assert (core.squared_frequencies(compact_split, compact_dirac, scenarios.step, wave) - 1).abs() < 1e-9
    scenarios.stability_run(electron, split, rate, np.array([scenarios.step, scenarios.step]))


def test_plane_wave_on_cells_and_spacetime_diagram():
    cubical = Cubical.torus((4, 4, 2))
    wavenumbers = 2 * np.pi * scenarios.wave_turns / (np.asarray(cubical.shape) * scenarios.spacing)
    waves = scenarios.lattice_wave(cubical, wavenumbers, scenarios.wave_amplitude())
    placed = staggered.on_cells(waves, cubical, core.joined_axes, core.jmv.t, core.Held).map(core.ctx.include_from_algebra)
    _, dirac, _ = core.leapfrog(cubical, cubical.coboundary * core.Electron, core.Electron, scenarios.uniform_masses(cubical, 0.0), 1.0)
    differences = (core.joined_axes * (2 * np.sin(wavenumbers / 2))).sum(axis=0)
    for applied, product in (((cubical.coboundary * core.Electron)(placed), differences ^ (core.jmv.sa * core.Placed)),
                             (dirac(placed), differences * (core.jmv.sa * core.Placed))):
        expected = staggered.on_cells(tuple(-core.jmv.t * product(wave) for wave in waves), cubical, core.joined_axes,
                                      core.jmv.t, core.Held).map(core.ctx.include_from_algebra)
        difference = applied - expected
        assert (core.electron_duality(difference) & difference).select[0] < 1e-20 * (core.electron_duality(expected) & expected).select[0]
    line = Cubical.torus((6, 2))
    split, line_dirac, mass_term = core.leapfrog(line, line.coboundary * core.Electron, core.Electron, scenarios.uniform_masses(line, 0.0), 1.0)
    start = MultiChain.zeros(core.ctx, line.n_elements, core.Electron) + MultiChain(scenarios.line_packet(line, 0.0, 1, 1.0) * core.mv.scalar())
    run = list(core.field_states(start, split, line_dirac - mass_term, scenarios.line_step, 1, 1))
    picture = render.spacetime_picture((line,), [run], scenarios.line_factor, (1 - scenarios.line_shrink(line)[0],))
    assert picture.shape == (2, 6 * scenarios.line_factor, 3)
