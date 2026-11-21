"""Coverage tests for magnetic resonance verify Bloch-equation rates and exercise figure and frame
renderers without writing files."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from numga import dim, stack
from examples.quantum.magnetic_resonance import core, render, scenarios


def test_rate_map_matches_bloch_equations() -> None:
    """The generator's rate of change matches the rotating-frame Bloch cross product minus `t1` and
    `t2` relaxation."""
    mv = core.mv
    rate_dim = 1 / dim.time
    detuning = mv.scalar(0.7, unit=rate_dim)
    drive = mv.scalar(1.3, unit=rate_dim)
    t1 = mv.scalar(5.0, unit=dim.time)
    t2 = mv.scalar(2.0, unit=dim.time)
    rates = core.rate_map(detuning, drive, core.magnet_plane, core.drive_plane, core.observer, t1, t2)  # [] State- <- State-
    assert rates.unit == rate_dim
    readings = np.array([0.4, -0.2, 0.6])
    planes = stack((mv.yz, mv.zx, mv.xy))                                      # [3] Bivector+
    spin = (planes.dual() * readings).sum(axis=0)                              # [] Spin-
    change = 2 * (planes & rates(core.spin_state(spin)).select.antibivector())
    assert change.unit == rate_dim
    expected = mv.scalar(
        (np.cross([1.3, 0.0, 0.7], readings) - np.array([readings[0] / 2.0, readings[1] / 2.0, (readings[2] - 1) / 5.0]))[:, None],
        unit=rate_dim,
    )
    assert ((change - expected).abs() < mv.scalar(1e-12, unit=rate_dim)).all()


def test_scene_renderers_produce_figures_and_frames() -> None:
    """Every figure and animation renderer runs on a minimal 2-step trajectory without saving."""
    dt = scenarios.echo_dt
    history, steady_states, _ = scenarios.nutation_run(
        scenarios.nutation_detunings[:1], scenarios.nutation_drive, scenarios.nutation_dt, scenarios.nutation_dt, 1
    )
    assert steady_states.unit == dim.none
    plt.close(render.nutation_figure(history, steady_states))
    detunings, drives = scenarios.line_detunings[:2], scenarios.line_drives[:1]
    line_states, line_rates = scenarios.spectral_lines(detunings, drives)
    assert line_rates.unit == 1 / dim.time
    plt.close(render.lines_figure(detunings, drives, line_states))
    echo_detunings, echo_iter = scenarios.echo_stream(2, scenarios.spread, dt, 2 * dt, dt, 1, scenarios.seed)
    ensemble = stack(list(echo_iter))                                          # [2, 2] State-
    plt.close(render.echo_figure(ensemble, dt, dt, scenarios.t2))
    frame = next(render.echo_frames(echo_detunings, dt, dt, scenarios.t2, 1, ensemble))
    assert frame.ndim == 3
    times, echo_states, decay_states = scenarios.echo_decay_curves(2, scenarios.spread, dt, 2, scenarios.seed)
    assert times.unit == dim.time
    plt.close(render.decays_figure(times, echo_states, decay_states, scenarios.t2))
