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
    microsecond = mv.scalar(1.0, unit=dim.time)
    rate = 1 / microsecond
    detuning, drive = 0.7 * rate, 1.3 * rate
    t1, t2 = 5.0 * microsecond, 2.0 * microsecond
    rates = core.rate_map(detuning, drive, core.magnet_plane, core.drive_plane, core.observer, t1, t2)  # [] State- <- State-
    assert rates.unit == core.rate_dim
    rx, ry, rz = 0.4, -0.2, 0.6
    planes = stack((mv.yz, mv.zx, mv.xy))                                      # [3] Bivector+
    spin = (planes.dual() * np.array([rx, ry, rz])).sum(axis=0)                # [] Spin-
    change = 2 * (planes & rates(core.spin_state(spin)).select.antibivector())
    assert change.unit == core.rate_dim
    expected = stack((-detuning * ry - rx / t2, detuning * rx - drive * rz - ry / t2, drive * ry - (rz - 1) / t1))
    assert ((change - expected).abs() < 1e-12 * rate).all()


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
