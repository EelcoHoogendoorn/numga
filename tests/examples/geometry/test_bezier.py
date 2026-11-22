"""Rational quadratic Bézier curves: one frame of the sweep, at a few samples, and its picture drawn."""

from numga import dim
from examples.geometry.bezier import core, render, scenarios


def test_one_frame_of_the_sweep_draws():
    weighted_controls, curves, complements, shapes = scenarios.conic_sweep(n_frames=1, n_samples=4)
    assert ((shapes[:, None](curves) & curves).abs() < core.mv.scalar(1e-10, unit=dim.length**6)).all()
    next(render.animate_rays(weighted_controls, curves, complements, shapes))
