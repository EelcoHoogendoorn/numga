"""Salt fingers: warm salty water over cold fresh water fingering across the interface between them."""

from __future__ import annotations

from itertools import islice

import numpy as np

from numga import dim
from examples.fluids.saltfingers import core, plumbing

mv = core.mv

# Tank scales, reference density, Prandtl number, thermal expansion coefficient, and diffusivities.
depth = mv.scalar(1.0, unit=dim.length)
aspect = 2.0
period = aspect * depth
temperature_span = mv.scalar(1.0, unit=dim.temperature)
salinity_span = mv.scalar(1.0, unit=dim.salinity)
density = mv.scalar(1.0, unit=core.density_dim)
thermal_diffusivity = mv.scalar(1.0, unit=core.diffusivity_dim)
prandtl = 7.0
viscosity = prandtl * density * thermal_diffusivity
expansion = mv.scalar(1e-3, unit=core.density_dim / dim.temperature)
salt_diffusivity = 0.1 * thermal_diffusivity
# Thermal Rayleigh number, density ratio, grid resolution, interface thickness, stepping schedule, and seed noise.
rayleigh, ratio = 5e5, 2.0
n_along, n_across = 136, 69
thickness = 0.05 * depth
dt = mv.scalar(6e-5, unit=dim.time)
n_steps, n_stride, n_flat = 360, 2, 34
disturbance, seed = 4e-2, 1
frame_duration_ms = 40
n_animation_colours = 32


def layer_profiles(heights: core.Scalar, noise_scale: float) -> tuple[core.Scalar, core.Scalar]:
    """Two-layer hyperbolic-tangent temperature and noisy salinity profiles across the mid-depth interface."""
    rng = np.random.default_rng(seed)
    noise = mv.scalar(rng.standard_normal((len(heights.batch()), 1))).field()  # Scalar+[V]
    profile = ((heights - depth / 2) / thickness).tanh()                      # Scalar+[V]
    return (
        temperature_span * (profile / 2),
        salinity_span * (profile / 2 + noise_scale * (1 - profile.squared()) * noise),
    )


def fingers(n_along: int = n_along, n_across: int = n_across, n_flat: int = n_flat):
    """Tank topologies, seam reading, opened vertices, initial layer profiles, and streaming states past the flat transient."""
    closed, opened, closing, opening, places = plumbing.tank(n_along, n_across, aspect)
    vertices = (mv(core.Upright, places) * depth + mv.w).dual().field()       # Point-[V_opened]
    operators = core.tank_operators(closed, opened, vertices, density, viscosity, thermal_diffusivity, salt_diffusivity)
    temperature, salinity = layer_profiles(closing * (mv.y & vertices), disturbance)  # Scalar+[V], Scalar+[V]
    contraction = (expansion * temperature_span) / (ratio * salinity_span)
    gravity = rayleigh * viscosity * thermal_diffusivity / (expansion * temperature_span * depth**3)
    frames = core.fingering(
        operators,
        closed.reading(closed.interior[0], 0),
        density,
        expansion,
        contraction,
        gravity,
        temperature,
        salinity,
        dt,
        n_steps,
        n_stride,
    )
    return closed, opened, opening, vertices, temperature, salinity, islice(frames, n_flat, None)


def main() -> None:
    from examples.fluids.saltfingers import render
    from examples.util.animation import save_animation, save_figure

    closed, opened, opening, vertices, temperature, salinity, frames = fingers()
    save_figure(
        render.draw_tank(opened, vertices, opening, period, depth, temperature, salinity, temperature_span, salinity_span),
        "saltfingers_tank",
    )
    kept = []

    def passing():
        for state in frames:
            kept.append(state)
            yield state

    save_animation(
        render.animate(opened, vertices, opening, period, depth, temperature_span, salinity_span, passing()),
        "saltfingers",
        frame_duration_ms,
        colors=n_animation_colours,
    )

    # checks
    pull = -core.mv.ym                                                        # [] Drive+
    for part, expected in ((core.mass, -1.0), (core.volume, 0.0), (core.entropy, 0.0), (core.salt, 0.0)):
        assert (((core.mv.y & pull.commutator(part)) - expected).abs() < 1e-12).all()
    middle = ((mv.y & vertices.batch()) - depth / 2).abs() < 1e-12 * depth
    _, last_temperature, last_salinity = kept[-1]
    salinities = (opening * last_salinity).batch()[middle]
    temperatures = (opening * last_temperature).batch()[middle]
    assert bool(salinities[salinities.argmax()] - salinities[salinities.argmin()] > 0.9 * salinity_span)
    assert bool(
        ((temperatures - temperatures.mean()) / temperature_span).squared().mean()
        < ((salinities - salinities.mean()) / salinity_span).squared().mean() / 4
    )


if __name__ == "__main__":
    main()
