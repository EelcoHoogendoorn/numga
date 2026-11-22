"""A conducting layer of liquid heated from below turns over in Rayleigh-Bénard convection, with its flow growth and
energy budget."""

from __future__ import annotations

from itertools import islice, tee

import numpy as np

from numga import dim, stack
from numga.sparse import Sparse
from numga.topology import Topology
from examples.fluids.convection import core

mv = core.mv

# Layer geometry, reference density, thermal diffusivity, Prandtl number, Boussinesq thermal expansion per degree,
# absolute reference temperature near 300 K, and volumetric heat capacity in flow-energy units.
depth = mv.scalar(1.0, unit=dim.length)                                       # [] Scalar+
period = mv.scalar(4.0, unit=dim.length)                                      # [] Scalar+
temperature_difference = mv.scalar(1.0, unit=dim.temperature)                 # [] Scalar+
density = mv.scalar(1.0, unit=dim.mass / dim.length**2)                       # [] Scalar+
diffusivity = mv.scalar(1.0, unit=dim.length**2 / dim.time)                   # [] Scalar+
prandtl = 7.0
viscosity = prandtl * density * diffusivity                                   # [] Scalar+
expansion = mv.scalar(1e-3, unit=dim.mass / (dim.length**2 * dim.temperature))  # [] Scalar+
reference_temperature = mv.scalar(300.0, unit=dim.temperature)                # [] Scalar+
heat_capacity = mv.scalar(2e13, unit=core.energy_dim / (dim.length**2 * dim.temperature))  # [] Scalar+
# Rayleigh number, vertex counts along and across the layer, time step, step counts, initial perturbation
# amplitude and seed, frame duration in milliseconds, and animation palette size.
rayleigh = 2e4
gravity = rayleigh * viscosity * diffusivity / (expansion * temperature_difference * depth**3)  # [] Scalar+
n_along, n_across = 96, 25
dt = mv.scalar(5e-4, unit=dim.time)                                           # [] Scalar+
n_steps, n_stride, n_unshown = 300, 2, 80
disturbance, seed = 1e-2, 1
frame_duration_ms = 40
n_animation_colours = 48


def layer(n_along: int, n_across: int, period: core.Scalar, depth: core.Scalar) -> tuple[Topology, Topology, Sparse, Sparse,
                                                                                         np.ndarray]:
    """A periodic strip of triangles closed along its length, together with the same strip opened at its
    seam one period further along: their topologies with matching triangle order, the vertex-reading maps between the
    closed and opened strips, and the opened strip's vertex coordinates."""
    closed = Topology.chains([n_across]).product(Topology.loops([n_along]))
    opened = Topology.chains([n_across]).product(Topology.chains([n_along + 1]))
    V, _, _ = closed.n_elements
    V_opened, _, _ = opened.n_elements
    span = float((period / dim.length).to_array())
    rise = float((depth / dim.length).to_array())
    places = np.stack(np.meshgrid(np.arange(n_along + 1) / n_along * span, np.linspace(0, rise, n_across),
                                  indexing="ij"), axis=-1).reshape(-1, 2)     # [V_opened, 2]
    closing = opened.reading(np.arange(V), 0)                                 # Scalar+[V <- V_opened]
    opening = closed.reading(np.arange(V_opened) % V, 0)                      # Scalar+[V_opened <- V]
    return closed, opened, closing, opening, places


def conducting(heights: core.Scalar, size: float) -> core.Scalar:
    """Linear conductive temperature profile running from +0.5 at the floor to -0.5 at the ceiling,
    perturbed in the interior by random noise."""
    rng = np.random.default_rng(seed)
    noise = mv.scalar(rng.standard_normal((len(heights.batch()), 1))).field()   # Scalar+[V]
    fraction = heights / depth                                                # Scalar+[V]
    return temperature_difference * (0.5 - fraction + size * fraction * (1 - fraction) * noise)


def turning_over(n_along: int, n_across: int):
    """The opened strip, the map reading closed-strip fields onto it, its vertex points,
    the assembled operators, and the yielded stream function, temperature and energy budget
    over time from the perturbed conductive start."""
    closed, opened, closing, opening, places = layer(n_along, n_across, period, depth)
    vertices = (mv(core.Upright, places, unit=dim.length) + mv.w).dual().field()  # Antivector-[V_opened]
    liquid = core.forms(closed, opened, vertices, density, viscosity, diffusivity)
    temperature = conducting(closing * (mv.y & vertices), disturbance)          # Scalar+[V]
    return opened, opening, vertices, liquid, core.convecting(
        liquid, closed.reading(closed.interior[0], 0), closing * vertices, density, expansion,
        gravity, reference_temperature, heat_capacity, temperature, dt, n_steps, n_stride)


def main() -> None:
    from examples.util.animation import save_animation, save_figure
    from examples.fluids.convection import render

    opened, opening, vertices, liquid, states = turning_over(n_along, n_across)
    save_figure(render.draw_layer(opened, vertices, period, depth), "convection_layer")
    # Skip the quiet initial growth in the animation while keeping every yielded state for the growth and budget charts.
    animation_states, kept_states = tee(states)
    animation_frames = islice(animation_states, n_unshown // n_stride, None)
    save_animation(render.animate(opened, vertices, opening, period, depth, temperature_difference, animation_frames),
                   "convection", frame_duration_ms, colors=n_animation_colours)
    streams, _, budgets = zip(*kept_states)
    times = np.arange(0, n_steps + 1, n_stride) * dt                          # [n_frames] Scalar+
    # Integrated squared stream function over the layer at each frame.
    sizes = stack(tuple((liquid.dual_areas * stream.squared()).sites.sum() for stream in streams))   # [n_frames] Scalar+
    save_figure(render.draw_turnover(times, sizes), "convection_turnover")
    # Energy budget terms and normalized conservation residual relative to the initial state.
    kinetic, potential, dissipated, conducted, produced = map(stack, zip(*budgets))   # [n_frames] Scalar+, Scalar+, Scalar+, Scalar+, Scalar+
    accounted = kinetic + potential + dissipated - conducted                  # [n_frames] Scalar+
    save_figure(render.draw_budget(times, kinetic - kinetic[0], potential - potential[0], dissipated, conducted,
                                   (accounted - accounted[0]) / dissipated[-1], produced), "convection_budget")


if __name__ == "__main__":
    main()
