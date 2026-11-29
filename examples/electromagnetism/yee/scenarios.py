"""This module defines scenario parameters and the entry point for two flat electromagnetic pulses
crossing at right angles on a periodic cubical torus.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.electromagnetism.yee import core
from examples.util import shapes
from numga import stack
from numga.chains import ChainMap, MultiChain
from numga.topology import Cubical

mv = core.mv

# Sites along each axis of the periodic torus, and the length of one step between them.
n_sites, spacing = 192, 1.0
# Each packet's width and wavelength in steps, and its start as a distance behind the torus centre.
width, wavelength, setback = 12.0, 24.0, 56.0
# The planes of constant phase of the two packets, and the planes of the electric field's turning with time.
fronts = stack((mv.x, mv.y))                                                  # [2] Plane+
polarizations = stack((mv.y, mv.x))                                           # [2] Plane+
# The step in time as a share of the step in space, the steps between frames, and the frames to the far side.
step, stride = 0.5, 3
n_frames = 76
n_steps = stride * (n_frames - 1)
frame_duration_ms = 40


def torus_geometry(n_axis: int, cell_spacing: float) -> tuple[Cubical, core.Point, core.Point, core.Patch]:
    """The origin-centred periodic cubical torus carries vertices, unwrapped edge steps, and intrinsic face patches."""
    topology, coordinates, steps, _ = shapes.cubical_torus(
        (n_axis, n_axis), (n_axis * cell_spacing, n_axis * cell_spacing),
    )
    vertices = mv(core.Spatial, coordinates).dual().field()                   # Point-[V]
    edge_steps = mv(core.Spatial, steps).dual().field()                       # Point-[E]
    face_edges = topology.incidence[2, 1] * edge_steps                        # [4] Point-[F]
    face_patches = face_edges[0] & face_edges[1]                              # Patch-[F]
    return topology, vertices, edge_steps, face_patches


def packets(
    topology: Cubical,
    vertices: core.Point,
    edge_steps: core.Point,
    face_patches: core.Patch,
) -> MultiChain:
    """Two flat electromagnetic pulses head toward the torus centre at right angles, with electric
    circulation on edges at half a step and magnetic flux on faces at the starting time."""
    edge_centres = topology.anchor[1, 0] * vertices + 0.5 * edge_steps        # Point-[E]
    face_edges = topology.incidence[2, 1] * edge_steps                        # [4] Point-[F]
    face_centres = topology.anchor[2, 0] * vertices + 0.5 * (face_edges[0] + face_edges[1])   # Point-[F]
    # A wave along its front's direction is the wedge of the null direction `front - t` with its polarization.
    blades = (fronts - mv.t) ^ polarizations                                  # [2] Field+

    def fields_at(places: core.Point, at_time: float) -> core.Field:
        depths = (fronts[:, None] & places.batch()) + setback - at_time       # [2, ...] Scalar+
        profiles = (-0.5 * (depths / width).squared()).exp() * (depths * (2 * np.pi / wavelength)).cos()
        return (profiles * blades[:, None]).sum(axis=0).field()

    electric = fields_at(edge_centres, step / 2) & (edge_steps & core.time)   # Scalar+[E]
    magnetic = fields_at(face_centres, 0.0) & face_patches                    # Scalar+[F]
    return MultiChain(None, electric, magnetic)


def crossing() -> tuple[Cubical, core.Point, core.Patch, ChainMap, Iterator[MultiChain]]:
    """The crossing scenario pairs the cubical torus geometry and Hodge map with the leapfrog stream
    of staggered electromagnetic cochains."""
    topology, vertices, edge_steps, face_patches = torus_geometry(n_sites, spacing)
    hodge = core.hodge_map(topology, face_patches, edge_steps)
    photon = packets(topology, vertices, edge_steps, face_patches)
    return topology, edge_steps, face_patches, hodge, core.photon_states(topology, hodge, photon, step, n_steps, stride)


def main() -> None:
    from examples.electromagnetism.yee import render
    from examples.util.animation import save_animation

    topology, edge_steps, face_patches, hodge, states = crossing()
    drawn = []

    def recorded() -> Iterator[MultiChain]:
        for photon in states:
            drawn.append(photon)
            yield photon

    save_animation(render.field_frames(topology, edge_steps, face_patches, recorded()), "yee", frame_duration_ms)

    # checks
    first, last = drawn[0], drawn[-1]
    # Discrete Gauss's law holds on the edges: the codifferential of electric circulation vanishes at vertices.
    assert (topology.coboundary.adjugate() * last)[0].abs().max() < 1e-12
    # Staggered electromagnetic energy stays conserved across the crossing.
    energies = stack([0.5 * (photon & hodge(photon).dual()) for photon in (first, last)])   # [2] Scalar+
    assert (energies[1] / energies[0] - 1).abs() < 0.05


if __name__ == "__main__":
    main()
