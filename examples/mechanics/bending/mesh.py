"""Thin-walled cross-section topologies for the bending scenes represent each section's midline as a
one-dimensional edge complex with node positions (`Point-[V]`) and wall thicknesses (`Scalar+[E]`)."""

from __future__ import annotations

import numpy as np

from numga import dim
from numga.topology import Topology
from examples.mechanics.bending import core

mv = core.mv
Scalar = core.Scalar
Point = core.Point

section_names = ["I-section", "turned I-section", "Z-section", "slotted tube"]
# In-plane rotation angles of the I-sections and Z-section, in degrees.
section_turns = np.array([0.0, 30.0, 0.0])
# Web height between flange midlines, flange width, and wall thickness.
web_height = mv.scalar(0.92, unit=dim.length)                               # [] Scalar+
flange_width = mv.scalar(0.6, unit=dim.length)                              # [] Scalar+
wall_thickness = mv.scalar(0.08, unit=dim.length)                           # [] Scalar+
# Slotted-tube midline radius, wall thickness, slot opening angle, and polygonal segment count.
tube_radius = mv.scalar(0.46, unit=dim.length)                              # [] Scalar+
tube_wall = mv.scalar(0.1, unit=dim.length)                                 # [] Scalar+
slot_angle = np.deg2rad(60.0)
n_arc_segments = 48


def slotted_tube(radius: Scalar, opening: float, n_segments: int) -> tuple[Point, np.ndarray]:
    """Polygonal nodes (`[n_segments + 1] Point-`) and consecutive wall pairs (`[n_segments, 2]`) trace a
    circular arc whose slot faces `+x`."""
    angles = np.linspace(opening / 2, 2 * np.pi - opening / 2, n_segments + 1)  # [n_segments + 1]
    rotors = (mv.xy * (-angles / 2)).exp()                                  # [n_segments + 1] Rotor+
    nodes = rotors >> (radius * mv.x + mv.w).dual()                         # [n_segments + 1] Point-
    return nodes, np.stack([np.arange(n_segments), np.arange(1, n_segments + 1)], axis=-1)


def section_complex(nodes: Point, wall_ends: np.ndarray, thickness: Scalar) -> tuple[Topology, Point, Scalar]:
    """Node points (`[V] Point-`) and `wall_ends` (`[E, 2]`) assemble into a one-dimensional `Topology`
    together with vertex positions (`Point-[V]`) and wall thicknesses (`Scalar+[E]`)."""
    return Topology(nodes.shape[0], wall_ends), nodes.field(), thickness.broadcast_to((len(wall_ends),)).field()


def section_walls() -> list[tuple[Topology, Point, Scalar]]:
    """Four thin-walled cross-sections (I-section, turned I-section, Z-section, and slotted tube)
    provide their `Topology`, node field (`Point-[V]`), and wall-thickness field (`Scalar+[E]`)."""
    rise, half_flange = web_height / 2, flange_width / 2                    # [] Scalar+, [] Scalar+
    # An I-section connects the web between flange midpoints and extends each flange to both sides.
    i_nodes = (half_flange * np.array([-1.0, 0.0, 1.0, -1.0, 0.0, 1.0]) * mv.x
               + rise * np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]) * mv.y + mv.w).dual()  # [6] Point-
    i_ends = np.array([[1, 4], [1, 0], [1, 2], [4, 3], [4, 5]])
    # A Z-section extends the bottom flange left, runs up the web, and extends the top flange right.
    z_nodes = (flange_width * np.array([-1.0, 0.0, 0.0, 1.0]) * mv.x
               + rise * np.array([-1.0, -1.0, 1.0, 1.0]) * mv.y + mv.w).dual()  # [4] Point-
    z_ends = np.array([[0, 1], [1, 2], [2, 3]])
    turns = (mv.xy * (-np.deg2rad(section_turns) / 2)).exp()                # [3] Rotor+
    shapes = [(i_nodes, i_ends), (i_nodes, i_ends), (z_nodes, z_ends)]
    tube_nodes, tube_ends = slotted_tube(tube_radius, slot_angle, n_arc_segments)
    return ([section_complex(turn >> nodes, ends, wall_thickness) for (nodes, ends), turn in zip(shapes, turns)]
            + [section_complex(tube_nodes, tube_ends, tube_wall)])
