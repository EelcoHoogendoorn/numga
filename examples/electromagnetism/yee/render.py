"""This module renders staggered electromagnetic cochains on a cubical torus by averaging electric
edge circulation and magnetic face flux onto vertices as RGB pixels, and reads the strength of the pulse
travelling along x across x and where it is.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np

from examples.electromagnetism.yee import core
from numga import stack
from numga.chains import MultiChain
from numga.topology import Cubical

mv = core.mv
# The share of all field readings that the exposure leaves below full brightness, in percent.
exposure_percentile = 99.3


# --- plumbing -------------------------------------------------------------------------
def field_frames(
    topology: Cubical,
    edge_steps: core.Point,
    face_patches: core.Patch,
    photons: Iterable[MultiChain],
) -> Iterator[np.ndarray]:
    """Yields one RGB image per electromagnetic cochain, mapping electric circulation along x to red,
    electric circulation along y to green, and magnetic face flux to blue against the exposure of
    the first frame."""
    edge_to_vertex = topology.incidence[1, 0].mean(axis=0).adjugate()         # Scalar+[V <- E]
    face_to_vertex = topology.incidence[2, 0].mean(axis=0).adjugate()         # Scalar+[V <- F]
    edge_lengths = edge_steps.antinorm()                                      # Scalar+[E]
    edge_directions = edge_steps / edge_lengths                               # Point-[E]
    face_areas = face_patches.antinorm()                                      # Scalar+[F]
    axes_planes = stack((mv.x, mv.y))                                         # [2] Plane+
    exposure = None
    for photon in photons:
        electric_vertices = edge_to_vertex * ((photon[1] / edge_lengths) * edge_directions)   # Point-[V]
        magnetic_vertices = face_to_vertex * (photon[2] / face_areas)         # Scalar+[V]
        electric_xy = (axes_planes & electric_vertices.batch()[..., None]).to_array()   # [V, 2]
        magnetic_z = magnetic_vertices.to_array()                             # [V]
        readings = np.concatenate((electric_xy, magnetic_z[:, None]), axis=-1).reshape(topology.shape + (3,))
        if exposure is None:
            exposure = max(float(np.percentile(np.abs(readings), exposure_percentile)), 1e-12)
        pixels = np.clip(np.abs(readings) / exposure, 0, 1)                   # [shape[0], shape[1], 3]
        yield np.round(255 * np.swapaxes(pixels, 0, 1)[::-1, :, :]).astype(np.uint8)


def pulse_profiles(topology: Cubical, edge_steps: core.Point, photons: Iterable[MultiChain]) -> np.ndarray:
    """The strength of the pulse that travels along x in each cochain across x (`[n_frames, n_x]`): the square of its
    electric circulation along y, averaged onto the vertices and summed across y."""
    edge_to_vertex = topology.incidence[1, 0].mean(axis=0).adjugate()         # Scalar+[V <- E]
    edge_lengths = edge_steps.antinorm()                                      # Scalar+[E]
    edge_directions = edge_steps / edge_lengths                               # Point-[E]
    profiles = []
    for photon in photons:
        electric_vertices = edge_to_vertex * ((photon[1] / edge_lengths) * edge_directions)   # Point-[V]
        along_y = (mv.y & electric_vertices.batch()).to_array().reshape(topology.shape)   # [n_x, n_y]
        profiles.append((along_y ** 2).sum(axis=1))
    return np.stack(profiles)


def pulse_positions(profiles: np.ndarray) -> np.ndarray:
    """The place along x of the peak of each of the pulse's `profiles` (`[n_frames, n_x]`, `pulse_profiles`), in steps
    of the grid and unwrapped around the torus (`[n_frames]`), refined between grid steps by the parabola through the
    peak and its two neighbours."""
    n_x = profiles.shape[1]
    peaks = profiles.argmax(axis=1)                                           # [n_frames]
    before, at, after = (np.take_along_axis(profiles, ((peaks + shift) % n_x)[:, None], axis=1)[:, 0] for shift in (-1, 0, 1))
    return np.unwrap(peaks + 0.5 * (before - after) / (before - 2 * at + after), period=n_x)
