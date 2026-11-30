"""This module draws the bound levels of the planar electron across magnetic fields coloured by spin, and GPU-rendered vertex-lifted spin-up and spin-down densities on the cubical torus."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

from examples.standard_model.fine_structure import planar
from examples.util import charts
from numga import stack
from numga.render import Camera, contours, drawing
from numga.topology import Cubical, Simplicial

smv = planar.smv
# One sense of spin in cyan and the other in coral.
spin_inks = np.array([to_rgb("#0891b2"), to_rgb("#ea580c")])                  # [2, 3]
# Per-panel pixel width, gap between side-by-side panels, and fan chart pixel size.
n_pixels, panel_gap = 220, 8
fan_size = (380, 300)


# --- plumbing -------------------------------------------------------------------------
def black_composite(picture: np.ndarray) -> np.ndarray:
    """Alpha blending over black converts an RGBA image (`[n_pixels, n_pixels, 4]`) to `uint8` RGB bytes."""
    composite = picture[..., :3] * picture[..., 3:]
    return np.round(np.clip(composite, 0, 1) * 255).astype(np.uint8)


def well_camera(positions: planar.SpacePoint) -> Camera:
    """An orthographic camera centres on the round well at the origin and frames the open vertex grid."""
    readings = stack((smv.x, smv.y))[:, None] & positions.batch()[None, :]    # [2, V] Scalar+
    half_span = np.minimum(-readings.min(axis=-1).to_array(), readings.max(axis=-1).to_array())
    return Camera(smv.x, smv.y, 0 * smv.x, 0 * smv.x, 1.0, np.zeros(2), half_span, n_pixels)


@charts.style()
def fan_figure(fields: np.ndarray, energies: planar.Scalar, spins: planar.Scalar) -> Figure:
    """The fan chart plots each bound state's energy against the magnetic field (`[n_fields, n_states] Scalar+`), colouring positive spin cyan, negative spin coral, and unsplit zero-field mixtures grey."""
    figure, axis = charts.subplots(*fan_size, layout="constrained")
    values, senses = np.asarray(energies.to_array()), np.asarray(spins.to_array())
    # Scale the relativistic spin expectation value into `[0, 1]` so pure spin-up and spin-down saturate.
    scale = max(float(np.abs(senses).max()), 1e-6)
    share = np.clip(0.5 + 0.5 * senses / scale, 0, 1)[..., None]              # [n_fields, n_states, 1]
    mixed = 1 - np.abs(2 * share - 1)
    colours = (1 - mixed) * (share * spin_inks[0] + (1 - share) * spin_inks[1]) + mixed * 0.6
    axis.scatter(np.repeat(fields, values.shape[1]), values.ravel(), c=colours.reshape(-1, 3), s=charts.MARKER_SIZE ** 2)
    axis.set_xlabel("magnetic field")
    axis.set_ylabel("energy")
    axis.spines[["top", "right"]].set_visible(False)
    return figure


def spin_frames(
    cubical: Cubical,
    positions: planar.SpacePoint,
    densities: Iterable[planar.Scalar],
) -> Iterator[np.ndarray]:
    """Each yielded native RGB frame places side-by-side panels of spin-up (cyan) and spin-down (coral) densities (`[2, n_cases] Scalar+[V]`), exposed against the peak of the first frame."""
    V, _, _ = cubical.n_elements
    display_topology = Simplicial.grid(cubical.shape)
    camera = well_camera(positions)
    points = positions.batch()
    spacer = np.full((n_pixels, panel_gap, 3), 255, dtype=np.uint8)
    exposure = None
    for state in densities:
        samples = np.asarray(state.batch().to_array())                        # [2, n_cases, V]
        if exposure is None:
            exposure = max(float(samples.max()), 1e-12)
        scaled = np.clip(samples / exposure, 0, 1)                            # [2, n_cases, V]
        rgb = np.clip(np.einsum("scv,sk->cvk", scaled, spin_inks), 0, 1)      # [n_cases, V, 3]
        panels = [
            black_composite(drawing.composited([contours.picture(points, display_topology, np.zeros(V), panel_rgb, camera)]))
            for panel_rgb in rgb
        ]
        yield np.concatenate([piece for panel in panels for piece in (panel, spacer)][:-1], axis=1)
