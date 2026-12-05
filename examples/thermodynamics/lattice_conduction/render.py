"""This module renders temperatures on a cubical grid with one pixel per vertex."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from matplotlib import colormaps

from examples.thermodynamics.lattice_conduction import core

# The colour scale from cold to the hottest temperature shown.
scale = colormaps["inferno"]


def temperature_frames(shape: tuple[int, int], hottest: float, temperatures: Iterable[core.Scalar]) -> Iterator[np.ndarray]:
    """Yields one RGB frame for each temperature field, from black where the crystal is cold up to
    the top of the colour scale at `hottest`."""
    for temperature in temperatures:
        values = temperature.batch().to_array().reshape(shape)                # [shape[0], shape[1]]
        # Vertices run along x across the picture and along y up it.
        yield np.round(scale(values.T[::-1] / hottest)[..., :3] * 255).astype(np.uint8)
