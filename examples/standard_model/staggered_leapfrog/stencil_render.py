"""RGB display of mid-plane slices and spacetime diagrams for the pure-NumPy roll stencils."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import matplotlib.pyplot as plt
import numpy as np

panel_gap = 8
exposure_percentile = 99.3


def expose(values: np.ndarray) -> np.ndarray:
    """Maps non-negative RGB magnitudes linearly to `uint8` against `exposure_percentile`."""
    scale = max(float(np.percentile(values, exposure_percentile)), 1e-12)
    return np.round(255 * np.clip(values / scale, 0.0, 1.0)).astype(np.uint8)


def upscale(image: np.ndarray, pixel_scale: int) -> np.ndarray:
    """Repeats each pixel into a `pixel_scale` by `pixel_scale` block without resampling."""
    return np.repeat(np.repeat(image, pixel_scale, axis=0), pixel_scale, axis=1)


def side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Places two equal-height `uint8` RGB images side by side separated by a white gap."""
    spacer = np.full((left.shape[0], panel_gap, 3), 255, dtype=np.uint8)
    return np.concatenate((left, spacer, right), axis=1)


def slice_frames(pairs: Sequence[tuple[np.ndarray, np.ndarray]], pixel_scale: int) -> Iterator[np.ndarray]:
    """Yields side-by-side `uint8` RGB frames from paired `[3, nx, ny]` mid-plane slices."""
    left = expose(np.stack([np.abs(np.moveaxis(a, 0, -1)).transpose(1, 0, 2)[::-1] for a, _ in pairs]))
    right = expose(np.stack([np.abs(np.moveaxis(b, 0, -1)).transpose(1, 0, 2)[::-1] for _, b in pairs]))
    for a, b in zip(left, right):
        yield side_by_side(upscale(a, pixel_scale), upscale(b, pixel_scale))


def spacetime_figure(left_rows: Sequence[np.ndarray], right_rows: Sequence[np.ndarray], pixel_scale: int) -> plt.Figure:
    """Borderless `100`-dpi figure showing two 1D runs side by side with space horizontal and time upward."""
    left = expose(np.stack([np.abs(row).T for row in left_rows])[::-1])
    right = expose(np.stack([np.abs(row).T for row in right_rows])[::-1])
    image = side_by_side(upscale(left, pixel_scale), upscale(right, pixel_scale))
    figure, ax = plt.subplots(figsize=(image.shape[1] / 100, image.shape[0] / 100), dpi=100)
    ax.imshow(image, interpolation="nearest")
    ax.set_axis_off()
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    return figure
