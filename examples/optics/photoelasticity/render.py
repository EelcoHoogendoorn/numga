"""Pixel-exact panels render the light a polariscope transmits through a loaded plate, in one wavelength as grey and
in white light as the colour the eye sees, with the outline of the plate's boundary drawn over it."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import matplotlib.pyplot as plt
import numpy as np

from numga import NumpyContext, stack
from numga.render import Camera, drawing, simplices
from numga.topology import Simplicial
from examples.util.animation import capture
from examples.util.panels import offset_panel, overlay, pinned
from examples.optics.photoelasticity import core

figure_dpi = 100
panel_gap = 4
# Outline stroke width in pixels, its grey, and the number of sides of the polygon that draws it.
outline_width = 1.5
outline_colour = np.full(3, 0.45)
n_outline = 256
# Strokes of a box of beads, in mm so that they keep their proportions at any size: the box's floor and walls, and
# the lid, with their greys.
wall_width = 1.5
lid_width = 3.0
lid_colour = np.full(3, 0.6)
# Linear sRGB from CIE XYZ.
xyz_to_rgb = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
# Light passing the polariscope whole, the same at every wavelength, shows at this brightness of linear white.
exposure = 1.0
# Real-coefficient multivector factory in the plate's algebra for drawing outlines.
real = NumpyContext(core.ga).multivector


# --- plumbing -------------------------------------------------------------------------
def window(positions: core.Planar) -> tuple[float, float, float, float]:
    """Outer pixel-edge bounds `(x_min, x_max, y_min, y_max)` enclose a `[n_rows, n_columns] Planar-` grid of sample
    centres."""
    n_rows, n_columns = positions.shape
    mv = positions.context.multivector
    readings = (stack((mv.x, mv.y))[:, None] & positions.reshape(-1)).real()    # [2, n_rows * n_columns] Scalar+
    lower, upper = readings.min(axis=-1), readings.max(axis=-1)                 # [2] Scalar+, [2] Scalar+
    half_step = (upper - lower) / (2 * (np.array([n_columns, n_rows]) - 1))     # [2] Scalar+
    return tuple(stack((lower - half_step, upper + half_step), axis=-1).reshape(-1).to_array())


def panels(n_panels: int, pixels: tuple[int, ...]) -> tuple[plt.Figure, list[plt.Axes]]:
    """Creates a row of `n_panels` pixel-exact axes of shape `[n_rows, n_columns]` separated by `panel_gap` pixels."""
    n_rows, n_columns = pixels
    width = n_panels * n_columns + (n_panels - 1) * panel_gap
    figure = plt.figure(figsize=(width / figure_dpi, n_rows / figure_dpi), dpi=figure_dpi)
    axes = figure.subplots(1, n_panels, squeeze=False)[0]
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=panel_gap / n_columns)
    return figure, list(axes)


def colour_matching(wavelengths: np.ndarray) -> np.ndarray:
    """Evaluates the Wyman, Sloan and Shirley (2013) multi-lobe CIE 1931 XYZ colour-matching functions (`[..., 3]`) at
    `wavelengths` in nm."""
    def lobe(centre: float, below: float, above: float) -> np.ndarray:
        width = np.where(wavelengths < centre, below, above)
        return np.exp(-0.5 * ((wavelengths - centre) / width) ** 2)
    x = 1.056 * lobe(599.8, 37.9, 31.0) + 0.362 * lobe(442.0, 16.0, 26.7) - 0.065 * lobe(501.1, 20.4, 26.2)
    y = 0.821 * lobe(568.8, 46.9, 40.5) + 0.286 * lobe(530.9, 16.3, 31.1)
    z = 1.217 * lobe(437.0, 11.8, 36.0) + 0.681 * lobe(459.0, 26.0, 13.8)
    return np.stack([x, y, z], axis=-1)


def encoded(linear: np.ndarray) -> np.ndarray:
    """The sRGB transfer curve maps linear light in `[0, 1]` to display values."""
    linear = np.clip(linear, 0, 1)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def averaged(samples: np.ndarray, supersample: int) -> np.ndarray:
    """Averages each `supersample` by `supersample` block of `[rows * supersample, columns * supersample, ...]` samples
    into one pixel."""
    rows, columns = samples.shape[0] // supersample, samples.shape[1] // supersample
    return samples.reshape(rows, supersample, columns, supersample, *samples.shape[2:]).mean(axis=(1, 3))


def colours(spectra: core.Scalar, wavelengths: np.ndarray, supersample: int) -> np.ndarray:
    """White light of equal power at every wavelength, transmitted in the proportions `spectra`
    (`[rows * supersample, columns * supersample, n_wavelengths] Scalar+`), shows as these sRGB pixels
    (`[rows, columns, 3]`), balanced so that light passing whole shows white."""
    matching = colour_matching(wavelengths)                                     # [n_wavelengths, 3]
    tristimulus = averaged(spectra.to_array().real @ matching, supersample)     # [rows, columns, 3]
    white = matching.sum(axis=0) @ xyz_to_rgb.T                                 # [3]
    return encoded(exposure * (tristimulus @ xyz_to_rgb.T) / white)


def greys(intensities: core.Scalar, supersample: int) -> np.ndarray:
    """Transmitted intensities in one wavelength (`[rows * supersample, columns * supersample] Scalar+`) show as grey
    sRGB pixels (`[rows, columns, 3]`)."""
    grey = encoded(exposure * averaged(intensities.to_array().real, supersample))  # [rows, columns]
    return np.repeat(grey[..., None], 3, axis=-1)


def plate_image(ax: plt.Axes, pixels: np.ndarray, extent: tuple[float, float, float, float],
                outline_radius: float) -> plt.AxesImage:
    """Draws pixel-aligned `[n_rows, n_columns, 3]` sRGB pixels on `ax` with the plate's circular boundary of
    `outline_radius` outlined over them."""
    image = pinned(ax, pixels[::-1], extent)
    camera = offset_panel(ax, real.x, real.y)
    angles = np.linspace(0, 2 * np.pi, n_outline, endpoint=False)
    rounds = (real.xy * (-angles / 2)).exp()                                    # [n_outline] Rotor+
    outline = outline_radius * (rounds >> real.x.dual())                        # [n_outline] Planar-
    overlay(ax, [simplices.strokes(outline, Simplicial.loops([n_outline]), outline_colour, outline_width, camera)])
    return image


def plate_figure(positions: core.Planar, pixels: np.ndarray, outline_radius: float) -> plt.Figure:
    """Renders `[n_views, n_rows, n_columns, 3]` sRGB views of the plate side by side."""
    extent = window(positions)
    figure, axes = panels(len(pixels), pixels.shape[1:3])
    for ax, view in zip(axes, pixels):
        plate_image(ax, view, extent, outline_radius)
    return figure


def stress_figure(positions: core.Planar, difference: core.Scalar, outline_radius: float,
                  supersample: int) -> plt.Figure:
    """Renders the principal stress difference (`[rows * supersample, columns * supersample] Scalar+`) from nothing in
    dark blue to its largest in yellow."""
    values = averaged(difference.to_array().real, supersample)                  # [rows, columns]
    pixels = plt.colormaps["cividis"](values / values.max())[..., :3]
    return plate_figure(positions, pixels[None], outline_radius)


def white_light_figure(positions: core.Planar, spectra: Iterable[core.Scalar], wavelengths: np.ndarray,
                       outline_radius: float, supersample: int) -> plt.Figure:
    """Renders views of transmitted spectra (`[rows * supersample, columns * supersample, n_wavelengths] Scalar+`
    each) in white light side by side."""
    pixels = np.stack([colours(view, wavelengths, supersample) for view in spectra])
    return plate_figure(positions, pixels, outline_radius)


def polariscope_figure(positions: core.Planar, intensities: core.Scalar, outline_radius: float,
                       supersample: int) -> plt.Figure:
    """Renders `[n_views, rows * supersample, columns * supersample] Scalar+` transmitted intensities in one
    wavelength side by side."""
    pixels = np.stack([greys(view, supersample) for view in intensities])
    return plate_figure(positions, pixels, outline_radius)


def polariscope_animation(positions: core.Planar, frames: Iterable[core.Scalar], outline_radius: float,
                          supersample: int) -> Iterator[np.ndarray]:
    """Yields RGB frames of `[rows * supersample, columns * supersample] Scalar+` transmitted intensities in one
    wavelength."""
    extent = window(positions)
    rows, columns = positions.shape[0] // supersample, positions.shape[1] // supersample
    figure, (ax,) = panels(1, (rows, columns))
    image = plate_image(ax, np.zeros((rows, columns, 3)), extent, outline_radius)
    try:
        for intensities in frames:
            image.set_data(greys(intensities, supersample)[::-1])
            yield capture(figure)
    finally:
        plt.close(figure)


def white_light_animation(positions: core.Planar, frames: Iterable[core.Scalar], wavelengths: np.ndarray,
                          outline_radius: float, supersample: int) -> Iterator[np.ndarray]:
    """Yields RGB frames of `[rows * supersample, columns * supersample, n_wavelengths] Scalar+` transmitted spectra
    in white light."""
    extent = window(positions)
    rows, columns = positions.shape[0] // supersample, positions.shape[1] // supersample
    figure, (ax,) = panels(1, (rows, columns))
    image = plate_image(ax, np.zeros((rows, columns, 3)), extent, outline_radius)
    try:
        for spectra in frames:
            image.set_data(colours(spectra, wavelengths, supersample)[::-1])
            yield capture(figure)
    finally:
        plt.close(figure)


def charted_colours(differences: core.Scalar, shares: core.Scalar, chart: tuple[np.ndarray, core.Scalar],
                    wavelengths: np.ndarray, supersample: int) -> np.ndarray:
    """White light through stress `differences` (`[rows * supersample, columns * supersample] Scalar+`), each passing
    its `shares` (same shape) of the light `chart` holds for its difference (stress differences `[n_chart]`, spectra
    `[n_chart, n_wavelengths] Scalar+` at `wavelengths`), shows as these sRGB pixels (`[rows, columns, 3]`)."""
    chart_differences, chart_spectra = chart
    matching = colour_matching(wavelengths)                                     # [n_wavelengths, 3]
    chart_tristimulus = np.asarray(chart_spectra.to_array()).real @ matching    # [n_chart, 3]
    readings = np.asarray(differences.to_array()).real
    tristimulus = np.stack([np.interp(readings, chart_differences, channel) for channel in chart_tristimulus.T], axis=-1)
    tristimulus = averaged(tristimulus * np.asarray(shares.to_array()).real[..., None], supersample)
    white = matching.sum(axis=0) @ xyz_to_rgb.T                                 # [3]
    return encoded(exposure * (tristimulus @ xyz_to_rgb.T) / white)


def chart_figure(chart: tuple[np.ndarray, core.Scalar], wavelengths: np.ndarray, pixels: tuple[int, int]) -> plt.Figure:
    """Renders the colours of `chart` as a strip of `pixels` (`(n_rows, n_columns)`), the stress difference growing
    from nothing at the left to the chart's largest at the right; each pixel averages the chart's colours across
    it."""
    chart_differences, chart_spectra = chart
    n_rows, n_columns = pixels
    matching = colour_matching(wavelengths)                                     # [n_wavelengths, 3]
    chart_tristimulus = np.asarray(chart_spectra.to_array()).real @ matching    # [n_chart, 3]
    columns = np.minimum((np.arange(len(chart_differences)) * n_columns) // len(chart_differences), n_columns - 1)
    tristimulus = np.stack([np.bincount(columns, channel, n_columns) / np.bincount(columns, None, n_columns)
                            for channel in chart_tristimulus.T], axis=-1)       # [n_columns, 3]
    white = matching.sum(axis=0) @ xyz_to_rgb.T                                 # [3]
    strip = encoded(exposure * (tristimulus @ xyz_to_rgb.T) / white)            # [n_columns, 3]
    figure, (ax,) = panels(1, pixels)
    pinned(ax, np.broadcast_to(strip, (n_rows, n_columns, 3)), (0, n_columns, 0, n_rows))
    return figure


def charted_figure(positions: core.Planar, differences: core.Scalar, shares: core.Scalar,
                   chart: tuple[np.ndarray, core.Scalar], wavelengths: np.ndarray, outline_radius: float,
                   supersample: int) -> plt.Figure:
    """Renders white light through stress `differences` (`[rows * supersample, columns * supersample] Scalar+`) in
    polariscopes passing `shares` of the charted light (`[n_views, ...] Scalar+`), side by side."""
    pixels = np.stack([charted_colours(differences, view, chart, wavelengths, supersample) for view in shares])
    return plate_figure(positions, pixels, outline_radius)


def charted_animation(positions: core.Planar, frames: Iterable[core.Scalar], shares: core.Scalar,
                      chart: tuple[np.ndarray, core.Scalar], wavelengths: np.ndarray, outline_radius: float,
                      supersample: int) -> Iterator[np.ndarray]:
    """Yields RGB frames of white light through the stress differences `frames` (`[rows * supersample, columns *
    supersample] Scalar+` each) in a polariscope passing `shares` of the charted light."""
    extent = window(positions)
    rows, columns = positions.shape[0] // supersample, positions.shape[1] // supersample
    figure, (ax,) = panels(1, (rows, columns))
    image = plate_image(ax, np.zeros((rows, columns, 3)), extent, outline_radius)
    try:
        for differences in frames:
            image.set_data(charted_colours(differences, shares, chart, wavelengths, supersample)[::-1])
            yield capture(figure)
    finally:
        plt.close(figure)


def chart_light(spectra: core.Scalar, wavelengths: np.ndarray) -> np.ndarray:
    """The linear light of white light transmitted in the proportions `spectra` (`[..., n_wavelengths] Scalar+`),
    light passing whole reading as one (`[..., 3]`)."""
    matching = colour_matching(wavelengths)                                     # [n_wavelengths, 3]
    white = matching.sum(axis=0) @ xyz_to_rgb.T                                 # [3]
    return exposure * (np.asarray(spectra.to_array()).real @ matching @ xyz_to_rgb.T) / white


def pile_view(extent: tuple[float, float, float, float], n_pixels: int) -> Camera:
    """A camera on the square `extent`, `n_pixels` a side."""
    left, right, bottom, top = extent
    middle = np.array([(left + right) / 2, (bottom + top) / 2])
    half = np.array([(right - left) / 2, (top - bottom) / 2])
    return Camera(real.x, real.y, 0 * real.x, 0 * real.x, 1.0, middle, half, n_pixels)


def drawable(value: core.Planar) -> core.Planar:
    """The same places in the renderer's real-coefficient context."""
    return real.context.extensor(value.gatype, np.asarray(value.kernel).real)


def box_outline(camera: Camera, lid: core.Scalar, half_width: float, pixels_per_mm: float) -> list:
    """Strokes outlining the box's floor and walls and its lid at height `lid` (`[] Scalar+`), drawn at
    `pixels_per_mm` just outside the planes the beads press on."""
    lid = float(np.asarray(lid.to_array()).real)
    outside = half_width + wall_width / 2
    corners = np.array([-outside, outside])
    box = (real.x.dual() * corners[[0, 0, 1, 1]]
           + real.y.dual() * np.array([lid + lid_width, -wall_width / 2, -wall_width / 2, lid + lid_width]))  # [4] Planar-
    lid_ends = real.x.dual() * corners + real.y.dual() * (lid + lid_width / 2)  # [2] Planar-
    return [simplices.strokes(box, Simplicial.chains([4]), outline_colour, wall_width * pixels_per_mm, camera),
            simplices.strokes(lid_ends, Simplicial.chains([2]), lid_colour, lid_width * pixels_per_mm, camera)]


def pile_animation(frames: Iterable[tuple], view: Camera, half_width: float) -> Iterator[np.ndarray]:
    """Yields RGB frames of a pile of beads in white light through `view`, between crossed polarizers on the left and
    parallel ones on the right, from `frames` of the linear light of each (`[rows, columns, 3]`) and the lid's
    height."""
    rows, columns = view.shape
    gap = np.zeros((rows, panel_gap, 3), dtype=np.uint8) + 255
    for crossed, parallel, lid in frames:
        box = box_outline(view, lid, half_width, columns / (2 * view.half[0]))
        drawn = [np.round(np.clip(drawing.composited([np.concatenate((encoded(light), np.ones((rows, columns, 1))), axis=-1),
                                                      *box])[..., :3], 0, 1) * 255).astype(np.uint8)
                 for light in (crossed, parallel)]
        yield np.concatenate((drawn[0], gap, drawn[1]), axis=1)
