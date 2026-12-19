"""Pictures of a single bound electron and its incident and outgoing fields."""

from __future__ import annotations

from collections.abc import Iterator

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from examples.util import charts
from examples.util.animation import save_figure, show_figure
from numga.topology import Cubical

from . import planar

# The same three orthonormal readings of the four vertex and face components
# apply to both experiments throughout the run.
rows = np.array([[-.44436067, -.47300336, -.58857864,  .48206493],
                 [-.29450170, -.72381157,  .51262623, -.35578075],
                 [ .58999010, -.31698397,  .34701960,  .65651370]], dtype="f")


def frames(grid: Cubical, spacing: float, states: Iterator[planar.State]) -> Iterator[np.ndarray]:
    """The two panels share a fixed exposure for the electron and the magnetic field."""
    n_pixels = 288
    zoom = n_pixels / (.65 * grid.shape[0])
    size = jnp.full((2,), zoom)

    def image(field, shift):
        offset = (n_pixels - (grid.shape[0] + shift)*zoom) / 2
        return jax.image.scale_and_translate(field, (n_pixels, n_pixels, *field.shape[2:]), (0, 1),
                                             size, jnp.full((2,), offset), method="cubic")

    @jax.jit
    @jax.vmap
    def read(electron, potential):
        magnetic = (grid.d[1] * potential) / spacing
        parts = []
        for field in (electron[0], electron[2]):
            value = field.batch().reshape(grid.shape)
            parts.append(value.select[0].to_array() + 1j*(-planar.mv.sa * value).select[0].to_array())
        return jnp.stack(parts), magnetic.batch().to_array().reshape(grid.shape)

    @jax.jit
    @jax.vmap
    def draw(orbital, magnetic):
        # The vertex is half a cell behind the centre of its face.
        readings = jnp.stack((orbital.real, orbital.imag), axis=-1)
        sites = jnp.concatenate((image(readings[0], 1), image(readings[1], 0)), axis=-1)
        electron = jnp.abs(jnp.matmul(sites, rows.T, precision=jax.lax.Precision.HIGHEST)) / .21
        field = image(magnetic, 0)
        grey = .52 * jnp.abs(field) / jnp.hypot(field, .008)
        rgb = (electron + grey[..., None])[:, ::-1].transpose(1, 0, 2)
        return jnp.rint(255*jnp.clip(rgb, 0, 1)).astype(jnp.uint8)

    previous = None
    gap = np.full((n_pixels, 4, 3), 24, dtype=np.uint8)
    for electron, potential, _ in states:
        orbital, magnetic = read(electron, potential)
        # A common phase is invisible in the density. Parallel transport
        # keeps the component colours steady as a stationary orbital turns.
        if previous is not None:
            overlap = (previous.conj() * orbital).sum(axis=(1, 2, 3))
            orbital *= jnp.exp(-1j*jnp.angle(overlap))[:, None, None, None]
        previous = orbital
        driven, free = np.asarray(draw(orbital, magnetic))
        yield np.concatenate((driven, gap, free), axis=1)


@charts.style()
def response(times: np.ndarray, ground: planar.Scalar, escaped: planar.Scalar, incident: float) -> None:
    """The ground shell gains population while energy leaves the well."""
    figure, (a, b) = charts.subplots(700, 248, ncols=2, layout="constrained")
    for weight, energy, label, colour in zip(ground.to_array().T, escaped.to_array().T,
                                            ("With pulse", "Without pulse"), ("#087f83", "#b45122")):
        a.plot(times, weight, label=label, color=colour)
        b.plot(times, energy, color=colour)
    b.axhline(incident, color=".4", linestyle="--", label="Incident pulse")
    a.set(ylabel="1s population", ylim=(-.02, 1.02))
    b.set(ylabel="Energy absorbed at the rim", ylim=(0, None))
    for axis in (a, b):
        axis.set(xlabel="Time")
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, loc="upper left")
    save_figure(figure, "stimulated_emission_response")
    show_figure(figure)
    plt.close(figure)
