"""Coverage test for a fermion whose mass is a direction on a compact sphere: the chart of a quark's carried modes against
the size of a winding."""

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from examples.standard_model.compactified_mass import core, render


def test_spectral_flow_chart_draws():
    mr = np.array([0.8, 1.93, 2.8])
    as_scalar = lambda arr: core.mv.scalar(jnp.asarray(arr, dtype=jnp.float32)[..., None])
    fig = render.spectral_flow_figure(
        mr,
        as_scalar([[0.5, -0.5, 0.9], [0.0, 0.0, 0.8], [-0.4, 0.4, 0.7]]),
        np.array([0, 0, 1]),
        np.array([[1.5, 0.6]]),
        mr,
        as_scalar([[0.95, -0.95], [0.9, -0.9], [0.88, -0.88]]),
        1.93,
    )
    plt.close(fig)
