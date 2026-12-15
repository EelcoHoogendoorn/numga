"""The dense stencil and the incidence maps give the same coupled update on a small torus."""

import jax
import numpy as np

from examples.standard_model.self_field import planar, planar_stencil as stencil
from numga.chains import MultiChain
from numga.topology import Cubical


def test_coupled_step():
    mesh = Cubical.torus((5, 6))
    spacing, mass, charge, dt = 0.8, 1.2, 1.1, 0.1
    well = planar.harmonic_well(mesh, spacing, mass, 0.3, 1.4)
    sponge = planar.radial_sponge(mesh, spacing, 1.0, 0.9)
    rng = np.random.default_rng(42)
    raw = MultiChain(*(planar.mv(planar.Electron, rng.standard_normal((n, 4), dtype=np.float32)).field()
                       for n in mesh.n_elements))
    electron = planar.normalize(planar.project_copy(raw))
    edges = rng.normal(0, 0.08, (2, mesh.n_elements[1], 1)).astype(np.float32)
    initial = electron, planar.mv.scalar(edges[0]).field(), planar.mv.scalar(edges[1]).field()
    reference = planar.make_evolver(mesh, spacing, mass, dt, 6)
    _, (expected, potential, electric) = reference(well, charge, initial, sponge, 1, 2, False)
    advance = stencil.make_step(mesh, spacing, mass, charge, dt, 6, well, sponge)
    state = stencil.on_grid(mesh, initial)
    compiled = advance.lower(state, 1)
    assert "f64" not in compiled.as_text()
    result = compiled.compile()(state)
    assert all(value.dtype == np.float32 for value in jax.tree.leaves(result))
    actual, a, e = stencil.on_complex(result)
    assert planar.inner(actual - expected, actual - expected) < 1e-7
    assert (a - potential).squared().sites.sum() < 1e-7
    assert (e - electric).squared().sites.sum() < 1e-7

    # A gauge change commutes with the step. Compare both paths in the same gauge.
    fixed = stencil.coulomb_gauge(state, spacing, charge)
    assert stencil.divergence(fixed[1]).abs().max() < 1e-5
    assert (stencil.curl(fixed[1]) - stencil.curl(state[1])).abs().max() < 1e-5
    left = stencil.coulomb_gauge(advance(fixed, 1), spacing, charge)
    right = stencil.coulomb_gauge(result, spacing, charge)
    for x, y in zip(jax.tree.leaves(left), jax.tree.leaves(right)):
        np.testing.assert_allclose(x, y, atol=1e-5)


def test_many_turns():
    """The frame readout must survive hundreds of turns of the electrostatic phase."""
    signs = np.zeros((5, 6, 1), dtype=np.float32)
    signs[1, 2], signs[3, 4] = 1, -1
    direction = stencil.mv.scalar(signs)
    phi = (200 * 2 * np.pi + 0.25) * direction
    potential = tuple(stencil.shift(phi, axis, 1) - phi for axis in range(2))
    one = (0 * direction * stencil.mv.sa).exp()
    fixed, _, _ = stencil.coulomb_gauge(((one,) * 4, potential, (0 * phi,) * 2), 1.0, 1.0)
    expected = (0.25 * direction * stencil.mv.sa).exp()
    error = fixed[0] - expected
    assert (stencil.metric(error) & error).select[0].max() < 1e-6
