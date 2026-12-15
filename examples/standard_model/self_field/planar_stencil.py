"""The planar Maxwell–Dirac update uses the four translation-invariant cell stencils on the torus.

Each electron cell belongs to the positive copy of planar.rest_parity. Left multiplication by
the charge plane commutes with that projection, so two real amplitudes per cell suffice. All
incidences use the potential along the edge between anchors, as in ChainMap.coboundary.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from numga import stack
from numga.backend.jax import JaxContext
from numga.chains import MultiChain
from numga.extensor import Extensor
from numga.topology import Cubical

from . import numerical, planar

ctx = JaxContext(planar.ga, np.float32, execution="sparse")
mv = ctx.multivector
Amplitude = (1 + mv.sa).gatype                                                  # Even+
metric = (mv.t >> Amplitude).dual_inverse()                                     # [] Amplitude- <- Amplitude+
reference = (1 + planar.rest_parity(planar.mv.scalar())) / np.sqrt(2.0)         # [] Electron+
Grid = tuple[Extensor, Extensor, Extensor, Extensor]
Edges = tuple[Extensor, Extensor]
State = tuple[Grid, Edges, Edges]


def shift(values: Extensor, axis: int, step: int) -> Extensor:
    """The neighbour at offset `step` along one periodic axis shares the other grid indices."""
    return jax.tree.map(lambda a: jnp.roll(a, -step, axis=axis), values)


def cells(chain: MultiChain, mesh: Cubical) -> Grid:
    """The vertex, two edges and face at each anchor occupy four equally shaped arrays."""
    edges = chain[1].batch().reshape(2, *mesh.shape)
    return (chain[0].batch().reshape(mesh.shape), edges[0], edges[1], chain[2].batch().reshape(mesh.shape))


def amplitudes(mesh: Cubical, electron: MultiChain) -> Grid:
    """The two quadratures along the unit reference spinor retain the positive copy of the electron."""
    first = planar.electron_metric(reference)
    second = planar.electron_metric(planar.mv.sa * reference)

    def amplitude(value: planar.Electron) -> Amplitude:
        return ctx.lower((first & value).select[0] + planar.mv.sa * (second & value).select[0])

    return tuple(map(amplitude, cells(electron, mesh)))


def on_grid(mesh: Cubical, state: planar.State) -> State:
    """The coupled fields share the four cell anchors and two edge directions on the torus."""
    electron, potential, electric = state

    def edges(value: planar.Scalar) -> Edges:
        both = ctx.lower(value.batch().reshape(2, *mesh.shape))
        return both[0], both[1]

    return amplitudes(mesh, electron), edges(potential), edges(electric)


def on_complex(state: State) -> planar.State:
    """Reconstructing the multichain gives the notebook's representation for comparison."""
    electron, potential, electric = state
    vertex, horizontal, vertical, face = (planar.ctx.lower(a) * reference for a in electron)

    def edges(pair: Edges) -> Extensor:
        return planar.ctx.lower(stack(pair).reshape(-1)).field()

    return (MultiChain(vertex.reshape(-1).field(), edges((horizontal, vertical)), face.reshape(-1).field()),
            edges(potential), edges(electric))


def curl(edges: Edges) -> Extensor:
    """The oriented boundary of each face runs along x, then y, then back along x and y."""
    horizontal, vertical = edges
    return shift(vertical, 0, 1) - vertical - shift(horizontal, 1, 1) + horizontal


def divergence(edges: Edges) -> Extensor:
    """Outgoing edges less incoming edges give the flux out of each vertex."""
    return sum(value - shift(value, axis, -1) for axis, value in enumerate(edges))


def longitudinal_potential(edges: Edges) -> Extensor:
    """The periodic Poisson solution gives the longitudinal potential in lattice units."""
    source = -divergence(edges)
    return mv.scalar(numerical._vertex_poisson_kernel(source.to_array(), 1.0)[..., None])


def subtract_gradient(edges: Edges, phi: Extensor) -> Edges:
    return tuple(edge - (shift(phi, axis, 1) - phi) for axis, edge in enumerate(edges))


def transverse(edges: Edges) -> Edges:
    """Subtracting the gradient leaves the divergence-free part of the edge field."""
    return subtract_gradient(edges, longitudinal_potential(edges))


def coulomb_gauge(state: State, spacing: float, charge: float) -> State:
    """Reset the phase accumulated under the static field without changing the electromagnetic fields.

    The phase difference between neighbouring anchors cancels the phase removed from their link.
    """
    electron, potential, electric = state
    phi = longitudinal_potential(potential)
    # The temporal-gauge control can accumulate hundreds of turns. Reduce the angle
    # before the finite-order rotor exponential, retaining the full link gradient.
    angle = jax.tree.map(lambda a: a - (2 * jnp.pi) * jnp.rint(a / (2 * jnp.pi)), charge * spacing * phi)
    turn = (angle * mv.sa).exp()
    return tuple(turn * u for u in electron), subtract_gradient(potential, phi), electric


def make_step(mesh: Cubical, spacing: float, mass: float, charge: float, dt: float, n_passes: int,
              well: MultiChain, sponge: planar.Scalar):
    """The midpoint iteration, edge current, field update and absorbing rim stay on the GPU between frames."""
    # The Dirac rest mass alternates with cell grade in the chosen copy.
    frequencies = tuple(ctx.lower(value) + parity * mass
                        for value, parity in zip(cells(well, mesh), (1, -1, -1, 1)))
    damping = ctx.lower((-dt * sponge.batch().reshape(2, *mesh.shape)).exp())

    def step(state: State, _):
        electron, potential, electric = state
        half = tuple(a - (0.5 * dt) * e for a, e in zip(potential, electric))
        link_x, link_y = ((charge * spacing * a * mv.sa).exp() for a in half)

        def rate(values: Grid) -> Grid:
            vertex, horizontal, vertical, face = values
            # Forward terms carry the far facet to this anchor. The adjoint carries the
            # coface back along the same edge with the reversed rotor.
            differences = (
                horizontal - shift(~link_x * horizontal, 0, -1) + vertical - shift(~link_y * vertical, 1, -1),
                link_x * shift(vertex, 0, 1) - vertex + shift(~link_y * face, 1, -1) - face,
                link_y * shift(vertex, 1, 1) - vertex - shift(~link_x * face, 0, -1) + face,
                link_x * shift(vertical, 0, 1) - vertical - link_y * shift(horizontal, 1, 1) + horizontal,
            )
            return tuple(mv.sa * u * w - derivative / spacing
                         for u, w, derivative in zip(values, frequencies, differences))

        def midpoint(_, trial):
            return tuple(start + (0.5 * dt) * change for start, change in zip(electron, rate(trial)))

        mid = jax.lax.fori_loop(0, n_passes, midpoint, electron)
        updated = tuple(start + dt * change for start, change in zip(electron, rate(mid)))
        # Every shifted incidence contributes exactly once to the current on its link.
        vertex, horizontal, vertical, face = mid
        flux = (
            (metric(horizontal) & (link_x * shift(vertex, 0, 1))) + (metric(face) & (link_x * shift(vertical, 0, 1))),
            (metric(vertical) & (link_y * shift(vertex, 1, 1))) - (metric(face) & (link_y * shift(horizontal, 1, 1))),
        )
        current = tuple(2 * charge / spacing**2 * f.select[0] for f in flux)
        magnetic = curl(half) / spacing
        circulation = (magnetic - shift(magnetic, 1, -1), shift(magnetic, 0, -1) - magnetic)
        field = tuple(e + dt * (b / spacing - j) for e, b, j in zip(electric, circulation, current))
        # Only the transverse increment is damped. The electrostatic field survives the rim.
        waves = transverse(field)
        loss = transverse(tuple((1 - damping[i]) * wave for i, wave in enumerate(waves)))
        next_electric = tuple(e - l for e, l in zip(field, loss))
        next_potential = tuple(a - (0.5 * dt) * e for a, e in zip(half, next_electric))
        return (updated, next_potential, next_electric), None

    @partial(jax.jit, static_argnums=(1,))
    def advance(state: State, n_steps: int) -> State:
        return jax.lax.scan(step, state, None, length=n_steps)[0]

    return advance
