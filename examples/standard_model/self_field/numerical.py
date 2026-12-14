"""Contained numerical helpers for the 3D self-interacting Maxwell–Dirac electron: periodic 3D FFT Poisson and
Helmholtz solves strictly in `float32` on GPU, and reduced `k x k` symmetric eigensolves on CPU."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from numga.chains import MultiChain
from numga.extensor import Extensor
from numga.topology import Cubical


def scalar_sqrt(value: Extensor) -> Extensor:
    """Elementwise non-negative square root of a `Scalar+` extensor strictly in `float32`."""
    return value.context.extensor(value.gatype, jnp.sqrt(jnp.maximum(jnp.asarray(value.kernel, dtype=jnp.float32), jnp.float32(0.0))))


def shift_multichain_x(cubical: Cubical, electron: MultiChain, shift_cells: int) -> MultiChain:
    """Periodically shifts a 3D `MultiChain` electron by `shift_cells` along the `x` axis (axis 0) in `float32`."""
    shape = cubical.shape
    n_v = cubical.n_vertices
    shifted = []
    for grade, chain in electron.items():
        n_kinds = cubical.n_elements[grade] // n_v
        arr = jnp.asarray(chain.batch().kernel, dtype=jnp.float32).reshape(n_kinds, *shape, 4)
        rolled = jnp.roll(arr, shift_cells, axis=1).reshape(n_kinds * n_v, 4)
        shifted.append(chain.context.extensor(chain.batch().gatype, rolled).field())
    return MultiChain(*shifted)


def stack_chains(items: list[MultiChain]) -> MultiChain:
    """Stacks a list of `MultiChain`s along a leading batch axis strictly in `float32`."""
    return MultiChain(*(
        items[0][g].context.extensor(
            items[0][g].batch().gatype,
            jnp.stack([jnp.asarray(it[g].batch().kernel, dtype=jnp.float32) for it in items], axis=0),
        ).field()
        for g in range(len(items[0]))
    ))


def unstack_chains(block: MultiChain, count: int) -> list[MultiChain]:
    """Splits a leading-batched `MultiChain` `[count]` into a list of single `MultiChain` states."""
    return [
        MultiChain(*(
            block[g].context.extensor(block[g].batch().gatype, block[g].batch().kernel[i]).field()
            for g in range(len(block))
        ))
        for i in range(count)
    ]


def concat_chains(blocks: list[MultiChain]) -> MultiChain:
    """Concatenates leading-batched `MultiChain` blocks along axis `0` in `float32`."""
    return MultiChain(*(
        blocks[0][g].context.extensor(
            blocks[0][g].batch().gatype,
            jnp.concatenate([b[g].batch().kernel for b in blocks], axis=0),
        ).field()
        for g in range(len(blocks[0]))
    ))


def scale_block(block: MultiChain, scales: Extensor) -> MultiChain:
    """Scales each state `i` in batched `MultiChain` `block` `[k]` by scalar `scales[i]` `[k]` in `float32`."""
    s = jnp.asarray(scales.kernel, dtype=jnp.float32).reshape(-1, 1, 1)
    return MultiChain(*(
        c.context.extensor(c.batch().gatype, s * c.batch().kernel).field()
        for _, c in block.items()
    ))


def mix_block(block: MultiChain, coeffs: jax.Array) -> MultiChain:
    """Forms `out[j] = sum_i coeffs[i, j] * block[i]` strictly in `float32` with `Precision.HIGHEST`."""
    c_f32 = jnp.asarray(coeffs, dtype=jnp.float32)
    return MultiChain(*(
        c.context.extensor(
            c.batch().gatype,
            jnp.einsum("ij,inc->jnc", c_f32, c.batch().kernel, precision=jax.lax.Precision.HIGHEST),
        ).field()
        for _, c in block.items()
    ))


@jax.jit
def block_gram(left: MultiChain, right: MultiChain) -> jax.Array:
    """Computes the `m x n` inner-product Gram matrix `<left[i], right[j]>` strictly in `float32` using
    `Precision.HIGHEST` GPU matmuls without broadcasting `[m, n, dof]` intermediates."""
    total = jnp.zeros((left[0].batch().kernel.shape[0], right[0].batch().kernel.shape[0]), dtype=jnp.float32)
    for (_, a), (_, b) in zip(left.items(), right.items()):
        fa = a.batch().kernel.reshape(a.batch().kernel.shape[0], -1)
        fb = b.batch().kernel.reshape(b.batch().kernel.shape[0], -1)
        total = total + jnp.matmul(fa, fb.T, precision=jax.lax.Precision.HIGHEST)
    return total


def _laplacian_eigs(shape: tuple[int, ...]) -> jax.Array:
    """Discrete periodic vertex Laplacian eigenvalues `4 * sum(sin^2(pi * k / N))` in `float32` for any dimension."""
    n_dim = len(shape)
    total = jnp.zeros(shape, dtype=jnp.float32)
    for axis, size in enumerate(shape):
        k = jnp.fft.fftfreq(size, dtype=jnp.float32) * jnp.float32(np.pi)
        view = [1] * n_dim
        view[axis] = size
        total = total + jnp.float32(4.0) * (jnp.sin(k).reshape(view) ** 2)
    return total


@partial(jax.jit, static_argnums=(1,))
def _vertex_poisson_kernel(arr: jax.Array, spacing: float) -> jax.Array:
    hat = jnp.fft.fftn(arr)
    lam = _laplacian_eigs(arr.shape) / jnp.float32(spacing ** 2)
    inv_lam = jnp.where(lam > jnp.float32(0.0), jnp.float32(1.0) / jnp.where(lam > 0.0, lam, jnp.float32(1.0)), jnp.float32(0.0))
    phi = jnp.fft.ifftn(hat * inv_lam).real.astype(jnp.float32)
    return phi - jnp.mean(phi)


@partial(jax.jit, static_argnums=(1,))
def _edge_poisson_kernel(arr: jax.Array, spacing: float) -> jax.Array:
    shape = arr.shape[1:]
    axes = tuple(range(1, arr.ndim))
    lam = _laplacian_eigs(shape) / jnp.float32(spacing ** 2)
    inv_lam = jnp.where(lam > jnp.float32(0.0), jnp.float32(1.0) / jnp.where(lam > 0.0, lam, jnp.float32(1.0)), jnp.float32(0.0))
    hat = jnp.fft.fftn(arr, axes=axes)
    sol = jnp.fft.ifftn(hat * inv_lam[None], axes=axes).real.astype(jnp.float32)
    return sol - jnp.mean(sol, axis=axes, keepdims=True)


def vertex_poisson(cubical: Cubical, spacing: float, rhs: Extensor) -> Extensor:
    """Solves `(d0^T * d0 / spacing^2) * phi = rhs` with zero mean on a periodic `Cubical` complex in `float32`."""
    arr = jnp.asarray(rhs.batch().kernel, dtype=jnp.float32).reshape(cubical.shape)
    phi = _vertex_poisson_kernel(arr, float(spacing))
    return rhs.context.extensor(rhs.batch().gatype, phi.reshape(-1, 1)).field()


def edge_poisson(cubical: Cubical, spacing: float, edge_rhs: Extensor) -> Extensor:
    """Solves `-laplacian(A_k) = edge_rhs_k` per edge axis on a periodic `Cubical` complex in `float32`."""
    n_dim = cubical.n_dim
    n_v = cubical.n_vertices
    arr = jnp.asarray(edge_rhs.batch().kernel, dtype=jnp.float32).reshape(n_dim, *cubical.shape)
    sol = _edge_poisson_kernel(arr, float(spacing))
    return edge_rhs.context.extensor(edge_rhs.batch().gatype, sol.reshape(n_dim * n_v, 1)).field()


def transverse_edges(cubical: Cubical, spacing: float, edges: Extensor) -> Extensor:
    """Helmholtz projection removing the discrete gradient part (`d0 * phi`) of an edge 1-cochain so `d0^T * edges == 0`."""
    div = (cubical.d[0].adjugate() * edges) / float(spacing)
    phi = vertex_poisson(cubical, spacing, div)
    return edges - (cubical.d[0] * phi) / float(spacing)


# Aliases kept for the 3D module.
vertex_poisson_3d = vertex_poisson
edge_poisson_3d = edge_poisson
transverse_edges_3d = transverse_edges


def subspace_eigh(matrix: np.ndarray, gram: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solves the small reduced `k x k` symmetric generalized eigenproblem `matrix @ c = lam * gram @ c` on CPU
    in `float64`, dropping any near-dependent basis directions below `1e-10` of the largest Gram eigenvalue."""
    mat = 0.5 * (np.asarray(matrix, dtype=np.float64) + np.asarray(matrix, dtype=np.float64).T)
    g = 0.5 * (np.asarray(gram, dtype=np.float64) + np.asarray(gram, dtype=np.float64).T)
    g_vals, g_vecs = np.linalg.eigh(g)
    keep = g_vals > max(float(g_vals[-1]) * 1e-10, 1e-12)
    whitener = g_vecs[:, keep] / np.sqrt(g_vals[keep])[None, :]
    reduced = whitener.T @ mat @ whitener
    reduced = 0.5 * (reduced + reduced.T)
    eigs, vecs = np.linalg.eigh(reduced)
    return eigs, whitener @ vecs
