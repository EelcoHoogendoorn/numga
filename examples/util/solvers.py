"""Orthogonal iterative linear and eigenvalue solvers on typed `numga` extensor states.

Separating generic conjugate-gradient linear solves, single-mode folded-spectrum minimization,
and multi-mode block LOBPCG from physical Hamiltonians keeps example `core.py` modules and
notebooks focused on geometric algebra and physics. Every routine operates identically on
`NumpyContext` and `JaxContext` (using `jax.lax.fori_loop` and compiled subspace kernels when
running on JAX).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import TypeVar

import numpy as np

from numga import concatenate, where
from numga.extensor import Extensor

State = TypeVar("State", bound=Extensor)
Potential = TypeVar("Potential")


def _is_jax(value: Extensor) -> bool:
    return getattr(value.context.xp, "__name__", "") == "jax.numpy"


_active_jax_key: tuple | None = None


def clear_caches(key: tuple | None = None) -> None:
    """Releases stale JAX compilation caches when switching between distinct grid or batch shapes
    so multi-stage scripts and notebooks stay within a bounded memory footprint."""
    global _active_jax_key
    if key is None or (_active_jax_key is not None and _active_jax_key != key):
        _lobpcg_subspace_kernels.cache_clear()
        import jax

        jax.clear_caches()
    _active_jax_key = key


def _run_loop(n_iterations: int, body: Callable, carry, state: Extensor):
    if _is_jax(state):
        import jax

        return jax.lax.fori_loop(0, n_iterations, body, carry)
    for iteration in range(n_iterations):
        carry = body(iteration, carry)
    return carry


# --- linear symmetric positive-definite conjugate gradient ----------------------------


def conjugate_gradient(
    apply_operator: Callable[[State], State],
    rhs: State,
    inner: Callable[[State, State], Extensor],
    n_iterations: int,
) -> State:
    """Solves `apply_operator(x) = rhs` for a symmetric positive-definite linear operator over
    `n_iterations` conjugate-gradient steps starting from `0 * rhs`."""
    solution = 0.0 * rhs
    residual = rhs - apply_operator(solution)
    direction = residual
    residual_squared = inner(residual, residual)

    def body(_, carry):
        cur_solution, cur_residual, cur_direction, cur_res_sq = carry
        applied = apply_operator(cur_direction)
        curvature = inner(cur_direction, applied).clip(1e-30, 1e30)
        active = cur_res_sq > 1e-28
        step_size = where(active, cur_res_sq / curvature, 0.0 * cur_res_sq)
        next_solution = cur_solution + step_size * cur_direction
        next_residual = cur_residual - step_size * applied
        next_res_sq = inner(next_residual, next_residual)
        beta = where(active, next_res_sq / cur_res_sq.clip(1e-28, 1e30), 0.0 * cur_res_sq)
        next_direction = next_residual + beta * cur_direction
        return next_solution, next_residual, next_direction, next_res_sq

    solution, _, _, _ = _run_loop(n_iterations, body, (solution, residual, direction, residual_squared), rhs)
    return solution


# --- single-mode folded-spectrum conjugate gradient / 2D Ritz -------------------------


def folded_cg_step(
    state: State,
    search_direction: State,
    previous_inner: Extensor,
    hamiltonian: Callable[[State], State],
    shift: float,
    precondition: Callable[[State], State],
    inner: Callable[[State, State], Extensor],
    project: Callable[[State], State],
    reset: float,
) -> tuple[State, State, Extensor]:
    """One preconditioned Polak-Ribiere conjugate-gradient step with exact two-dimensional Ritz
    line minimization on the folded symmetric operator `(hamiltonian - shift)^2`."""
    def apply_folded(vector: State) -> State:
        shifted = hamiltonian(vector) - shift * vector
        return hamiltonian(shifted) - shift * shifted

    folded_state = apply_folded(state)
    rayleigh = inner(state, folded_state)
    gradient = folded_state - rayleigh * state
    preconditioned = precondition(gradient)
    preconditioned = preconditioned - inner(state, preconditioned) * state
    gradient_inner = inner(gradient, preconditioned)
    beta = (1.0 - reset) * (gradient_inner / previous_inner.clip(1e-24, None)).clip(0.0, 2.0)
    direction = -preconditioned + beta * search_direction
    direction = direction - inner(state, direction) * state
    unit_direction = direction / inner(direction, direction).clip(1e-28, None).square_root()

    folded_direction = apply_folded(unit_direction)
    off_diagonal = inner(state, folded_direction)
    diagonal_step = inner(unit_direction, folded_direction)
    gap = diagonal_step - rayleigh
    discriminant = (gap * gap + 4.0 * off_diagonal * off_diagonal).clip(1e-28, None).square_root()
    cos_step = (0.5 * (1.0 + gap / discriminant)).clip(0.0, 1.0).square_root()
    sin_magnitude = (0.5 * (1.0 - gap / discriminant)).clip(0.0, 1.0).square_root()
    sin_step = where(off_diagonal > 0.0, -sin_magnitude, sin_magnitude)
    updated = project(cos_step * state + sin_step * unit_direction)
    return updated / inner(updated, updated).square_root(), direction, gradient_inner


def solve_folded_ground_state(
    hamiltonian: Callable[[State], State],
    initial_state: State,
    shift: float,
    inner: Callable[[State, State], Extensor],
    precondition: Callable[[State], State],
    project: Callable[[State], State],
    n_iterations: int,
    reset_interval: int,
) -> tuple[State, Extensor, Extensor]:
    """Minimizes `(hamiltonian - shift)^2` over `n_iterations` preconditioned conjugate-gradient
    Ritz steps and returns `(state, eigenvalue, residual)` for a fixed linear operator."""
    xp = initial_state.context.xp
    projected = project(initial_state)
    state = projected / inner(projected, projected).square_root()
    first = hamiltonian(state)
    state = state + 0.0 * project(first + hamiltonian(first))
    carry = (state, 0.0 * state, inner(state, state))

    def body(iteration, current):
        cur_state, direction, previous_inner = current
        reset = xp.where((iteration % reset_interval) == 0, 1.0, 0.0)
        return folded_cg_step(
            cur_state, direction, previous_inner, hamiltonian, shift, precondition, inner, project, reset,
        )

    state, _, _ = _run_loop(n_iterations, body, carry, state)
    image = hamiltonian(state)
    eigenvalue = inner(state, image)
    residual = image - eigenvalue * state
    return state, eigenvalue, inner(residual, residual).square_root()


def solve_self_consistent_ground_state(
    hamiltonian: Callable[[State, Potential], State],
    initial_state: State,
    initial_potential: Potential,
    update_potential: Callable[[State, Potential, float], Potential],
    shift: float,
    inner: Callable[[State, State], Extensor],
    precondition: Callable[[State], State],
    project: Callable[[State], State],
    n_iterations: int,
    reset_interval: int,
    mix: float,
) -> tuple[State, Extensor, Extensor]:
    """Minimizes `(hamiltonian(., potential) - shift)^2` with damped self-consistent potential
    updates `update_potential(state, potential, mix)` and returns `(state, eigenvalue, residual)`."""
    xp = initial_state.context.xp
    projected = project(initial_state)
    state = projected / inner(projected, projected).square_root()
    potential = update_potential(state, initial_potential, 1.0)
    first = hamiltonian(state, potential)
    state = state + 0.0 * project(first + hamiltonian(first, potential))
    carry = (state, 0.0 * state, inner(state, state), potential)

    def body(iteration, current):
        cur_state, direction, previous_inner, cur_potential = current
        reset = xp.where((iteration % reset_interval) == 0, 1.0, 0.0)
        step_mix = xp.where(iteration == 0, 1.0, mix)
        next_potential = update_potential(cur_state, cur_potential, step_mix)
        next_state, next_direction, next_inner = folded_cg_step(
            cur_state,
            direction,
            previous_inner,
            lambda vector: hamiltonian(vector, next_potential),
            shift,
            precondition,
            inner,
            project,
            reset,
        )
        return next_state, next_direction, next_inner, next_potential

    state, _, _, potential = _run_loop(n_iterations, body, carry, state)
    final_potential = update_potential(state, potential, 1.0)
    image = hamiltonian(state, final_potential)
    eigenvalue = inner(state, image)
    residual = image - eigenvalue * state
    return state, eigenvalue, inner(residual, residual).square_root()


# --- block subspace linear algebra and preconditioned real LOBPCG ---------------------


def inner_gram(left: Extensor, right: Extensor) -> Extensor:
    """Euclidean BLAS Gram matrix across two `[n_batch, ...]` extensor batches summed over every
    trailing spatial and blade axis (`[n_left, n_right] Scalar+`), accumulated and held in double
    whatever precision the batches are held in, as the reference accumulates its Gram matrices."""
    xp = left.context.xp
    left_flat = xp.asarray(left.kernel).reshape(left.shape[0], -1).astype(xp.float64)
    right_flat = xp.asarray(right.kernel).reshape(right.shape[0], -1).astype(xp.float64)
    gram = left_flat @ right_flat.T
    return left.context.with_dtype(np.float64).extensor(left.algebra.gatype.scalar(), gram[..., None])


def batch_norms(modes: Extensor) -> Extensor:
    """Euclidean L2 norm of each item in a `[n_modes, ...]` extensor batch (`[n_modes] Scalar+`),
    accumulated and held in double."""
    xp = modes.context.xp
    flat = xp.asarray(modes.kernel).reshape(modes.shape[0], -1).astype(xp.float64)
    norms = xp.sqrt(xp.clip(xp.sum(flat * flat, axis=-1), 0.0, None))
    return modes.context.with_dtype(np.float64).extensor(modes.algebra.gatype.scalar(), norms[..., None])


def held_as(scalars: Extensor, modes: Extensor) -> Extensor:
    """The small `scalars` (eigenvalues or norms, held in double) in the context and precision of the
    batch `modes` they are about to scale."""
    return modes.context.extensor(scalars.gatype, modes.context.xp.asarray(scalars.kernel).astype(modes.kernel.dtype))


def combine_batch(coefficients: Extensor, modes: Extensor) -> Extensor:
    """Linear combination of a `[n_in, ...]` extensor batch with `[n_in, n_out] Scalar+` column
    coefficients in one BLAS contraction (`[n_out, ...]`), the coefficients taking the batch's
    precision so that they never promote it (`block_solver.times` of the reference)."""
    xp = modes.context.xp
    modes_flat = xp.asarray(modes.kernel).reshape(modes.shape[0], -1)
    coeff_matrix = xp.asarray(coefficients.to_array()).astype(modes_flat.dtype)
    n_out = coeff_matrix.shape[1]
    combined = (coeff_matrix.T @ modes_flat).reshape((n_out,) + modes.kernel.shape[1:])
    return modes.context.extensor(modes.gatype, combined)


def symmetric_eigh(gram: Extensor) -> tuple[Extensor, Extensor]:
    """Ascending eigenvalues (`[n] Scalar+`) and column eigenvectors (`[n, n] Scalar+`) of a real
    symmetric scalar Gram matrix."""
    xp = gram.context.xp
    matrix = xp.asarray(gram.to_array(), dtype=xp.float64)
    symmetric = 0.5 * (matrix + matrix.T)
    eigenvalues, eigenvectors = xp.linalg.eigh(symmetric)
    return (
        gram.context.extensor(gram.gatype, eigenvalues[..., None]),
        gram.context.extensor(gram.gatype, eigenvectors[..., None]),
    )


def generalized_symmetric_eigh(
    hamiltonian_gram: Extensor,
    overlap_gram: Extensor,
    n_keep: int,
    overlap_floor: float,
) -> tuple[Extensor, Extensor]:
    """Lowest `n_keep` generalized eigenvalues and expansion coefficients of `H C = S C diag(E)`
    conditioned above `overlap_floor`."""
    xp = hamiltonian_gram.context.xp
    h_mat = xp.asarray(hamiltonian_gram.to_array(), dtype=xp.float64)
    s_mat = xp.asarray(overlap_gram.to_array(), dtype=xp.float64)
    h_sym = 0.5 * (h_mat + h_mat.T)
    s_sym = 0.5 * (s_mat + s_mat.T)

    s_vals, s_vecs = xp.linalg.eigh(s_sym)
    keep_mask = s_vals > overlap_floor
    inv_sqrt = xp.where(keep_mask, 1.0 / xp.sqrt(xp.where(keep_mask, s_vals, 1.0)), 0.0)
    transform = s_vecs * inv_sqrt[None, :]

    penalty = xp.where(keep_mask, 0.0, 1e12)
    h_orth = transform.T @ h_sym @ transform + xp.diag(penalty)
    h_orth = 0.5 * (h_orth + h_orth.T)
    evals, evecs = xp.linalg.eigh(h_orth)
    coeffs = transform @ evecs[:, :n_keep]
    ctx = hamiltonian_gram.context
    scalar_type = hamiltonian_gram.gatype
    return ctx.extensor(scalar_type, evals[:n_keep, None]), ctx.extensor(scalar_type, coeffs[..., None])


def orthonormal_transform(overlap_gram: Extensor, overlap_floor: float) -> Extensor:
    """Symmetric inverse square root (`[n, n] Scalar+`) of a positive-semidefinite overlap matrix
    conditioned above `overlap_floor`."""
    xp = overlap_gram.context.xp
    s_mat = xp.asarray(overlap_gram.to_array(), dtype=xp.float64)
    s_sym = 0.5 * (s_mat + s_mat.T)
    s_vals, s_vecs = xp.linalg.eigh(s_sym)
    keep_mask = s_vals > overlap_floor
    inv_sqrt = xp.where(keep_mask, 1.0 / xp.sqrt(xp.where(keep_mask, s_vals, 1.0)), 0.0)
    whiten = (s_vecs * inv_sqrt[None, :]) @ s_vecs.T
    return overlap_gram.context.extensor(overlap_gram.gatype, whiten[..., None])


def leading_svd(overlap: Extensor) -> tuple[Extensor, Extensor, Extensor]:
    """Leading left singular column, largest singular value, and leading right singular column of a
    real scalar overlap matrix."""
    xp = overlap.context.xp
    matrix = xp.asarray(overlap.to_array(), dtype=xp.float64)
    u_mat, s_vals, vh_mat = xp.linalg.svd(matrix, full_matrices=False)
    ctx = overlap.context
    scalar_type = overlap.gatype
    return (
        ctx.extensor(scalar_type, u_mat[:, :1, None]),
        ctx.extensor(scalar_type, s_vals[0:1]),
        ctx.extensor(scalar_type, vh_mat[:1, :].T[..., None]),
    )


def operator_matrix_eigh(
    apply_operator: Callable[[Extensor], Extensor],
    basis_modes: Extensor,
) -> tuple[Extensor, Extensor]:
    """Ascending real eigenvalues and typed eigenstates of any symmetric extensor operator
    `apply_operator` projected onto an orthonormal `basis_modes` batch."""
    if _is_jax(basis_modes):
        clear_caches(("eigh", basis_modes.shape, basis_modes.gatype))
    gram = inner_gram(basis_modes, apply_operator(basis_modes))
    eigenvalues, coefficients = symmetric_eigh(gram)
    return eigenvalues, combine_batch(coefficients, basis_modes)


# How often the operator is applied afresh to the carried modes, whose images the iteration otherwise carries by
# combination and which drift from them in single precision.
n_refresh = 8


@cache
def _lobpcg_subspace_kernels(n_block: int, n_trailing: int, use_jax: bool, residual_scale_floor: float, single: bool):
    """Compiled fixed-shape LOBPCG subspace kernels keyed by `(n_block, n_trailing, use_jax)` and the
    precision of the fields. Below the overlap floor a direction is dropped: in double at `1e-10` of an
    overlap of unit vectors, in single at `1e-6`, the square of the reference's `rank_tol`, since rounding
    in fields held in single precision leaves the overlap's small eigenvalues as noise near `1e-7`."""
    overlap_floor = 1e-6 if single else 1e-10
    span_floor = 1e-6 if single else 1e-8
    bc = (slice(None),) + (None,) * n_trailing

    def _jit(fn):
        if use_jax:
            import jax

            return jax.jit(fn)
        return fn

    @_jit
    def rayleigh(modes: Extensor, applied_modes: Extensor):
        evals, coeffs = symmetric_eigh(inner_gram(modes, applied_modes))
        rot_modes = combine_batch(coeffs, modes)
        rot_applied = combine_batch(coeffs, applied_modes)
        residuals = rot_applied - held_as(evals, rot_modes)[bc] * rot_modes
        rel_res = batch_norms(residuals) / evals.abs().clip(residual_scale_floor, None)
        return evals, rot_modes, rot_applied, residuals, rel_res

    @_jit
    def orthonormalize(modes: Extensor) -> Extensor:
        whiten = orthonormal_transform(inner_gram(modes, modes), overlap_floor)
        return combine_batch(whiten, modes)

    @_jit
    def project_and_normalize(target: Extensor, basis: Extensor) -> Extensor:
        perp = target - combine_batch(inner_gram(basis, target), basis)
        norms = batch_norms(perp).clip(1e-12, None)
        return perp / held_as(norms, perp)[bc]

    def _update(subspace: Extensor, applied_subspace: Extensor, dir_basis: Extensor, applied_dir: Extensor):
        _, coeffs = generalized_symmetric_eigh(
            inner_gram(subspace, applied_subspace), inner_gram(subspace, subspace), n_block, overlap_floor,
        )
        next_dir = combine_batch(coeffs[n_block:, :], dir_basis)
        next_applied_dir = combine_batch(coeffs[n_block:, :], applied_dir)
        dir_norms = held_as(batch_norms(next_dir).clip(1e-12, None), next_dir)
        return (
            combine_batch(coeffs, subspace),
            combine_batch(coeffs, applied_subspace),
            next_dir / dir_norms[bc],
            next_applied_dir / dir_norms[bc],
        )

    @_jit
    def update_two(modes, applied_modes, residual_block, applied_residual):
        return _update(
            concatenate((modes, residual_block), axis=0),
            concatenate((applied_modes, applied_residual), axis=0),
            residual_block,
            applied_residual,
        )

    @_jit
    def update_three(modes, applied_modes, residual_block, applied_residual, search, applied_search):
        return _update(
            concatenate((modes, residual_block, search), axis=0),
            concatenate((applied_modes, applied_residual, applied_search), axis=0),
            concatenate((residual_block, search), axis=0),
            concatenate((applied_residual, applied_search), axis=0),
        )

    @_jit
    def extract_signed(modes: Extensor, h_modes: Extensor, folded_modes: Extensor, shift: float):
        h2_modes = folded_modes + (2.0 * shift) * h_modes - (shift * shift) * modes
        span = concatenate((modes, h_modes), axis=0)
        h_span = concatenate((h_modes, h2_modes), axis=0)
        energies, coeffs = generalized_symmetric_eigh(
            inner_gram(span, h_span), inner_gram(span, span), 2 * n_block, span_floor,
        )
        eigenmodes = combine_batch(coeffs, span)
        h_eigenmodes = combine_batch(coeffs, h_span)
        residuals = batch_norms(h_eigenmodes - held_as(energies, eigenmodes)[bc] * eigenmodes)
        return energies, eigenmodes, residuals, batch_norms(eigenmodes)

    return rayleigh, orthonormalize, project_and_normalize, update_two, update_three, extract_signed


def lobpcg(
    apply_operator: Callable[[State], State],
    precondition: Callable[[State], State],
    initial_block: State,
    n_modes: int,
    max_iter: int,
    tol: float,
) -> tuple[Extensor, State, Extensor]:
    """Lowest `n_modes` eigenvalues (`[n_modes] Scalar+`), orthonormal eigenmodes (`[n_modes, ...]`),
    and relative residuals (`[n_modes] Scalar+`) of a symmetric positive-definite linear operator
    `apply_operator` solved by preconditioned real block LOBPCG."""
    n_block = initial_block.shape[0]
    use_jax = _is_jax(initial_block)
    if use_jax:
        clear_caches(("lobpcg", initial_block.shape, initial_block.gatype))
    rayleigh, orthonormalize, project_and_normalize, update_two, update_three, _ = (
        _lobpcg_subspace_kernels(n_block, initial_block.ndim - 1, use_jax, 1e-6, initial_block.kernel.dtype == np.float32)
    )
    modes = orthonormalize(precondition(initial_block))
    applied_modes = apply_operator(modes)
    eigenvalues, modes, applied_modes, residuals, rel_res = rayleigh(modes, applied_modes)

    if rel_res[:n_modes].max() >= tol and max_iter > 0:
        residual_block = orthonormalize(project_and_normalize(precondition(residuals), modes))
        applied_residual = apply_operator(residual_block)
        modes, applied_modes, search, applied_search = update_two(
            modes, applied_modes, residual_block, applied_residual,
        )
        eigenvalues, modes, applied_modes, residuals, rel_res = rayleigh(modes, applied_modes)

        for count in range(1, max_iter):
            if rel_res[:n_modes].max() < tol:
                break
            residual_block = orthonormalize(project_and_normalize(precondition(residuals), modes))
            applied_residual = apply_operator(residual_block)
            search = project_and_normalize(project_and_normalize(search, modes), residual_block)
            applied_search = apply_operator(search)
            modes, applied_modes, search, applied_search = update_three(
                modes, applied_modes, residual_block, applied_residual, search, applied_search,
            )
            if count % n_refresh == 0:
                applied_modes = apply_operator(modes)
            eigenvalues, modes, applied_modes, residuals, rel_res = rayleigh(modes, applied_modes)

    return eigenvalues[:n_modes], modes[:n_modes], rel_res[:n_modes]


def solve_shifted_modes(
    apply_operator: Callable[[State], State],
    precondition: Callable[[State], State],
    initial_block: State,
    shift: float,
    n_target: int,
    tol: float,
    max_iter: int,
) -> tuple[Extensor, State, Extensor, Extensor]:
    """Lowest-`|E - shift|` signed eigenpairs of a symmetric real extensor operator `apply_operator`
    solved by preconditioned block LOBPCG on `(H - shift)^2`, returning `(energies, eigenstates,
    residuals, mode_norms)`."""
    n_block = initial_block.shape[0]
    use_jax = _is_jax(initial_block)
    if use_jax:
        clear_caches(("shifted", initial_block.shape, initial_block.gatype))
    rayleigh, orthonormalize, project_and_normalize, update_two, update_three, extract_signed = (
        _lobpcg_subspace_kernels(n_block, initial_block.ndim - 1, use_jax, 1.0, initial_block.kernel.dtype == np.float32)
    )

    def apply_folded(states: State) -> State:
        shifted = apply_operator(states) - shift * states
        return apply_operator(shifted) - shift * shifted

    modes = orthonormalize(initial_block)
    applied_modes = apply_folded(modes)
    eigenvalues, modes, applied_modes, residuals, rel_res = rayleigh(modes, applied_modes)

    if rel_res[:n_target].max() >= tol and max_iter > 0:
        residual_block = orthonormalize(project_and_normalize(precondition(residuals), modes))
        applied_residual = apply_folded(residual_block)
        modes, applied_modes, search, applied_search = update_two(
            modes, applied_modes, residual_block, applied_residual,
        )
        eigenvalues, modes, applied_modes, residuals, rel_res = rayleigh(modes, applied_modes)

        for count in range(1, max_iter):
            if rel_res[:n_target].max() < tol:
                break
            residual_block = orthonormalize(project_and_normalize(precondition(residuals), modes))
            applied_residual = apply_folded(residual_block)
            search = project_and_normalize(project_and_normalize(search, modes), residual_block)
            applied_search = apply_folded(search)
            modes, applied_modes, search, applied_search = update_three(
                modes, applied_modes, residual_block, applied_residual, search, applied_search,
            )
            if count % n_refresh == 0:
                applied_modes = apply_folded(modes)
            eigenvalues, modes, applied_modes, residuals, rel_res = rayleigh(modes, applied_modes)

    # The signed energies are read from the operator applied afresh, never from images carried by combination.
    h_modes = apply_operator(modes)
    return extract_signed(modes, h_modes, apply_folded(modes), shift)
