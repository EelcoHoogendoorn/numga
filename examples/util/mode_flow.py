"""Exact modes of the leapfrog carried along a parameter, each by its own continuity, after
`geometric_calculus/discrete/halide/flow.py` (`Flow.to`), `discrete/halide/rollout.py` (`rollout_glide`, searching by
band-filtered rollouts) and `discrete/numpy/examples/sweeps.py` (`flow`).

A mode's identity is its index, fixed at the start and never sorted again by energy. Each step along the parameter
carries the modes by one fit over the carried modes and a search space: each mode's rollout filtered to a band about its
own energy, and its heading, the straight continuation of its path from a state about one step back. The fit weighs, for
every mode together, its residual under the step, the modes' mutual orthonormality in the product the step conserves
(soft), and each mode's distance from its heading. The heading pulls equally hard at every step, so as steps shrink the
residual wins and the heading chooses only inside a degeneracy, where the residual cannot. A step after which some
residual lies over its limit, the modes lie too far from orthonormal, two coupled modes have traded places, or a mode
bends far more sharply than it did before, is undone and halved, down to a 64th of a step; where even that fails, that
way of the sweep stops. A step whose residual is over its limit is first taken again with the band filter running
twice as long, up to a limit, since a longer rollout tells closer states apart. Each fit first turns the carried modes
among themselves by their best rotation, then fits the whole space with each search direction scaled by its curvature,
so that close pairs separate as readily as distant ones (`rotation_solve` and `precondition_fit` of the reference's
newest runs, `save_double_well_3d_sweep.py`).

The fields are real; the quarter turn `turn` in the plane of the phase acts as the imaginary unit, so a complex
coefficient `a + i b` on a field stands for `a` of it and `b` of its turn, and the products and fits are the
reference's complex ones, as in `exact_modes.step_modes`. A mode is one field; its turn is the same mode at another
phase. Everything below is a numerical escape: fields are packed as rows of the context's arrays, the small matrices are
NumPy's, and modes and energies go back as `MultiChain` and `Scalar+` of the fields' context.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
from scipy.linalg import expm, schur
from scipy.optimize import minimize

from numga.chains import ChainMap, MultiChain
from numga.extensor import Extensor


class Settings(NamedTuple):
    """The flow's settings, named as the reference's run scripts name them (`double_well_2d_eight_baseline.py`)."""

    span: float                 # the band filter's length, in periods of the level spacing
    span_limit: float           # a step left over the residual limit is first taken again with the filter twice as long, up to this
    margin: float               # each mode's band: its energy, plus or minus `margin` level spacings
    step_tol: float             # a step's rounds stop once every residual lies under this
    passes: int                 # passes of one round: filter, search space, fit
    rounds: int                 # rounds of one step, each heading from where the last left the modes
    progress: float             # the share by which a pass or round must beat the best to count
    patience: int               # passes or rounds in a row that may fail to beat the best
    rank_tol: float             # the share of the largest below which a search direction is dropped
    orth: float                 # the weight of mutual orthonormality in the fit
    heading: float              # the pull toward the heading, in the step's energy units (level spacing times step)
    fit_iterations: int         # the fit's iteration limit
    fit_target: float           # the fit stops once an iteration lowers it by less than this times `step_tol` squared
    residual_limit: float       # a step leaving a residual over this is halved
    orthogonality_limit: float  # a step leaving the modes further than this from orthonormal is halved
    coupling_floor: float       # two modes trading places, coupled by more than this share of the step, halve it
    trend: float                # a step in which a mode bends more than `trend` times its last bend ...
    trend_floor: float          # ... plus `trend_floor` is halved
    start_step: float           # the start, refitted in place, is pulled toward itself as if moved one `start_step`
    level_tol: float            # modes within this many level spacings of each other are one level, for the start guard
    guard_limit: float          # a start mode that may be mixed with a mode outside its level by more than this raises


class Packed(NamedTuple):
    """One step of the leapfrog and the quarter turn on fields packed as rows (`[n, dof]` arrays of the context), the
    product the step conserves between two blocks of rows (`conserved`), the rows combined by complex coefficients
    (`combined`), a weighted rollout of the step, and the resting half of the split as a mask on the packed components
    (`[dof]`: 1 resting, 0 moving)."""

    step: Callable[[Any], Any]
    turn: Callable[[Any], Any]
    pair: Callable[[Any, Any, Any, Any], Any]
    combine: Callable[[Any, np.ndarray], Any]
    rollout: Callable[[Any, np.ndarray], Any]
    resting: Any
    xp: Any


class Flowed(NamedTuple):
    """A flow along a parameter: the values taken, the halved ones among them (`[n_taken]`, increasing), the modes'
    energies (`[n_taken, k] Scalar+`) and residuals (`[n_taken, k] Scalar+`), the modes themselves (`[n_taken, k]
    MultiChain`, each mode one field, its index its identity), what was flagged or stopped, where two modes bounced
    (`[n_marks, 2]`, the value and the energy, `bounce_marks`), and the value at which each way that found no continuous
    path stopped, by its direction (`'up'` or `'down'`).

    A run whose flow stopped marks its pictures by `crash_label`, as a crashed simulation marks its animation."""

    values: np.ndarray
    energies: Extensor
    residuals: Extensor
    modes: MultiChain
    notes: list[str]
    bounces: np.ndarray
    stopped: dict[str, float]

    def at(self, requested: np.ndarray) -> Flowed:
        """The flow at the values of `requested` alone (`[n_requested]`, each a value it took), as a sweep's frames show it:
        the steps halved between them left out."""
        taken = np.isin(self.values, requested)
        return self._replace(values=self.values[taken], energies=self.energies[taken], residuals=self.residuals[taken],
                             modes=self.modes.map(lambda chain: chain[taken]))

    def index(self, value: float) -> int:
        """Where the flow took `value`, among the values it took."""
        return int(np.flatnonzero(self.values == value)[0])

    @property
    def crash_label(self) -> str:
        """The suffix of a picture's name: empty for a flow that went the whole way, else where each way stopped."""
        return "".join(f"_crashed_{direction}_at_{value:.4f}" for direction, value in sorted(self.stopped.items()))


# How many values' steps a flow keeps at hand: only where it stands and where it heads to are used again.
n_cached_steps = 4
# The band filter's window, the reference's (`Stepper.window`, "Kaiser 4: 2 passes where Hann takes 3").
kaiser_beta = 4.0


class NoContinuousPath(RuntimeError):
    """A step that even a 64th of cannot take continuously: a located failure of the solver."""


def compiled(
    template: MultiChain, step_of: Callable[[MultiChain, Any], MultiChain], split: ChainMap, turn: Extensor,
) -> Callable[[Any], Packed]:
    """The step `step_of(field, parameter)`, the quarter turn `turn` (left multiplication of every cell), the inner
    product the step conserves and complex combinations, on fields packed like `template`, as a function of the
    parameter (a tree of arrays of fixed shapes, the step's size among them). On a JAX context each is compiled once for
    the whole flow: a block of rows enters a compiled function padded with rows of zeros to the next power of two and
    leaves cut back to its own rows, so each function compiles once for each such size, however the number of rows
    changes from pass to pass. The split maps every packed component to plus or minus itself, so its resting half is a
    mask."""
    xp = template.context.xp
    resting = 0.5 * (1 + split(template.unpack(xp.ones(template.size))).pack())

    def step_rows(rows: Any, parameter: Any) -> Any:
        return step_of(template.unpack(rows), parameter).pack()

    def turn_rows(rows: Any) -> Any:
        return (turn * template.unpack(rows)).pack()

    def pair(X: Any, MX: Any, Y: Any, MY: Any) -> Any:
        # The moving halves paired directly, and each resting half with the other's one step on, averaged, accumulated in
        # double however the fields are held, as the reference accumulates its Gram matrices.
        X, MX, Y, MY, half = (A.astype(xp.float64) for A in (X, MX, Y, MY, resting))
        return (X * (1 - half)) @ Y.T + 0.5 * ((X * half) @ MY.T + (MX * half) @ Y.T)

    def combine(X: Any, real: Any, imaginary: Any) -> Any:
        # The small coefficients take the fields' precision: they never promote the block (`block_solver.times`).
        return real.T.astype(X.dtype) @ X + imaginary.T.astype(X.dtype) @ turn_rows(X)

    def accumulate(carry: tuple[Any, Any], weights: tuple[Any, Any], parameter: Any) -> tuple[Any, Any]:
        # One step of a rollout: the field weighed by its complex weight is added in, and the field steps on.
        (total, field), (real, imaginary) = carry, weights
        real, imaginary = real.astype(field.dtype), imaginary.astype(field.dtype)
        return total + real[:, None] * field + imaginary[:, None] * turn_rows(field), step_rows(field, parameter)

    if getattr(xp, "__name__", "") == "jax.numpy":
        import jax

        step_rows, turn_rows, pair, combine = jax.jit(step_rows), jax.jit(turn_rows), jax.jit(pair), jax.jit(combine)

        @jax.jit
        def chunk(carry: tuple[Any, Any], weights: tuple[Any, Any], parameter: Any) -> tuple[Any, Any]:
            # A chunk of a rollout compiled as one loop, once for each length of chunk.
            return jax.lax.scan(lambda inner, row: (accumulate(inner, row, parameter), None), carry, weights)[0]

        def padded(array: Any, axes: tuple[int, ...]) -> Any:
            # The array with zeros appended along `axes` up to the next power of two.
            return xp.pad(array, [(0, (1 << (n - 1).bit_length()) - n if axis in axes else 0) for axis, n in enumerate(array.shape)])

        def step_block(rows: Any, parameter: Any) -> Any:
            return step_rows(padded(rows, (0,)), parameter)[:rows.shape[0]]

        def turn_block(rows: Any) -> Any:
            return turn_rows(padded(rows, (0,)))[:rows.shape[0]]

        def pair_block(X: Any, MX: Any, Y: Any, MY: Any) -> Any:
            return pair(*(padded(A, (0,)) for A in (X, MX, Y, MY)))[:X.shape[0], :Y.shape[0]]

        def combine_block(X: Any, C: np.ndarray) -> Any:
            return combine(padded(X, (0,)), padded(xp.asarray(C.real), (0, 1)), padded(xp.asarray(C.imag), (0, 1)))[:C.shape[1]]
    else:
        def chunk(carry: tuple[Any, Any], weights: tuple[Any, Any], parameter: Any) -> tuple[Any, Any]:
            for row in zip(*weights):
                carry = accumulate(carry, row, parameter)
            return carry

        def combine_block(X: Any, C: np.ndarray) -> Any:
            return combine(X, C.real, C.imag)

        step_block, turn_block, pair_block = step_rows, turn_rows, pair

    def rollout(V: Any, weights: np.ndarray, parameter: Any) -> Any:
        # The rollout in chunks whose lengths are the powers of two that sum to its length: each length is compiled once
        # for the whole flow, however the rollout's length changes from value to value.
        carry, start = (0 * V, V), 0
        for bit in reversed(range(len(weights).bit_length())):
            if len(weights) & (1 << bit):
                rows = weights[start:start + (1 << bit)]
                carry = chunk(carry, (xp.asarray(rows.real), xp.asarray(rows.imag)), parameter)
                start += 1 << bit
        return carry[0]

    def at(parameter: Any) -> Packed:
        return Packed(
            lambda rows: step_block(rows, parameter), turn_block, pair_block, combine_block,
            lambda V, weights: rollout(V, weights, parameter), resting, xp,
        )

    return at


# --- products, in the conserved inner product and the plain one, the quarter turn as the imaginary unit ---
def conserved(maps: Packed, X: Any, MX: Any, Y: Any, MY: Any) -> np.ndarray:
    """`B(x, y)` between the rows of `X` and `Y` (`[m]`, `[n]`, with their steps `MX`, `MY`), the real product the step
    without a potential conserves (`block_solver.conserved`): the moving halves paired directly, and each resting half
    with the other's one step on, averaged (`[m, n]`)."""
    return np.asarray(maps.pair(X, MX, Y, MY), dtype=float)


def hermitian(maps: Packed, X: Any, MX: Any, Y: Any, MY: Any) -> np.ndarray:
    """The complex product `h(x, y) = B(x, y) + i B(turn x, y)` between the rows of `X` and `Y` (`[m, n]`), conjugate
    linear in `x`: `h(turn x, y) == -i h(x, y)`."""
    return conserved(maps, X, MX, Y, MY) + 1j * conserved(maps, maps.turn(X), maps.turn(MX), Y, MY)


def hermitian_dots(maps: Packed, X: Any, MX: Any, Y: Any, MY: Any) -> np.ndarray:
    """`h(x_k, y_k)` row by row (`[k]`)."""
    def real(X: Any, MX: Any) -> np.ndarray:
        # Accumulated in double however the fields are held.
        X, MX, Ys, MYs, half = (A.astype(maps.xp.float64) for A in (X, MX, Y, MY, maps.resting))
        total = (X * (1 - half) * Ys).sum(axis=-1) + 0.5 * ((X * half * MYs).sum(axis=-1) + (MX * half * Ys).sum(axis=-1))
        return np.asarray(total, dtype=float)

    return real(X, MX) + 1j * real(maps.turn(X), maps.turn(MX))


def plain_dots(maps: Packed, X: Any, Y: Any) -> np.ndarray:
    """The plain complex product `conj(x_k) . y_k` row by row, every component paired with itself (`[k]`)."""
    double = maps.xp.float64
    return (np.asarray((X.astype(double) * Y.astype(double)).sum(axis=-1), dtype=float)
            + 1j * np.asarray((maps.turn(X).astype(double) * Y.astype(double)).sum(axis=-1), dtype=float))


def norms(maps: Packed, X: Any) -> np.ndarray:
    """The plain size of each row (`[k]`)."""
    return np.asarray(maps.xp.linalg.norm(X.astype(maps.xp.float64), axis=-1), dtype=float)


def combined(maps: Packed, X: Any, C: np.ndarray) -> Any:
    """The rows `X` (`[n]`) combined by the complex coefficients `C` (`[n, k]`): `a + i b` takes `a` of a row and `b`
    of its turn (`[k]` rows)."""
    return maps.combine(X, C)


def scaled(maps: Packed, X: Any, z: np.ndarray) -> Any:
    """Each row of `X` times its own complex number `z` (`[k]`)."""
    return maps.xp.asarray(z.real, dtype=X.dtype)[:, None] * X + maps.xp.asarray(z.imag, dtype=X.dtype)[:, None] * maps.turn(X)


def energies(mu: np.ndarray, step: float) -> np.ndarray:
    """A step's eigenvalue, a turn of the phase by `theta` per step, as the energy `2 sin(theta / 2) / step`
    (`block_solver.energies`)."""
    return 2 / step * np.sin(-np.angle(mu) / 2)


def residuals(maps: Packed, V: Any, MV: Any, step: float) -> tuple[np.ndarray, np.ndarray, Any]:
    """Each row's own residual `|M v - mu v| / |v|`, `mu` its Rayleigh quotient in the conserved product, the step's
    eigenvalue `mu`, and `M M V` (`rollout.residuals`)."""
    MMV = maps.step(MV)
    mu = hermitian_dots(maps, V, MV, MV, MMV) / hermitian_dots(maps, V, MV, V, MV)
    return norms(maps, MV - scaled(maps, V, mu)) / norms(maps, V), mu, MMV


def orthonormal_by_product(maps: Packed, F: Any, MF: Any) -> tuple[Any, Any]:
    """The rows nearest `F` that are orthonormal in the conserved product, `F G^-1/2`, twice, and their step
    (`block_solver.conserved_orthonormal`)."""
    for _ in range(2):
        G = hermitian(maps, F, MF, F, MF)
        lam, W = np.linalg.eigh(0.5 * (G + G.conj().T))
        T = (W / np.sqrt(lam)) @ W.conj().T
        F, MF = combined(maps, F, T), combined(maps, MF, T)
    return F, MF


def significant(maps: Packed, F: Any, MF: Any, rank_tol: float) -> tuple[Any, Any]:
    """A basis of the significant part of the span of `F`, orthonormal in the conserved product: the directions of
    `h(F, F)` above `rank_tol ** 2` of the largest (`block_solver.significant`), and their step."""
    G = hermitian(maps, F, MF, F, MF)
    lam, W = np.linalg.eigh(0.5 * (G + G.conj().T))
    keep = lam > max(rank_tol ** 2, 1e-12) * lam[-1]
    T = W[:, keep] / np.sqrt(lam[keep])
    return orthonormal_by_product(maps, combined(maps, F, T), combined(maps, MF, T))


def orthogonality(maps: Packed, V: Any) -> float:
    """How far the rows of `V`, each brought to unit size, lie from orthonormal in the conserved product: the largest
    entry of `|h(V, V) - I|` (`block_solver.orthogonality`)."""
    MV = maps.step(V)
    sizes = np.sqrt(np.abs(hermitian_dots(maps, V, MV, V, MV)))
    unit = maps.xp.asarray(1 / sizes, dtype=V.dtype)[:, None]
    return float(np.abs(hermitian(maps, unit * V, unit * MV, unit * V, unit * MV) - np.eye(len(sizes))).max())


# --- the band filter ---
def band_weights(bands: np.ndarray, n_steps: int, step: float) -> np.ndarray:
    """The weights (`[2 n_steps + 2, k]`, complex) that sum a rollout of `2 n_steps + 1` steps into each column's own
    band (`bands`, `[k, 2]` energies), flat over the band, under the reference's Kaiser window of `kaiser_beta`, with the
    factor `M - I` that removes the static states folded in (`Stepper.weights` and `Stepper.filtered`): `w(n) = 1/2pi
    int_band e^{-i n theta} / (e^{i theta} - 1) d theta`, and `w'(m) = w(m - 1) - w(m)`."""
    n = np.arange(-n_steps, n_steps + 1)
    window = np.kaiser(2 * n_steps + 3, kaiser_beta)[n_steps + 1 + np.abs(n)]
    columns = []
    for band in bands:
        # The energies as the leapfrog's own frequencies; a mode turns by `-energy * step` per step.
        frequencies = 2 / step * np.arcsin(step * np.asarray(band) / 2)
        a, b = -frequencies[1] * step, -frequencies[0] * step
        points = int(min(4096, 64 + 8 * n_steps * (b - a)))
        theta = a + (b - a) * (np.arange(points) + 0.5) / points
        columns.append(window * (np.exp(-1j * np.outer(n, theta)) / (np.exp(1j * theta) - 1)).mean(1) * (b - a) / (2 * np.pi))
    weights = np.stack(columns, axis=1)                                       # [2 n_steps + 1, k]
    zeros = np.zeros((1, weights.shape[1]))
    return np.concatenate([zeros, weights]) - np.concatenate([weights, zeros])


# --- one step: the joint fit (`rollout.rollout_glide`) ---
def step_gram(maps: Packed, W: Any, MW: Any, MMW: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`S = h(W, W)`, `T = h(W, M W)` and `A = h(M W, M W)` for a space `W`, `A` as the part of `M W` inside the space
    plus the part outside it, so that a combination's residual is a sum of squares (`rollout.step_gram`)."""
    S = hermitian(maps, W, MW, W, MW)
    T = hermitian(maps, W, MW, MW, MMW)
    H = np.linalg.solve(S, T)
    Z, MZ = MW - combined(maps, W, H), MMW - combined(maps, MW, H)
    A = T.conj().T @ H + hermitian(maps, Z, MZ, Z, MZ)
    return S, T, 0.5 * (A + A.conj().T)


def joint_terms(S: np.ndarray, T: np.ndarray, A: np.ndarray, target: np.ndarray, weight: float, orth: float) -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
    """The joint objective of the carried modes' coefficients `C` (`[n, k]`) in a space with products `S`, `T`, `A`
    (`step_gram`), and its gradient in `conj(C)` (`rollout.joint_terms`): per mode its residual at its best eigenvalue
    `|M v|^2 - |h(v, M v)|^2 / |v|^2`, plus `weight |v - t|^2`, its distance from its heading `t` (`target`, `[n, k]`),
    plus `orth^2 |C^H S C - I|^2`."""
    TH, identity = T.conj().T, np.eye(target.shape[1])

    def evaluate(C: np.ndarray) -> tuple[float, np.ndarray]:
        SC, TC, THC, AC = S @ C, T @ C, TH @ C, A @ C
        s = np.einsum("aj,aj->j", C.conj(), SC).real
        a = np.einsum("aj,aj->j", C.conj(), AC).real
        q = np.einsum("aj,aj->j", C.conj(), TC)
        D = C - target
        SD = S @ D
        M = C.conj().T @ SC - identity
        value = float(np.sum(a - np.abs(q) ** 2 / s) + weight * np.einsum("aj,aj->j", D.conj(), SD).real.sum() + orth ** 2 * np.sum(np.abs(M) ** 2))
        gradient = (AC - (q.conj()[None, :] * TC + q[None, :] * THC) / s[None, :] + (np.abs(q) ** 2 / s ** 2)[None, :] * SC
                    + weight * SD + 2 * orth ** 2 * SC @ M)
        return value, gradient

    return evaluate


def rotation_fit(S: np.ndarray, T: np.ndarray, A: np.ndarray, target: np.ndarray, weight: float, orth: float, iterations: int, decrease: float) -> np.ndarray:
    """The carried modes' best rotation among themselves (`S`, `T`, `A` and the heading's coordinates `target`, all of
    their own span): `U = exp(K)`, `K` anti-Hermitian, lowering the joint objective from `U = I`, by Newton steps along
    rotations preconditioned pair by pair in the Schur basis of the span's step, the curvature of turning mode `i` into
    mode `j` taken as `|mu_i - mu_j|^2` plus the pull, so that a close pair converges as fast as a distant one. A step
    counts only if it lowers the objective by more than `decrease`: inside an exactly degenerate group a step driven by
    rounding would turn its members by a real angle for nothing, a kink in their lines (`rollout.rotation_fit`)."""
    k = S.shape[0]
    w, E = np.linalg.eigh(0.5 * (S + S.conj().T))
    half = (E / np.sqrt(w)) @ E.conj().T
    R, Q = schur(half @ T @ half, output="complex")
    mu = np.diag(R)
    H = np.abs(mu[:, None] - mu[None, :]) ** 2 + weight + np.finfo(float).tiny
    U = np.eye(k, dtype=np.complex128)
    evaluate = joint_terms(S, T, A, target, weight, orth)
    value, G = evaluate(U)
    for _ in range(iterations):
        D = U.conj().T @ G
        K = -Q @ ((Q.conj().T @ (D - D.conj().T) @ Q) / H) @ Q.conj().T
        for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
            trial = U @ expm(scale * K)
            trial_value, trial_G = evaluate(trial)
            if trial_value < value - decrease:
                break
        else:
            return U
        U, value, G = trial, trial_value, trial_G
    return U


def preconditioned_objective(S: np.ndarray, T: np.ndarray, A: np.ndarray, target: np.ndarray, weight: float, orth: float, C0: np.ndarray, iterations: int, decrease: float, mu: np.ndarray) -> np.ndarray:
    """The joint objective fitted by L-BFGS on the real and imaginary parts with its exact gradient, from `C0`, the
    coefficients on the search directions (the rows after the `k` carried modes) taken in the Schur basis of the step on
    those directions and each scaled by the objective's curvature for its mode along it, `|theta_i - mu_j|^2` plus the
    direction's own residual squared plus the pull (`theta_i` its eigenvalue, `mu_j` the mode's), so that a mode
    separates from a partner reached through the search directions as readily as from a distant state; it stops once an
    iteration lowers the objective by less than `decrease` (`rollout.preconditioned_objective`)."""
    n, k = C0.shape
    w, E = np.linalg.eigh(0.5 * (S[k:, k:] + S[k:, k:].conj().T))
    half = (E / np.sqrt(w)) @ E.conj().T
    R, Z = schur(half @ T[k:, k:] @ half, output="complex")
    L = half @ Z
    inverse = Z.conj().T @ ((E * np.sqrt(w)) @ E.conj().T)
    theta = np.diag(R)
    own = np.maximum(np.real(np.einsum("ai,ab,bi->i", L.conj(), A[k:, k:], L)) - np.abs(theta) ** 2, 0.0)
    scale = 1 / np.sqrt(np.abs(theta[:, None] - mu[None, :]) ** 2 + own[:, None] + weight + np.finfo(float).tiny)
    LH = L.conj().T
    evaluate = joint_terms(S, T, A, target, weight, orth)

    def unpack(x: np.ndarray) -> np.ndarray:
        C = (x[:n * k] + 1j * x[n * k:]).reshape(n, k)
        C[k:] = L @ (C[k:] * scale)
        return C

    def objective(x: np.ndarray) -> tuple[float, np.ndarray]:
        value, gradient = evaluate(unpack(x))
        gradient[k:] = scale * (LH @ gradient[k:])
        return value, 2 * np.concatenate([gradient.real.ravel(), gradient.imag.ravel()])

    Y0 = C0.astype(np.complex128)
    Y0[k:] = (inverse @ Y0[k:]) / scale
    result = minimize(objective, np.concatenate([Y0.real.ravel(), Y0.imag.ravel()]), jac=True, method="L-BFGS-B",
                      options=dict(maxiter=iterations, gtol=0.0, ftol=decrease))
    return unpack(result.x)


def glide(maps: Packed, X: Any, heading: Any, step: float, spacing: float, settings: Settings) -> tuple[np.ndarray, np.ndarray, Any]:
    """The modes `X` (`[k]` rows) carried to the step `maps` by passes of the joint fit, each pulled toward its own row
    of `heading`: each pass filters every mode to its band, builds the search space from the filtered modes and the
    heading outside the modes' own span, and fits; the pass with the least largest residual is kept. Returns the
    energies, residuals and modes."""
    unit = maps.xp.asarray(1 / np.sqrt(np.abs(hermitian_dots(maps, X, maps.step(X), X, maps.step(X)))), dtype=X.dtype)[:, None]
    V = unit * X
    MV = maps.step(V)
    M_heading = maps.step(heading)
    n_steps = int(settings.span / (spacing * step))
    weight = (settings.heading * spacing * step) ** 2
    history, best = [], None
    for count in range(settings.passes + 1):
        r, mu, MMV = residuals(maps, V, MV, step)
        history.append(float(r.max()))
        if best is None or history[-1] < best[0].max():
            best = (r, mu, V)
        stalled = count > settings.patience and min(history[-settings.patience:]) > (1 - settings.progress) * min(history[:-settings.patience])
        if history[-1] <= settings.step_tol or count == settings.passes or stalled:
            break
        e = energies(mu, step)
        bands = np.stack([e - settings.margin * spacing, e + settings.margin * spacing], axis=1)
        found = maps.rollout(V, band_weights(bands, n_steps, step))
        extra = maps.xp.concatenate([found, heading])
        M_extra = maps.xp.concatenate([maps.step(found), M_heading])
        # The search directions are what the carried modes do not span, projected out twice; the modes stay as they are.
        S_carried = hermitian(maps, V, MV, V, MV)
        for _ in range(2):
            C = np.linalg.solve(S_carried, hermitian(maps, V, MV, extra, M_extra))
            extra, M_extra = extra - combined(maps, V, C), M_extra - combined(maps, MV, C)
        P, MP = significant(maps, extra, M_extra, settings.rank_tol)
        W, MW = maps.xp.concatenate([V, P]), maps.xp.concatenate([MV, MP])
        S, T, A = step_gram(maps, W, MW, maps.xp.concatenate([MMV, maps.step(MP)]))
        target = np.linalg.solve(S, hermitian(maps, W, MW, heading, M_heading))
        # The carried modes' best rotation among themselves first, then the whole fit from it.
        k = V.shape[0]
        decrease = settings.fit_target * settings.step_tol ** 2
        U = rotation_fit(S[:k, :k], T[:k, :k], A[:k, :k], target[:k], weight, settings.orth, settings.fit_iterations, decrease)
        C = preconditioned_objective(S, T, A, target, weight, settings.orth, np.eye(W.shape[0], k) @ U, settings.fit_iterations, decrease, mu)
        V, MV = combined(maps, W, C), combined(maps, MW, C)
        unit = maps.xp.asarray(1 / np.sqrt(np.abs(hermitian_dots(maps, V, MV, V, MV))), dtype=V.dtype)[:, None]
        V, MV = unit * V, unit * MV
    r, mu, V = best
    return energies(mu, step), r, V


def settle(maps: Packed, X: Any, anchor: Any, step: float, spacing: float, settings: Settings) -> tuple[np.ndarray, np.ndarray, Any]:
    """The modes `X` to this step in rounds of `glide`: the first heading toward `anchor`, each later one toward where
    the last left the modes, until every residual is under `step_tol` or `patience` rounds in a row do not beat the
    best by `progress`, at most `rounds`; the best round is kept (`Flow._settle`)."""
    history, best = [], None
    for _ in range(settings.rounds):
        E, r, V = glide(maps, X, anchor, step, spacing, settings)
        history.append(float(r.max()))
        if best is None or history[-1] < best[1].max():
            best = (E, r, V)
        X, anchor = V, V
        stalled = len(history) > settings.patience and min(history[-settings.patience:]) > (1 - settings.progress) * min(history[:-settings.patience])
        if history[-1] <= settings.step_tol or stalled:
            break
    return best


# --- checks of a step ---
def accelerations(maps: Packed, A: Any, B: Any, C: Any, before: float, after: float) -> np.ndarray:
    """Each mode's bend in the space of fields at `B`: the second divided difference of its unit states `A`, `B`, `C`
    at parameter distances `before` and `after`, `A` and `C` first turned to `B`'s phase (`sweeps.accelerations`)."""

    def unit(X: Any) -> Any:
        return X / maps.xp.asarray(norms(maps, X), dtype=X.dtype)[:, None]

    A, B, C = unit(A), unit(B), unit(C)

    def aligned(X: Any) -> Any:
        return scaled(maps, X, np.exp(-1j * np.angle(plain_dots(maps, B, X))))

    second = 2 * aligned(A) / (before * (before + after)) - 2 * B / (before * after) + 2 * aligned(C) / (after * (before + after))
    return norms(maps, second)


def coupled_crossing(old: Packed, new: Packed, before: tuple, after: tuple, coupling_floor: float) -> tuple[str, tuple[int, int]] | None:
    """Whether the step from `before` (modes, energies, residuals, the step's size) under the step `old` to `after` under `new` passed
    two modes the step couples trading places (`sweeps.coupled_crossings`): a pair whose energies are told apart at both
    ends, by more than their residuals over the step, and swap order, coupled by more than `coupling_floor` of the
    step's own size once the pair is unmixed by the Schur vectors of the old step on their span. A bounce keeps its two
    lines apart, so a pair that trades places is a bounce the step did not resolve (or an exact crossing, which the
    coupling below the floor tells apart). Returns why and the pair, or None."""
    (A, ea, ua, step_a), (_, eb, ub, step_b) = before, after
    da, db = ea[:, None] - ea[None, :], eb[:, None] - eb[None, :]
    # Each energy is uncertain by its mode's residual over the step's size, at both ends.
    told_apart = (np.abs(da) > (ua[:, None] + ua[None, :]) / step_a) & (np.abs(db) > (ub[:, None] + ub[None, :]) / step_b)
    pairs = np.argwhere(np.triu((np.sign(da) != np.sign(db)) & told_apart, 1))
    if not len(pairs):
        return None
    MA = old.step(A)
    D = new.step(A) - MA
    sizes = np.abs(hermitian_dots(old, A, MA, A, MA))
    scale = float((np.abs(hermitian_dots(old, A, MA, D, old.step(D))) / sizes).max())
    for i, j in pairs:
        Q, MQ = orthonormal_by_product(old, A[np.array([i, j])], MA[np.array([i, j])])
        _, U = schur(hermitian(old, Q, MQ, MQ, old.step(MQ)), output="complex")
        R, MR = combined(old, Q, U), combined(old, MQ, U)
        DR = new.step(R) - MR
        coupling = float(np.abs(hermitian(old, R, MR, DR, old.step(DR))[0, 1]))
        if coupling > coupling_floor * scale:
            return f"modes {i}/{j} coupled ({coupling / scale:.0e} of the step) and trading places within the step", (int(i), int(j))
    return None


def level_spacing(energies: Extensor, lower: np.ndarray, upper: np.ndarray) -> float:
    """The spacing of the levels of the states at `lower` and at `upper` among `energies` (`[n] Scalar+`), the difference
    of their mean energies, as the number that sets a flow's band filter and the pull of its heading."""
    return float(np.asarray((energies[upper].mean() - energies[lower].mean()).to_array()))


def start_guard(energies: np.ndarray, residuals: np.ndarray, step: float, spacing: float, settings: Settings) -> np.ndarray:
    """How far each start mode can be mixed with a near neighbour, at most its residual over its gap to the nearest mode
    outside its own level (those within `level_tol` spacings of it, any combination of which is a mode), the gap as a
    phase per step like the residual (`sweep_runs.start_guard`). A start with a bound over `guard_limit` holds mixtures
    of near neighbours, not their states, and raises. Returns the bounds (`[k]`)."""
    apart = np.abs(energies[:, None] - energies[None, :])
    gaps = np.where(apart > settings.level_tol * spacing, apart, np.inf).min(axis=1)
    bounds = residuals / (gaps * step)
    print(f"start guard: largest mixing bound {bounds.max():.1e} (mode {int(bounds.argmax())}; limit {settings.guard_limit})", flush=True)
    mixed = np.flatnonzero(bounds > settings.guard_limit)
    if len(mixed):
        raise ValueError(f"start guard: modes {mixed.tolist()} may be mixed with a near neighbour beyond {settings.guard_limit}: start where they are split, or converge the start further")
    return bounds


# --- the flow along the parameter (`sweeps.flow`, `Flow.to`) ---
class Carried(NamedTuple):
    """Where the flow stands: the parameter, the step's size there, the modes (`[k]` rows, their moving halves held half
    that step on), their energies and residuals, and the states kept for the heading, oldest first."""

    value: float
    step: float
    modes: Any
    energies: np.ndarray
    residuals: np.ndarray
    history: list


def restaggered(maps: Packed, X: Any, energies: np.ndarray, before: float, after: float) -> Any:
    """The modes `X` (`[k]` rows, of `energies`) held at the step `before`, their moving halves turned to where the step
    `after` holds them: a mode's moving half lies half a step on, by half its turn per step, `2 arcsin(step E / 2)`
    (`rollout_glide`, restaggering the carried modes and their heading)."""
    def phase(step: float) -> np.ndarray:
        return 2 * np.arcsin(step * energies / 2)

    return X * maps.resting + scaled(maps, X * (1 - maps.resting), np.exp(-0.5j * (phase(after) - phase(before))))


def kept(history: list) -> list:
    """The states kept for the heading: the newest, and going back each one at least twice as far from the newest as the
    one kept after it (`Flow._kept`)."""
    newest = history[-1][0]
    chosen, reach = [history[-1]], 0.0
    for value, modes in reversed(history[:-1]):
        if abs(newest - value) >= 2 * reach:
            chosen.append((value, modes))
            reach = abs(newest - value)
    return chosen[::-1]


def carried_to(maps: Packed, carried: Carried, value: float, step: float, spacing: float, settings: Settings) -> Carried:
    """The modes carried from where they stand to `value` under the step `maps`, heading along the straight line
    through their state now and a kept state at least one step back, that state turned to the phase of the state now
    (`Flow.to`); at a start, with no path yet, where they are. Where the step's size changes, the modes and their
    heading are first restaggered to it."""
    distance = abs(value - carried.value)
    V = carried.modes
    back = [(p, modes) for p, modes in carried.history if abs(carried.value - p) >= distance]
    if back or carried.history:
        p, before = back[-1] if back else carried.history[0]
        ratio = (value - carried.value) / (carried.value - p)
        anchor = V + ratio * (V - scaled(maps, before, np.exp(1j * np.angle(plain_dots(maps, before, V)))))
    else:
        anchor = V
    history = kept(carried.history + [(carried.value, V)])
    V, anchor = (restaggered(maps, X, carried.energies, carried.step, step) for X in (V, anchor))
    E, r, modes = settle(maps, V, anchor, step, spacing, settings)
    return Carried(value, step, modes, E, r, history)


def flow(
    step_of: Callable[[MultiChain, Any], MultiChain],
    parameter_at: Callable[[float], Any],
    values: np.ndarray,
    start: int,
    block: MultiChain,
    split: ChainMap,
    turn: Extensor,
    step_at: Callable[[float], float],
    spacing: Callable[[float], float],
    settings: Settings,
) -> Flowed:
    """The exact modes of `block` (`[2 k] MultiChain`, each mode beside its quarter turn, as `exact_modes.step_modes`
    gives them; the flow carries one field for each mode, its turn the same mode at another phase) of the step `step_of(field, parameter_at(values[start]))` carried along `values` (`[n_values]`, increasing), the step
    compiled once for every value, up from `values[start]` and
    then from it down, each step continuous (`settle`) and checked, a failing step halved: some residual over
    `residual_limit` or the modes further than `orthogonality_limit` from orthonormal, two coupled modes trading places
    (`coupled_crossing`), or a mode bending more than `trend` times its last bend plus `trend_floor` (a flag only, once
    a 64th of the step cannot help). `spacing(value)` is the level spacing at a value, which sets the band filter's
    length and width and the pull of the heading there."""
    modes = block.map(lambda chain: chain[::2])                               # [k] MultiChain
    template = modes
    stepped_with = compiled(template, step_of, split, turn)
    cache: dict[float, Packed] = {}

    def maps_at(value: float) -> Packed:
        if value not in cache:
            cache[value] = stepped_with(parameter_at(value))
            while len(cache) > n_cached_steps:
                del cache[next(iter(cache))]
        return cache[value]

    first = float(values[start])
    V = modes.pack()
    r, _, _ = residuals(maps_at(first), V, maps_at(first).step(V), step_at(first))
    given = orthogonality(maps_at(first), V)
    # The start refitted in place, as the reference finishes its cold solve (`Flow.refit`): made orthonormal in the
    # conserved product, then settled at its own step, pulled toward where it is as if moved one `start_step`.
    V, _ = orthonormal_by_product(maps_at(first), V, maps_at(first).step(V))
    E, refitted, V = settle(maps_at(first), V, V, step_at(first), spacing(first), settings._replace(heading=settings.heading / settings.start_step ** 2))
    print(f"start at {first:.4f}: {V.shape[0]} modes, largest residual {r.max():.1e} and orthonormal to {given:.1e} as given, refitted in place to {refitted.max():.1e} and {orthogonality(maps_at(first), V):.1e}", flush=True)
    start_guard(E, refitted, step_at(first), spacing(first), settings)
    at_start = Carried(first, step_at(first), V, E, refitted, [])
    steps: dict[float, Carried] = {first: at_start}
    notes: list[str] = []
    stopped: dict[str, float] = {}                                          # where a way found no continuous path
    caught: list[tuple[tuple[int, int], tuple[float, float]]] = []          # pairs halved for, and between which values
    crossed: list[tuple[tuple[int, int], tuple[float, float]]] = []         # pairs still trading places at a 64th of a step

    def leg(direction: str, targets: np.ndarray) -> None:
        state = {"carried": at_start, "recent": [(first, V)], "bend": None}

        def accept(carried: Carried, bends: np.ndarray | None) -> None:
            if bends is not None:
                state["bend"] = bends
            state["recent"] = (state["recent"] + [(carried.value, carried.modes)])[-2:]
            state["carried"] = carried
            steps[carried.value] = carried
            print(f"   {carried.value:.4f}: largest residual {carried.residuals.max():.1e}", flush=True)

        def advance(value: float, depth: int, span: float) -> None:
            here = state["carried"]
            maps = maps_at(value)
            carried = carried_to(maps, here, value, step_at(value), spacing(value), settings._replace(span=span))
            residual = float(carried.residuals.max())
            apart = orthogonality(maps, carried.modes)
            # Unconverged: first the same step with the band filter running twice as long, telling closer states apart;
            # smaller steps only once that is exhausted.
            if residual > settings.residual_limit and span < settings.span_limit:
                print(f"   {here.value:.4f} -> {value:.4f}: residual {residual:.1e}; the band filter runs twice as long", flush=True)
                return advance(value, depth, min(2 * span, settings.span_limit))
            if residual > settings.residual_limit or apart > settings.orthogonality_limit:
                return halve(here, value, depth, f"residual {residual:.1e}, orthonormal to {apart:.1e}")
            crossing = coupled_crossing(maps_at(here.value), maps, (here.modes, here.energies, here.residuals, here.step),
                                        (carried.modes, carried.energies, carried.residuals, carried.step), settings.coupling_floor)
            between = (min(here.value, value), max(here.value, value))
            if crossing is not None and depth < 6:
                caught.append((crossing[1], between))
                return halve(here, value, depth, crossing[0])
            if crossing is not None:
                crossed.append((crossing[1], between))
                notes.append(f"{direction} {here.value:.4f} -> {value:.4f}: {crossing[0]} at a 64th of a step")
            bends = None
            if len(state["recent"]) == 2:
                (p0, A), (p1, B) = state["recent"]
                bends = accelerations(maps, A, B, carried.modes, abs(p1 - p0), abs(value - p1))
                if state["bend"] is not None:
                    jump = float((bends / (settings.trend * state["bend"] + settings.trend_floor)).max())
                    if jump > 1 and depth < 6:
                        return halve(here, value, depth, f"a mode bending {jump:.1f} times its trend")
                    if jump > 1:
                        notes.append(f"{direction} {here.value:.4f} -> {value:.4f}: a mode bending {jump:.1f} times its trend at a 64th of a step")
            accept(carried, bends)

        def halve(here: Carried, value: float, depth: int, why: str) -> None:
            if depth >= 6:
                raise NoContinuousPath(f"no continuous path from {here.value:.6f} to {value:.6f}, even at a 64th of the step: {why}")
            print(f"   {here.value:.4f} -> {value:.4f}: {why}; halved", flush=True)
            advance(0.5 * (here.value + value), depth + 1, settings.span)
            advance(value, depth + 1, settings.span)

        for value in targets:
            try:
                advance(float(value), 0, settings.span)
            except NoContinuousPath as failure:
                stopped[direction] = state["carried"].value
                notes.append(f"stopped ({direction}): {failure}")
                print(f"STOPPED ({direction}): {failure}", flush=True)
                return

    leg("up", values[start + 1:])
    leg("down", values[:start][::-1])
    taken = np.array(sorted(steps))
    order = [steps[value] for value in taken]
    scalar = template.context.multivector.scalar
    found = scalar(np.stack([carried.energies for carried in order])[..., None])
    misses = scalar(np.stack([carried.residuals for carried in order])[..., None])
    fields = template.unpack(template.context.xp.stack([carried.modes for carried in order]))
    energy_rows = np.stack([carried.energies for carried in order])         # [n_taken, k]
    return Flowed(taken, found, misses, fields, notes, bounce_marks(caught, crossed, taken, energy_rows), stopped)


def bounce_marks(caught: list, crossed: list, taken: np.ndarray, energies: np.ndarray) -> np.ndarray:
    """Where each bounce comes closest (`sweeps.bounce_marks`): a pair `coupled_crossing` caught trading places over a
    step that halving resolved into a rebound, not one that still traded places at a 64th of a step (an exact crossing,
    or a bounce narrower than that). For each such pair, over each stretch of values it was caught in (overlapping
    stretches joined), the value taken where the two modes' energies (`[n_taken, k]`) lie nearest, marked halfway
    between them (`[n_marks, 2]`: the value and the energy)."""
    marks = []
    for pair in sorted({pair for pair, _ in caught}):
        spans = sorted(between for other, between in caught if other == pair)
        joined = [list(spans[0])]
        for low, high in spans[1:]:
            if low <= joined[-1][1]:
                joined[-1][1] = max(joined[-1][1], high)
            else:
                joined.append([low, high])
        i, j = pair
        for low, high in joined:
            if any(other == pair and low <= between[1] and between[0] <= high for other, between in crossed):
                continue
            inside = np.flatnonzero((taken >= low) & (taken <= high))
            nearest = inside[np.argmin(np.abs(energies[inside, i] - energies[inside, j]))]
            marks.append((taken[nearest], 0.5 * (energies[nearest, i] + energies[nearest, j])))
    return np.array(marks).reshape(-1, 2)


# --- a level looping on its own (`block_solver.loop_level`, `sweeps.loop_rollout`) ---
def loop_level(at_step: Callable[[float], Packed], span: Any, energy: float, step: float, n_steps: int, tolerance: float, n_tries: int) -> tuple[Packed, complex]:
    """A level (the rows `span`, held at the step `step`, of mean energy `energy`) at the step at which it loops in
    exactly `n_steps` steps, `2 sin(pi / n_steps) / energy` (`block_solver.loop_level`): its moving half turned to that
    step, its energies read from its own step matrix there, nothing entering and nothing mixed, and the step corrected
    until the period is `n_steps` to `tolerance`, at most `n_tries` times. Returns the step there (`at_step(step)`) and the
    phase turned onto the moving half."""
    V, current, mean, phase = span, step, energy, 1.0 + 0.0j
    for _ in range(n_tries):
        target = 2 * np.sin(np.pi / n_steps) / mean
        maps = at_step(target)
        # One level, one phase: its moving half lies half a step on, by half its turn per step.
        turn = np.exp(-1j * (np.arcsin(target * mean / 2) - np.arcsin(current * mean / 2)))
        V = V * maps.resting + scaled(maps, V * (1 - maps.resting), np.full(V.shape[0], turn))
        phase *= turn
        V, MV = orthonormal_by_product(maps, V, maps.step(V))
        mean, current = float(np.mean(energies(np.linalg.eigvals(hermitian(maps, V, MV, MV, maps.step(MV))), target))), target
        if abs(2 * np.sin(np.pi / n_steps) / mean - target) < tolerance * target:
            break
    return maps, phase


def loop_rollout(at_step: Callable[[float], Packed], span: Any, state: Any, energy: float, step: float, n_frames: int) -> Any:
    """One true rollout of `state` (a row in the span of the rows `span`, a level of mean energy `energy` held at the
    step `step`) over one loop of `n_frames` frames (`sweeps.loop_rollout`): at the step at which the level loops in
    `n_frames` times `n_sub` steps (`loop_level`), `n_sub` the fewest that keep that step at most `step`, `n_sub` steps a
    frame. Returns the frames (`[n_frames + 1]` rows, the last the seam)."""
    n_sub = int(np.ceil(2 * np.sin(np.pi / n_frames) / energy / step))
    maps, phase = loop_level(at_step, span, energy, step, n_frames * n_sub, 1e-6, 4)
    field = state * maps.resting + scaled(maps, state * (1 - maps.resting), np.full(state.shape[0], phase))
    frames = [field]
    for _ in range(n_frames):
        for _ in range(n_sub):
            field = maps.step(field)
        frames.append(field)
    return maps.xp.concatenate(frames)
