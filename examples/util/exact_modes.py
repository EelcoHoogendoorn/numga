"""Exact eigenmodes of the staggered leapfrog of a field on the cells, with a potential on its time links, after
`geometric_calculus/discrete/numpy/exact_modes.py` and `discrete/halide/block_solver.py`.

The leapfrog holds a field in two halves, `resting` and `moving`, the halves of a split that the field's rate maps
each into the other (the components without `t` and those with it, once the field is brought to common places), the
moving half held half a step on. A potential that turns each cell in place enters as a rotor on each time link, split
into two half links, as `voltage_step` has it: with `half_turns` the rotors of half a step's potential on the cells,
one step is

    resting = half_turns * (half_turns * resting + step * rate(moving))
    moving = half_turns * (half_turns * moving + step * rate(resting))

Without a potential the step keeps an inner product (`block_solver.conserved`): the moving halves paired directly,
and each field's resting half paired with the other field's resting half one step on, the two ways averaged; with a
potential that varies from cell to cell it keeps that product only nearly, and the Ritz step below uses it as its
metric all the same. An eigenmode of the step turns in the plane of its phase by one angle `theta` per step,
`M x == cos(theta) * x - sin(theta) * (turn * x)`, and its energy is `2 * sin(theta / 2) / step`
(`block_solver.energies`). Where every term of the rate maps one half into the other, the eigenvectors of the
symmetric Hamiltonian have the exact modes' shapes; with a potential they are right only to the square of the step
(`voltage_hamiltonian`, docstring). `step_modes` turns a block of them into exact modes using nothing but the step,
so that every dimension runs the same code: each round filters the block by a rollout weighed by each mode's own
turning (the band-pass rollout of `block_solver`) and takes the Ritz modes of the filtered block, the quarter turn
acting as the imaginary unit as the reference's charge coordinates make it. On a planar torus it finds the same
modes, to round-off, as inverse iteration on the factorised step (`refine_voltage_modes`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from numga import concatenate
from numga.chains import ChainMap, MultiChain
from numga.extensor import Extensor


def time_link_stepped(rate: ChainMap, half_turns: MultiChain, split: ChainMap, step: float) -> Callable[[MultiChain], MultiChain]:
    """One leapfrog step of size `step` of a field on the cells (`[...] MultiChain`, its moving half half a step on):
    `rate` maps each half of `split` into the other, and `half_turns` (rotors on the cells of every grade) turn each
    cell by half a step's potential on either side of each half's update."""
    def stepped(field: MultiChain) -> MultiChain:
        resting = 0.5 * (field + split(field))
        moving = 0.5 * (field - split(field))
        resting = half_turns * (half_turns * resting + step * rate(moving))
        moving = half_turns * (half_turns * moving + step * rate(resting))
        return resting + moving

    return stepped


def evolve(field: MultiChain, stepped: Callable[[MultiChain], MultiChain], n_substeps: int, n_frames: int) -> Iterator[MultiChain]:
    """Yields `field` and every `n_substeps` steps of `stepped` after it, `n_frames` fields in all."""
    for frame in range(n_frames):
        yield field
        if frame < n_frames - 1:
            for _ in range(n_substeps):
                field = stepped(field)


# --- numerical escape: the conserved inner product and the Ritz modes of the step ---
def conserved(left: MultiChain, left_stepped: MultiChain, right: MultiChain, right_stepped: MultiChain, split: ChainMap) -> np.ndarray:
    """The inner product the step without a potential conserves between the fields `left` and `right` (`[m]
    MultiChain`, `[n] MultiChain`), given their images one step on (`[m, n]`): the moving halves paired directly, and
    each resting half with the other's resting half one step on, the two ways averaged, the components paired plainly
    over every cell."""
    xp = next(chain for chain in left if chain is not None).context.xp

    def half(field: MultiChain, sign: float) -> object:
        # Accumulated in double however the fields are held.
        return (0.5 * (field + sign * split(field))).pack().astype(xp.float64)

    moving = half(left, -1.0) @ half(right, -1.0).T
    resting = half(left, 1.0) @ half(right_stepped, 1.0).T + half(left_stepped, 1.0) @ half(right, 1.0).T
    return np.asarray(xp.asarray(moving + 0.5 * resting), dtype=float)


def step_modes(
    states: MultiChain,
    energies: Extensor,
    stepped: Callable[[MultiChain], MultiChain],
    split: ChainMap,
    turn: Extensor,
    step: float,
    n_filter: int,
    n_rounds: int,
) -> tuple[Extensor, MultiChain, Extensor]:
    """The exact eigenmodes of the leapfrog `stepped` nearest `states` of `energies`, solved once (`mode_solver`, its
    parameter none)."""
    return mode_solver(lambda field, _: stepped(field), split, turn, step)(states, energies, (), n_filter, n_rounds)


def mode_solver(
    step_of: Callable[[MultiChain, Any], MultiChain],
    split: ChainMap,
    turn: Extensor,
    step: float,
) -> Callable[[MultiChain, Extensor, Any, int, int], tuple[Extensor, MultiChain, Extensor]]:
    """The solve of the exact eigenmodes of the leapfrog `step_of(field, parameter)` (one step of size `step`, mapping
    each half of `split` into the other but for the potential's rotors), as a function of a block of approximate modes
    `states` (`[k] MultiChain`, closed under `turn * state`, the plane of the phase) of `energies` (`[k] Scalar+`), such
    as the symmetric Hamiltonian's eigenvectors, of the parameter, and of the rollout's length `n_filter` and rounds
    `n_rounds`. It gives their energies (`[k] Scalar+`, ascending), the modes (`[k] MultiChain`, a mode beside its
    quarter turn, each of unit size in `conserved`, its moving half half a step on) and the size of what one step leaves
    outside each mode's turning, over the mode's size (`[k] Scalar+`). Each round filters the block by a rollout of
    `n_filter` steps, each field weighed by its mode's turning back and by a Hann window, which keeps the modes near that
    turning and damps the rest, and keeps the Ritz modes of the filtered block whose energies lie nearest `energies`. On
    a JAX context the step and the rollout are compiled once for the solver, the parameter an argument of them, so that
    a solve at every value of a parameter compiles nothing again."""
    scalar = turn.context.multivector.scalar

    def advance(carry: tuple[MultiChain, MultiChain], weights: tuple[Extensor, Extensor], parameter: Any) -> tuple[MultiChain, MultiChain]:
        # One step of the rollout: the field weighed by the turning back is added in, and the field steps on.
        (filtered, field), (cosine, sine) = carry, weights
        return filtered + cosine * field + sine * (turn * field), step_of(field, parameter)

    if getattr(turn.context.xp, "__name__", "") == "jax.numpy":
        import jax

        stepped_with = jax.jit(step_of)

        @jax.jit
        def chunk(carry: tuple[MultiChain, MultiChain], weights: tuple[Extensor, Extensor], parameter: Any) -> tuple[MultiChain, MultiChain]:
            # A chunk of the rollout compiled as one loop with the step, once for each length of chunk.
            return jax.lax.scan(lambda inner, row: (advance(inner, row, parameter), None), carry, weights)[0]
    else:
        stepped_with = step_of

        def chunk(carry: tuple[MultiChain, MultiChain], weights: tuple[Extensor, Extensor], parameter: Any) -> tuple[MultiChain, MultiChain]:
            for count in range(weights[0].shape[0]):
                carry = advance(carry, (weights[0][count], weights[1][count]), parameter)
            return carry

    def solved(states: MultiChain, energies: Extensor, parameter: Any, n_filter: int, n_rounds: int) -> tuple[Extensor, MultiChain, Extensor]:
        xp = turn.context.xp
        template = states.map(lambda chain: chain[0])

        def padded(field: MultiChain, n_rows: int) -> MultiChain:
            # The field's rows beside rows of zeros, `n_rows` in all, so that the compiled step and rollout see one shape
            # for every block whose size rounds up to the same power of two.
            rows = field.pack()
            return template.unpack(xp.concatenate([rows, xp.zeros((n_rows - rows.shape[0],) + rows.shape[1:], dtype=rows.dtype)]))

        def stepped(field: MultiChain) -> MultiChain:
            n_rows = field.shape[0]
            return stepped_with(padded(field, 1 << (n_rows - 1).bit_length()), parameter).map(lambda chain: chain[:n_rows])

        k = energies.shape[0]
        n_padded = 1 << (k - 1).bit_length()
        targets = np.sort(np.asarray(energies.to_array(), dtype=float).ravel())[::2]   # [k / 2]
        found = np.asarray(energies.to_array(), dtype=float).ravel()          # [k]
        window = np.sin(np.pi * (np.arange(n_filter) + 0.5) / n_filter) ** 2  # [n_filter]
        block = states
        for _ in range(n_rounds):
            angles = 2 * np.arcsin(0.5 * step * found)                            # [k]
            # The rollout turned back by each mode's own turning: a mode turning at that rate adds up, the others cancel.
            turns = np.outer(np.arange(n_filter), angles)                         # [n_filter, k]
            # The padded rows are weighed by nothing, so they add nothing to the filtered fields.
            weights = np.zeros((n_filter, n_padded))
            cosines = scalar(np.concatenate([window[:, None] * np.cos(turns), weights[:, k:]], axis=1)[..., None])   # [n_filter, n_padded] Scalar+
            sines = scalar(np.concatenate([window[:, None] * np.sin(turns), weights[:, k:]], axis=1)[..., None])     # [n_filter, n_padded] Scalar+
            # The rollout in chunks whose lengths are the powers of two that sum to `n_filter`, each length compiled once.
            rows = padded(block, n_padded)
            carry, start = (0 * rows, rows), 0
            for bit in reversed(range(n_filter.bit_length())):
                if n_filter & (1 << bit):
                    carry = chunk(carry, (cosines[start:start + (1 << bit)], sines[start:start + (1 << bit)]), parameter)
                    start += 1 << bit
            filtered = carry[0].map(lambda chain: chain[:k])
            basis = filtered.map(lambda chain: concatenate((chain, (turn * chain)), axis=0))   # [2 k] MultiChain
            basis_1 = stepped(basis)
            basis_2 = stepped(basis_1)
            gram = conserved(basis, basis_1, basis, basis_1, split)              # [2 k, 2 k]
            stepped_gram = conserved(basis, basis_1, basis_1, basis_2, split)    # [2 k, 2 k]
            # The quarter turn acts as the imaginary unit: on the filtered fields alone the inner product and the step
            # are complex, `h(x, y) = B(x, y) + i B(turn x, y)`, and a mode of energy `E` and one of `-E` no longer share
            # an eigenvalue.
            complex_gram = gram[:k, :k] + 1j * gram[k:, :k]
            complex_step = stepped_gram[:k, :k] + 1j * stepped_gram[k:, :k]
            values, vectors = np.linalg.eigh(0.5 * (complex_gram + complex_gram.conj().T))
            # A block holding each mode beside its turn spans half as many complex directions as it has fields, the largest
            # half of the Gram's eigenvalues. The rest measure what the turn leaves unclosed and rounding, and whitening
            # them would carry their noise into every mode.
            keep = np.arange(k) >= k - k // 2
            whitening = vectors[:, keep] / np.sqrt(values[keep])                  # [k, r]
            ritz_values, ritz_vectors = np.linalg.eig(whitening.conj().T @ complex_step @ whitening)
            # A mode turns by `theta` per step: its eigenvalue is `exp(-i theta)` and its energy `2 sin(theta / 2) / step`.
            ritz_energies = 2 / step * np.sin(-0.5 * np.angle(ritz_values))
            nearest = np.abs(ritz_energies[:, None] - targets[None, :]).min(axis=1)
            chosen = np.argsort(nearest)[:k // 2]
            chosen = chosen[np.argsort(ritz_energies[chosen])]
            # Each Ritz vector has unit size in `conserved`. They are not orthogonalised against each
            # other: the copies of a level lie apart by a little, and mixing them would undo the modes.
            modes = whitening @ ritz_vectors[:, chosen]                           # [k, k / 2] complex
            modes = modes / np.sqrt(np.einsum("in,ij,jn->n", modes.conj(), complex_gram, modes).real)
            # A complex coefficient `a + i b` on a filtered field stands for `a` of it and `b` of its quarter turn.
            coefficients = np.concatenate((modes.real, modes.imag)).T             # [k / 2, 2 k]
            # The combination as one product on the packed fields, never a broadcast of every coefficient over every field.
            combined = basis.unpack(turn.context.xp.asarray(coefficients, dtype=turn.context.dtype) @ basis.pack())   # [k / 2] MultiChain
            order = np.stack((np.arange(k // 2), np.arange(k // 2) + k // 2), axis=-1).ravel()   # a mode beside its turn
            block = combined.map(lambda chain: concatenate((chain, (turn * chain)), axis=0)[order])
            found = np.repeat(ritz_energies[chosen], 2)                           # [k]

        # What one step leaves outside each mode's turning in the plane of its phase.
        angles = 2 * np.arcsin(0.5 * step * found)
        expected = scalar(np.cos(angles)[:, None]) * block - scalar(np.sin(angles)[:, None]) * (turn * block)
        xp = turn.context.xp
        misses = np.asarray(xp.linalg.norm((stepped(block) + -1.0 * expected).pack().astype(xp.float64), axis=-1))
        sizes = np.asarray(xp.linalg.norm(block.pack().astype(xp.float64), axis=-1))
        output = energies.context.multivector.scalar
        return output(found[:, None]), block, output((misses / sizes)[:, None])


    return solved

def nearest_in_span(field: MultiChain, span: MultiChain) -> MultiChain:
    """The field in the span of `span` (`[k] MultiChain`) nearest `field` (`MultiChain`), the components compared
    plainly over every cell: for an approximate mode, its counterpart among exact modes of the same level."""
    xp = next(chain for chain in span if chain is not None).context.xp
    k = span.shape[0]
    basis = np.asarray(xp.asarray(span.pack())).reshape(k, -1)               # [k, dof]
    target = np.asarray(xp.asarray(field.pack())).ravel()                     # [dof]
    coefficients, *_ = np.linalg.lstsq(basis.T, target, rcond=None)           # [k]
    return span.unpack(xp.asarray(coefficients, dtype=span.context.dtype) @ span.pack())
