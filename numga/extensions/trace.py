"""Trace and contraction reduce a multilinear extensor across two axes, leaving an extensor over its
remaining arguments. Every non-scalar output and every input is eligible for pairing; calling
`.trace()` or `.contract()` with no arguments binds the unique type-valid pair (preferring
orientation-preserving pairs when an extensor carries more than two indexed axes) and raises
`TypeError` when zero or multiple pairs qualify.

When an extensor carries more than one valid pair, pass one positional argument per input: `...`
marks an input to pair away and a `GAType` matching that input keeps the slot open. Passing one
`...` pairs the non-scalar output against that input (`killing = ad.trace(Bivector, Bivector, ...)`),
while passing two `...` pairs those two inputs against each other (`(one_electron ^ (State &
Complement)).trace(..., State, ...)`).

`trace` pairs through the metric-free regressive product `&`. Two inputs on complementary spaces pair
via `&` with the extrinsic factor placed first (`e_l & e^k`, or `e^k & e_l` when only the second is
extrinsic), making the trace of a bilinear form over oppositely oriented complementary spaces
independent of input order even in even dimensions where swapping `&` factors changes sign. Pairing
the output against an input on the same space yields the standard basis-independent matrix trace,
matching `(f & Antivector).trace() == f.trace()`.

`contract` pairs through the space's canonical inner product. Two inputs on the same space pair via
`Space.scalar_product(Space.reverse())` (`V | V` on vectors), summing `operator(e_k, e^k)` over basis
blades and their metric reciprocals and refusing spaces that contain null blades. Pairing the output
against an input on the same space cancels the metric against its inverse and again yields the matrix
trace for any metric, matching `(Vector | f).contract() == f.contract()` whenever `Vector`'s metric
is invertible. Trace and contraction are developed in `docs/conventions.md` and
`docs/tutorial/extensors/12-trace-and-contraction.md`.
"""

from __future__ import annotations

from functools import lru_cache
from types import EllipsisType

import numpy as np

from numga.extensor import Extensor
from numga.extensions._linalg import _reading
from numga.gatype import GAType, Orientation
from numga.operator.kernel import SymbolicKernel

Slot = GAType | EllipsisType


@Extensor.trace.register(lambda t: True)
def trace(operator: Extensor, *slots: Slot) -> Extensor:
    """Tracing pairs two axes via `&` (with the extrinsic factor first) when both are complementary
    inputs, or computes the basis-independent matrix trace when pairing the output against a matching
    input. Omit `slots` when the extensor has a unique valid pair; otherwise pass one slot per input
    with `...` for the paired slot(s) and each kept input's `GAType`."""
    gatype = operator.gatype
    first, second = _resolve_slots(gatype, slots, "trace") if slots else _default_pair(gatype, metric=False)
    if first == 0:
        return _trace_output(operator, second - 1)
    axes = gatype.derive
    reciprocal = _incidence_reciprocal(axes.axis(first), axes.axis(second))
    # Summing through `&` multiplies the output orientation by the regressive pairing orientation.
    pairing = (gatype.orientations[first] * gatype.orientations[second]).flipped
    return _paired(operator, first - 1, second - 1, reciprocal, pairing)


@Extensor.contract.register(lambda t: True)
def contract(operator: Extensor, *slots: Slot) -> Extensor:
    """Contracting sums `operator(e_k, e^k)` over basis blades and their metric reciprocals under
    `Space.scalar_product(Space.reverse())` when pairing two inputs on a non-null space, or computes
    the matrix trace when pairing the output against a matching input. Omit `slots` when the extensor
    has a unique valid pair; otherwise pass one slot per input with `...` for the contracted slot(s)
    and each kept input's `GAType`."""
    gatype = operator.gatype
    first, second = _resolve_slots(gatype, slots, "contract") if slots else _default_pair(gatype, metric=True)
    if first == 0:
        return _trace_output(operator, second - 1)
    inputs = gatype.input_subspaces
    if not inputs[second - 1].same_support(inputs[first - 1]):
        raise TypeError(f"contract pairs inputs of one space; got {inputs[first - 1]} and {inputs[second - 1]}")
    axes = gatype.derive
    reciprocal = _metric_reciprocal(axes.axis(first), axes.axis(second))
    # Summing through `|` multiplies the output orientation by the inner-product orientation.
    pairing = gatype.orientations[first] * gatype.orientations[second]
    return _paired(operator, first - 1, second - 1, reciprocal, pairing)


def _resolve_slots(gatype: GAType, slots: tuple[Slot, ...], name: str) -> tuple[int, int]:
    arity = gatype.arity
    if len(slots) != arity:
        raise TypeError(
            f"{name} takes either no arguments or one slot per input ({arity} for {gatype.signature}); got {len(slots)}"
        )
    marked: list[int] = []
    for index, slot in enumerate(slots):
        if slot is ...:
            marked.append(index)
        elif isinstance(slot, GAType):
            expected = gatype.derive.axis(index + 1)
            if (
                slot.arity != 0
                or slot.algebra is not gatype.algebra
                or not slot.output_subspace.same_support(expected.output_subspace)
                or slot.orientation is not expected.orientation
            ):
                raise TypeError(f"{name} input slot {index + 1} is {expected.signature}; got {slot.signature}")
        else:
            raise TypeError(
                f"{name} slots mark paired inputs with `...` and kept inputs with their GAType; "
                f"got {type(slot).__name__} in slot {index + 1}"
            )
    if len(marked) == 1:
        if 0 not in gatype.axis_roles.indexed:
            raise TypeError(
                f"{name} with one `...` pairs the output against that input, "
                f"but {gatype.signature} has a scalar output; mark two inputs with `...`"
            )
        return 0, marked[0] + 1
    if len(marked) == 2:
        return marked[0] + 1, marked[1] + 1
    raise TypeError(
        f"{name} requires one `...` (pairing output with an input) or two `...` (pairing two inputs); "
        f"got {len(marked)}"
    )


@lru_cache(maxsize=None)
def _default_pair(gatype: GAType, *, metric: bool) -> tuple[int, int]:
    name = "contract" if metric else "trace"
    indexed = gatype.axis_roles.indexed
    natural: list[tuple[int, int]] = []
    valid: list[tuple[int, int]] = []
    for position, first in enumerate(indexed):
        first_space = gatype.subspaces[first]
        for second in indexed[position + 1:]:
            second_space = gatype.subspaces[second]
            if first == 0:
                if not second_space.same_support(first_space):
                    continue
                preserves_orientation = gatype.orientations[0] is gatype.orientations[second]
            elif metric:
                if not second_space.same_support(first_space) or len(first_space.degenerate()):
                    continue
                preserves_orientation = gatype.orientations[first] is gatype.orientations[second]
            else:
                if not first_space.complement().same_support(second_space):
                    continue
                preserves_orientation = gatype.orientations[first] is not gatype.orientations[second]
            pair = (first, second)
            valid.append(pair)
            if preserves_orientation:
                natural.append(pair)
    if len(natural) == 1:
        return natural[0]
    if len(natural) > 1:
        raise TypeError(
            f"{name} is ambiguous on {gatype.signature} ({len(natural)} matching pairs); "
            f"pass `...` for the paired input(s) and each kept input's GAType"
        )
    if len(valid) == 1:
        return valid[0]
    if len(valid) > 1:
        raise TypeError(
            f"{name} is ambiguous on {gatype.signature} ({len(valid)} matching pairs); "
            f"pass `...` for the paired input(s) and each kept input's GAType"
        )
    if len(indexed) == 2:
        # Delegate to the single pair so the caller sees the specific domain refusal.
        return indexed[0], indexed[1]
    raise TypeError(f"{name} found no pairable axes in {gatype.signature}")


def _paired(operator: Extensor, first_input: int, second_input: int, reciprocal: Extensor, pairing: Orientation) -> Extensor:
    # Substitute the reciprocal map into second_input so first_input and second_input align along a diagonal.
    gatype = operator.gatype
    axes = [gatype.derive.axis(axis + 1) for axis in range(gatype.arity)]
    axes[second_input] = reciprocal
    raised = operator(*axes)
    offset = raised.ndim + 1
    kernel = raised.context.axes_trace(raised._kernel, offset + first_input, offset + second_input)
    return Extensor._from_prepared_kernel(raised.context, gatype.derive.paired(first_input, second_input, pairing), kernel)


def _trace_output(operator: Extensor, input_axis: int) -> Extensor:
    result_type = operator.gatype.derive.traced(input_axis)
    matched = operator.cast(operator.input_subspaces[input_axis])
    kernel = matched.context.matrix_trace(
        matched._kernel, axis1=matched.ndim, axis2=matched.ndim + input_axis + 1,
        scalar_axis=matched.ndim,
    )
    return Extensor._from_prepared_kernel(matched.context, result_type, kernel)


@lru_cache(maxsize=None)
def _metric_reciprocal(first: GAType, second: GAType) -> Extensor:
    space = first.output_subspace
    metric = first.metric.default._kernel.values[0]                           # [blades, blades]
    if not metric.any(axis=0).all():
        raise TypeError(f"contract needs an invertible metric; {space} has a null blade")
    return space.algebra.operator.build(
        (second.output_subspace, space), (second.orientation, first.orientation), SymbolicKernel(metric).inverse(),
    )


@lru_cache(maxsize=None)
def _incidence_reciprocal(first_axis: GAType, second_axis: GAType) -> Extensor:
    first, second = first_axis.output_subspace, second_axis.output_subspace
    algebra = first.algebra
    pairing = _reading(first_axis, second_axis)._kernel.values[0]             # [first blades, second blades]
    if pairing.shape[0] != pairing.shape[1] or np.linalg.matrix_rank(pairing) < len(first):
        raise TypeError(f"trace pairs inputs of complementary spaces; {first} and {second} pair through the metric: contract them")
    return algebra.operator.build(
        (second, first), (second_axis.orientation, first_axis.orientation), SymbolicKernel(pairing).inverse(),
    )
