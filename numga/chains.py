"""Graded cochains across all cell dimensions of a simplicial or cubical topology combine into a
single `MultiChain`, backed by a tuple of per-grade field `Extensor` values
(`tuple[Extensor | None, ...]`). Absent grades stay `None` rather than allocating zero arrays, so
splitting by parity (`c.even`, `c.odd`), isolating one grade (`c.grade(k)`), or applying a
grade-shifting derivative never carries dead storage. Each populated grade keeps its own `GAType`,
allowing scalar, vector, bivector, or alternating internal-algebra blade types to coexist across
vertices, edges, faces, and higher cells in one object.

Algebraic and geometric operations follow the conventions of `Extensor` across populated grades.
Linear combinations align tuples to the wider grade count while treating absent grades as zero;
multiplication scales by numbers, arrays, or site-free extensors, or multiplies two `MultiChain`
values grade by grade on their shared grades; versor sandwiches (`rotor >> c`, `rotor << c`) act
either from a global versor or grade by grade from a `MultiChain` of per-cell versors; and
cochain grade involution (`c.involute()`) negates odd cell grades `(-1)^k`. The complementary
pairing `a & b` sums `(a[k] & b[k]).sites.sum()` across matching grades into a single `Extensor`,
so discrete Hodge inner products read directly as `a & (M * b)` or `M(a) & b`.

Graded linear operators between `MultiChain` values live in `ChainMap`, a sparse mapping from
`(dst_grade, src_grade)` pairs to `Sparse` or `SparseExtensor` blocks. Coboundary operators
(`ChainMap.coboundary(topology, transport=...)` or `topology.coboundary`), discrete Noether edge
pairings (`ChainMap.coboundary_edge_pairing`), diagonal Hodge or mass maps
(`ChainMap.diagonal(weights)`), and grade parity (`ChainMap.parity(counts)`) compose through `*`
and `()` alike on `Simplicial` and `Cubical` topologies, transpose block indices
alongside each block's `.adjugate()` or `.adjoint()`, and drop structurally empty or identically
zero blocks on composition so `d * d` reduces cleanly to an empty map.

At the boundary to flat numeric solvers, `MultiChain.pack()` flattens populated grades into a
contiguous array of shape `[..., total_dof]` and `template.unpack(array)` restores the exact
per-grade `GAType` layout and site counts, while `ChainMap.to_linear_operator(template)` exposes a
matrix-free SciPy `LinearOperator` without leaking coefficient kernels into algebraic code.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from functools import reduce
from math import prod
from numbers import Number
from operator import add
from types import MappingProxyType, NotImplementedType
from typing import TYPE_CHECKING, Any

import numpy as np

from numga.backend.context import binding_context
from numga.extensor import Extensor, concatenate, operands
from numga.gatype import GAType, Orientation
from numga.sparse import Sparse, SparseExtensor, spdiag
from numga.sparse.numeric import typed

if TYPE_CHECKING:
    from numga.algebra import Algebra
    from numga.backend.context import Context
    from numga.topology import Topology


# --- helpers --------------------------------------------------------------------------

def _is_scalar_operand(other: object) -> bool:
    kind = operands.kind(other)
    return kind in (operands.Kind.NUMBER, operands.Kind.ARRAY)


def _is_site_free_algebraic(other: object) -> bool:
    if isinstance(other, Extensor):
        return not other.gatype.fields
    if isinstance(other, GAType):
        return not other.fields
    return False


def _is_scalar_sparse(block: Sparse) -> bool:
    if type(block) is Sparse:
        return True
    return (
        isinstance(block, SparseExtensor)
        and block.gatype.arity == 0
        and block.gatype.is_scalar
        and block.gatype.orientation is Orientation.extrinsic
    )


def _is_zero_block(block: Sparse) -> bool:
    if len(block.rows) == 0:
        return True
    raw = block.cells.kernel if isinstance(block, SparseExtensor) else block.cells
    return isinstance(raw, np.ndarray) and not np.any(raw)


def _apply_block(block: Sparse, value: Extensor) -> Extensor:
    if isinstance(block, SparseExtensor) and block.gatype.arity == 1:
        return block(value)
    return block * value


def _compose_blocks(left: Sparse, right: Sparse) -> Sparse:
    left_map = isinstance(left, SparseExtensor) and left.gatype.arity == 1
    right_map = isinstance(right, SparseExtensor) and right.gatype.arity == 1
    if left_map and right_map:
        return left(right)
    return left * right


def _add_blocks(left: Sparse, right: Sparse) -> Sparse:
    # Promote a plain or extrinsic-scalar coupling to an endomorphism when summed with one.
    if _is_scalar_sparse(left) and isinstance(right, SparseExtensor) and right.gatype.is_endomorphism:
        left = _promoted_scalars(left, right)
    elif _is_scalar_sparse(right) and isinstance(left, SparseExtensor) and left.gatype.is_endomorphism:
        right = _promoted_scalars(right, left)
    return left + right


def _promoted_scalars(scalars: Sparse, endomorphism: SparseExtensor) -> Sparse:
    # A coupling of plain numbers takes its scalar cells from the context of the map it meets, so that a
    # number added to a map of a JAX context stays in that context.
    if type(scalars) is Sparse:
        scalars = typed(endomorphism.cells, scalars)
    return scalars * endomorphism.gatype.derive.axis(1)


def _adjugate_block(block: Sparse) -> Sparse:
    if type(block) is Sparse:
        return block.adjugate()
    if isinstance(block, SparseExtensor) and block.gatype.arity == 0 and _is_scalar_sparse(block):
        return SparseExtensor(block.cells, block.columns, block.rows, block.shape[::-1])
    return block.adjugate()


def _adjoint_block(block: Sparse) -> Sparse:
    if type(block) is Sparse:
        return block.adjoint()
    if isinstance(block, SparseExtensor) and block.gatype.arity == 0 and _is_scalar_sparse(block):
        return SparseExtensor(block.cells, block.columns, block.rows, block.shape[::-1])
    return block.adjoint()


def _identity_sparse(count: int) -> Sparse:
    index = np.arange(count, dtype=np.intp)
    return Sparse(np.ones(count, dtype=float), index, index, (count, count))


def _scale_block(block: Sparse, factor: Any, *, right: bool, context: Context | None = None) -> Sparse:
    if isinstance(factor, Extensor):
        if isinstance(block, SparseExtensor):
            cells = block.cells * factor if right else factor * block.cells
            return SparseExtensor(cells, block.rows, block.columns, block.shape)
        scalars = operands.batch(factor.context, block.cells)
        cells = scalars * factor if right else factor * scalars
        return SparseExtensor(cells, block.rows, block.columns, block.shape)
    if type(block) is Sparse and context is not None and not isinstance(factor, (Number, np.ndarray, GAType)):
        promoted = operands.batch(context, factor)
        scalars = operands.batch(context, block.cells)
        cells = scalars * promoted if right else promoted * scalars
        return SparseExtensor(cells, block.rows, block.columns, block.shape)
    return block * factor if right else factor * block


def _diagonal_block(factor: Any, count: int, context: Context | None = None) -> Sparse:
    if isinstance(factor, Extensor):
        lowered = factor if context is None else context.lower(factor)
        return spdiag(lowered[..., None].broadcast_to(lowered.shape + (count,)).field())
    if isinstance(factor, GAType):
        return _identity_sparse(count) * factor
    if context is not None and not isinstance(factor, (Number, np.ndarray)):
        promoted = operands.batch(context, factor)
        return spdiag(promoted[..., None].broadcast_to(promoted.shape + (count,)).field())
    return factor * _identity_sparse(count)


def _broadcast_batch_shape(chains: Sequence[Extensor]) -> tuple[int, ...]:
    if not chains:
        return ()
    return np.broadcast_shapes(*(chain.shape for chain in chains))


# --- namespaces on MultiChain ---------------------------------------------------------

class _ChainSelectNamespace:
    """Projects every populated grade of a `MultiChain` onto a target algebraic `SubSpace` or
    blade grade via `Extensor.select`."""

    __slots__ = ("_chain",)

    def __init__(self, chain: MultiChain) -> None:
        self._chain = chain

    def __getitem__(self, grades: int | tuple[int, ...]) -> MultiChain:
        return self._chain.map(lambda value: value.select[grades])

    def __getattr__(self, name: str) -> MultiChain | Callable:
        first = next((value for value in self._chain if value is not None), None)
        if first is None:
            return self._chain
        target = getattr(first.select, name)
        if callable(target):
            return lambda *args, **kwargs: self._chain.map(
                lambda value: getattr(value.select, name)(*args, **kwargs)
            )
        return self._chain.map(lambda value: getattr(value.select, name))


class _ChainRestrictNamespace:
    """Intersects every populated grade of a `MultiChain` with a target algebraic `SubSpace` or
    blade grade via `Extensor.restrict`."""

    __slots__ = ("_chain",)

    def __init__(self, chain: MultiChain) -> None:
        self._chain = chain

    def __getitem__(self, grades: int | tuple[int, ...]) -> MultiChain:
        return self._chain.map(lambda value: value.restrict[grades])

    def __getattr__(self, name: str) -> MultiChain | Callable:
        first = next((value for value in self._chain if value is not None), None)
        if first is None:
            return self._chain
        target = getattr(first.restrict, name)
        if callable(target):
            return lambda *args, **kwargs: self._chain.map(
                lambda value: getattr(value.restrict, name)(*args, **kwargs)
            )
        return self._chain.map(lambda value: getattr(value.restrict, name))


class _ChainSitesNamespace:
    """Site reductions collapse site axes across every populated grade of a `MultiChain`."""

    __slots__ = ("_chain",)

    def __init__(self, chain: MultiChain) -> None:
        self._chain = chain

    def sum(self) -> Extensor:
        """Summing every populated grade over its sites and adding across grades yields one
        site-free `Extensor`."""
        totals = [value.sites.sum() for _, value in self._chain.items()]
        if not totals:
            raise ValueError("cannot sum sites of an empty MultiChain")
        return reduce(add, totals)


# --- MultiChain -----------------------------------------------------------------------

class MultiChain:
    """Formal sum of simplicial `k`-chains stored as a tuple of per-grade field `Extensor`s,
    leaving absent grades unallocated as `None`."""

    __slots__ = ("_chains",)
    __array_ufunc__ = None

    def __init__(self, *chains: Extensor | None) -> None:
        first_context = None
        for grade, chain in enumerate(chains):
            if chain is None:
                continue
            if not isinstance(chain, Extensor):
                raise TypeError(
                    f"MultiChain grade {grade} must be an Extensor or None, got {type(chain).__name__}"
                )
            if 0 not in dict(chain.gatype.fields):
                raise TypeError(
                    f"MultiChain grade {grade} must be a field over output sites; "
                    f"{chain.gatype.signature} is not one"
                )
            if first_context is None:
                first_context = chain.context
            elif not first_context.is_compatible_with(chain.context):
                raise ValueError("MultiChain grades must share compatible contexts")
        self._chains = tuple(chains)

    @classmethod
    def _from_tuple(cls, chains: tuple[Extensor | None, ...]) -> MultiChain:
        instance = cls.__new__(cls)
        instance._chains = chains
        return instance

    @classmethod
    def from_grades(cls, grades: dict[int, Extensor], n_grades: int | None = None) -> MultiChain:
        """Sparse construction places each `grade: chain` entry at its grade index and leaves all
        other slots up to `n_grades` absent."""
        for grade in grades:
            if not isinstance(grade, int) or isinstance(grade, bool) or grade < 0:
                raise ValueError(f"grade index must be a non-negative int, got {grade!r}")
        if n_grades is None:
            n_grades = (max(grades) + 1) if grades else 0
        elif any(grade >= n_grades for grade in grades):
            raise ValueError(f"grade indices {sorted(grades)} exceed n_grades={n_grades}")
        return cls(*(grades.get(grade) for grade in range(n_grades)))

    @classmethod
    def zeros(
        cls,
        context: Context,
        counts: tuple[int, ...],
        gatypes: GAType | Sequence[GAType | None],
        shape: tuple[int, ...] = (),
    ) -> MultiChain:
        """Zero-initialized chains over `counts` sites per grade with one shared `GAType` or one
        per grade, carrying optional leading batch dimensions `shape`."""
        if isinstance(gatypes, GAType):
            per_grade = (gatypes,) * len(counts)
        else:
            per_grade = tuple(gatypes)
            if len(per_grade) != len(counts):
                raise ValueError(f"got {len(per_grade)} GATypes for {len(counts)} element counts")
        slots = []
        for count, gatype in zip(counts, per_grade):
            if gatype is None:
                slots.append(None)
                continue
            plain = gatype.derive.plain.derive.structural
            kernel = context.xp.zeros(shape + (count,) + plain.structural_shape, dtype=context.dtype)
            slots.append(context.extensor(plain, kernel).field())
        return cls(*slots)

    # --- sequence and grade inspection ------------------------------------------------

    def __len__(self) -> int:
        return len(self._chains)

    def __bool__(self) -> bool:
        return any(chain is not None for chain in self._chains)

    def __iter__(self) -> Iterator[Extensor | None]:
        return iter(self._chains)

    def __getitem__(self, grade: int) -> Extensor | None:
        if not isinstance(grade, int) or isinstance(grade, bool):
            raise TypeError(f"MultiChain indices must be integers, not {type(grade).__name__}")
        return self._chains[grade]

    def __contains__(self, grade: object) -> bool:
        return (
            isinstance(grade, int)
            and not isinstance(grade, bool)
            and 0 <= grade < len(self._chains)
            and self._chains[grade] is not None
        )

    @property
    def grades(self) -> tuple[int, ...]:
        """Sorted tuple of populated simplex grade indices."""
        return tuple(grade for grade, chain in enumerate(self._chains) if chain is not None)

    def items(self) -> tuple:
        """Populated `(grade, chain)` pairs in ascending grade order."""
        return tuple((grade, chain) for grade, chain in enumerate(self._chains) if chain is not None)

    @property
    def context(self) -> Context | None:
        present = [chain.context for chain in self._chains if chain is not None]
        if not present:
            return None
        return binding_context(present[0], tuple(present[1:]))

    @property
    def algebra(self) -> Algebra | None:
        ctx = self.context
        return None if ctx is None else ctx.algebra

    @property
    def shape(self) -> tuple[int, ...]:
        """Shared leading batch shape across populated grades."""
        present = [chain for chain in self._chains if chain is not None]
        if not present:
            return ()
        first = present[0].shape
        if any(chain.shape != first for chain in present[1:]):
            raise ValueError(f"MultiChain grades carry differing batch shapes: {[c.shape for c in present]}")
        return first

    @property
    def size(self) -> int:
        """Total scalar degrees of freedom across all populated grades for one unbatched chain."""
        return sum(prod(chain.structural_shape) for chain in self._chains if chain is not None)

    # --- grade selection and simplicial involution ------------------------------------

    def grade(self, index: int) -> MultiChain:
        """Isolates a single simplex grade into a `MultiChain` of equal length, leaving all other
        grades unallocated."""
        normalized = index + len(self._chains) if index < 0 else index
        if normalized < 0 or normalized >= len(self._chains):
            raise IndexError(f"grade index {index} out of range for {len(self._chains)} grades")
        return MultiChain._from_tuple(
            tuple(chain if grade == normalized else None for grade, chain in enumerate(self._chains))
        )

    @property
    def even(self) -> MultiChain:
        """Keeps even simplex grades (`0, 2, ...`) and leaves odd grades unallocated."""
        return MultiChain._from_tuple(
            tuple(chain if grade % 2 == 0 else None for grade, chain in enumerate(self._chains))
        )

    @property
    def odd(self) -> MultiChain:
        """Keeps odd simplex grades (`1, 3, ...`) and leaves even grades unallocated."""
        return MultiChain._from_tuple(
            tuple(chain if grade % 2 == 1 else None for grade, chain in enumerate(self._chains))
        )

    def involute(self) -> MultiChain:
        """Simplicial grade involution negates odd simplex grades `(-1)^k` while leaving even
        grades unchanged."""
        return MultiChain._from_tuple(
            tuple(
                None if chain is None else (-chain if grade % 2 else chain)
                for grade, chain in enumerate(self._chains)
            )
        )

    def map(self, function: Callable) -> MultiChain:
        """Applies `function` to every populated grade while leaving absent grades `None`."""
        return MultiChain(
            *(None if chain is None else function(chain) for chain in self._chains)
        )

    def materialize(self, context: Context) -> MultiChain:
        """Lowers every populated grade into `context` (for example from NumPy to JAX)."""
        return self.map(lambda chain: chain.materialize(context))

    # --- element-wise forwarding ------------------------------------------------------

    def dual(self) -> MultiChain:
        """Applies the right-Hodge complement to every populated grade."""
        return self.map(Extensor.dual)

    def dual_inverse(self) -> MultiChain:
        """Applies the inverse right-Hodge complement to every populated grade."""
        return self.map(Extensor.dual_inverse)

    def reverse(self) -> MultiChain:
        """Reverses blade order on every populated grade."""
        return self.map(Extensor.reverse)

    def clifford_conjugate(self) -> MultiChain:
        """Applies Clifford conjugation to every populated grade."""
        return self.map(Extensor.clifford_conjugate)

    def __invert__(self) -> MultiChain:
        return self.reverse()

    def norm_squared(self) -> MultiChain:
        """Site-wise reverse norm squared on every populated grade."""
        return self.map(Extensor.norm_squared)

    def scalar_norm_squared(self) -> MultiChain:
        """Site-wise scalar reverse norm squared on every populated grade."""
        return self.map(Extensor.scalar_norm_squared)

    def norm(self) -> MultiChain:
        """Site-wise reverse norm on every populated grade."""
        return self.map(Extensor.norm)

    def normalized(self) -> MultiChain:
        """Normalizes each site element on every populated grade via `Extensor.normalized`."""
        return self.map(Extensor.normalized)

    def squared(self) -> MultiChain:
        """Site-wise square on every populated grade."""
        return self.map(Extensor.squared)

    def abs(self) -> MultiChain:
        """Site-wise absolute value on every populated scalar grade."""
        return self.map(Extensor.abs)

    @property
    def select(self) -> _ChainSelectNamespace:
        return _ChainSelectNamespace(self)

    @property
    def restrict(self) -> _ChainRestrictNamespace:
        return _ChainRestrictNamespace(self)

    @property
    def sites(self) -> _ChainSitesNamespace:
        return _ChainSitesNamespace(self)

    # --- arithmetic and geometric products --------------------------------------------

    def __pos__(self) -> MultiChain:
        return self

    def __neg__(self) -> MultiChain:
        return MultiChain._from_tuple(
            tuple(None if chain is None else -chain for chain in self._chains)
        )

    def __add__(self, other: object) -> MultiChain | NotImplementedType:
        if not isinstance(other, MultiChain):
            return NotImplemented
        n_grades = max(len(self._chains), len(other._chains))
        result = []
        for grade in range(n_grades):
            left = self._chains[grade] if grade < len(self._chains) else None
            right = other._chains[grade] if grade < len(other._chains) else None
            if left is None:
                result.append(right)
            elif right is None:
                result.append(left)
            else:
                result.append(left + right)
        return MultiChain(*result)

    def __sub__(self, other: object) -> MultiChain | NotImplementedType:
        if not isinstance(other, MultiChain):
            return NotImplemented
        return self + (-other)

    def __mul__(self, other: object) -> MultiChain | NotImplementedType:
        if isinstance(other, MultiChain):
            n_grades = max(len(self._chains), len(other._chains))
            result = []
            for grade in range(n_grades):
                left = self._chains[grade] if grade < len(self._chains) else None
                right = other._chains[grade] if grade < len(other._chains) else None
                result.append(None if left is None or right is None else left * right)
            return MultiChain(*result)
        if _is_scalar_operand(other) or _is_site_free_algebraic(other):
            return self.map(lambda chain: chain * other)
        return NotImplemented

    def __rmul__(self, other: object) -> MultiChain | NotImplementedType:
        if _is_scalar_operand(other) or _is_site_free_algebraic(other):
            return self.map(lambda chain: other * chain)
        return NotImplemented

    def __truediv__(self, other: object) -> MultiChain | NotImplementedType:
        if isinstance(other, MultiChain):
            result = []
            for grade, left in enumerate(self._chains):
                if left is None:
                    result.append(None)
                    continue
                right = other._chains[grade] if grade < len(other._chains) else None
                if right is None:
                    raise ZeroDivisionError(f"division by absent grade {grade} in MultiChain")
                result.append(left / right)
            return MultiChain(*result)
        if _is_scalar_operand(other) or _is_site_free_algebraic(other):
            return self.map(lambda chain: chain / other)
        return NotImplemented

    def __rtruediv__(self, other: object) -> MultiChain | NotImplementedType:
        if _is_scalar_operand(other) or _is_site_free_algebraic(other):
            return self.map(lambda chain: other / chain)
        return NotImplemented

    def __xor__(self, other: object) -> MultiChain | NotImplementedType:
        if isinstance(other, MultiChain):
            return self._shared_binary(other, lambda a, b: a ^ b)
        if _is_site_free_algebraic(other):
            return self.map(lambda chain: chain ^ other)
        return NotImplemented

    def __rxor__(self, other: object) -> MultiChain | NotImplementedType:
        if _is_site_free_algebraic(other):
            return self.map(lambda chain: other ^ chain)
        return NotImplemented

    def __or__(self, other: object) -> MultiChain | NotImplementedType:
        if isinstance(other, MultiChain):
            return self._shared_binary(other, lambda a, b: a | b)
        if _is_site_free_algebraic(other):
            return self.map(lambda chain: chain | other)
        return NotImplemented

    def __ror__(self, other: object) -> MultiChain | NotImplementedType:
        if _is_site_free_algebraic(other):
            return self.map(lambda chain: other | chain)
        return NotImplemented

    def __rshift__(self, other: object) -> MultiChain | NotImplementedType:
        if isinstance(other, MultiChain):
            return self._shared_binary(other, lambda a, b: a >> b)
        return NotImplemented

    def __rrshift__(self, other: object) -> MultiChain | NotImplementedType:
        if _is_site_free_algebraic(other):
            return self.map(lambda chain: other >> chain)
        return NotImplemented

    def __lshift__(self, other: object) -> MultiChain | NotImplementedType:
        if isinstance(other, MultiChain):
            return self._shared_binary(other, lambda a, b: a << b)
        return NotImplemented

    def __rlshift__(self, other: object) -> MultiChain | NotImplementedType:
        if _is_site_free_algebraic(other):
            return self.map(lambda chain: other << chain)
        return NotImplemented

    def __and__(self, other: object) -> Extensor | MultiChain | float | NotImplementedType:
        """Complementary total pairing between two `MultiChain`s sums `(a[k] & b[k]).sites.sum()`
        across all shared grades into a single `Extensor` (or typed zero scalar when grades are
        disjoint). Pairing with a site-free `Extensor` acts grade by grade."""
        if isinstance(other, MultiChain):
            shared = [
                (self._chains[grade] & other._chains[grade]).sites.sum()
                for grade in range(min(len(self._chains), len(other._chains)))
                if self._chains[grade] is not None and other._chains[grade] is not None
            ]
            if shared:
                return reduce(add, shared)
            present = [c for c in self._chains if c is not None] + [c for c in other._chains if c is not None]
            if not present:
                return 0.0
            ctx = binding_context(present[0].context, tuple(c.context for c in present[1:]))
            batch = _broadcast_batch_shape(present)
            return ctx.multivector.scalar(ctx.xp.zeros(batch + (1,), dtype=ctx.dtype))
        if _is_site_free_algebraic(other):
            return self.map(lambda chain: chain & other)
        return NotImplemented

    def __rand__(self, other: object) -> MultiChain | NotImplementedType:
        if _is_site_free_algebraic(other):
            return self.map(lambda chain: other & chain)
        return NotImplemented

    def __call__(self, operand: object) -> MultiChain:
        """A `MultiChain` of per-site linear maps applies grade by grade to another `MultiChain`,
        or delegates to `operand._applied_by` for a `ChainMap`."""
        if isinstance(operand, MultiChain):
            return self._shared_binary(operand, lambda operator, value: operator(value))
        return operand._applied_by(self)

    def _applied_by(self, operator: Extensor) -> MultiChain:
        if operator.gatype.fields:
            raise TypeError(
                f"a single-grade field map {operator.gatype.signature} cannot act on a MultiChain"
            )
        return self.map(operator)

    def _shared_binary(self, other: MultiChain, operation: Callable) -> MultiChain:
        n_grades = max(len(self._chains), len(other._chains))
        result = []
        for grade in range(n_grades):
            left = self._chains[grade] if grade < len(self._chains) else None
            right = other._chains[grade] if grade < len(other._chains) else None
            result.append(None if left is None or right is None else operation(left, right))
        return MultiChain(*result)

    # --- solver boundary --------------------------------------------------------------

    def pack(self) -> Any:
        """Flattens populated grades in ascending order into a contiguous backend array of shape
        `[*shape, total_dof]` for flat iterative solvers."""
        present = [chain for chain in self._chains if chain is not None]
        if not present:
            return np.zeros(0, dtype=float)
        batch = self.shape
        ctx = self.context
        chunks = [ctx.xp.reshape(chain.kernel, batch + (-1,)) for chain in present]
        return ctx.xp.concatenate(chunks, axis=-1)

    def unpack(self, array: Any) -> MultiChain:
        """Restores a flat array of shape `[..., total_dof]` into a `MultiChain` matching this
        template's populated grades, site counts, and structural `GAType`s, carrying any leading
        axes of `array` as batch dimensions."""
        leading = array.shape[:-1]
        expected = self.size
        if array.ndim == 0 or array.shape[-1] != expected:
            raise ValueError(
                f"expected trailing dimension {expected} to unpack MultiChain, got shape {array.shape}"
            )
        if expected == 0:
            return MultiChain._from_tuple((None,) * len(self._chains))
        slots = [None] * len(self._chains)
        offset = 0
        for grade, template in enumerate(self._chains):
            if template is None:
                continue
            width = prod(template.structural_shape)
            piece = array[..., offset : offset + width]
            offset += width
            shaped = template.context.xp.reshape(piece, leading + template.structural_shape)
            slots[grade] = template.context.extensor(template.gatype.derive.structural, shaped)
        return MultiChain._from_tuple(tuple(slots))

    def __repr__(self) -> str:
        parts = [
            f"{grade}: {chain.gatype.signature}" + (f" {chain.shape}" if chain.shape else "")
            for grade, chain in enumerate(self._chains)
            if chain is not None
        ]
        body = ", ".join(parts) if parts else "empty"
        return f"MultiChain({body})"


# --- ChainMap -------------------------------------------------------------------------

class ChainMap:
    """Graded linear operator mapping between `MultiChain`s via a sparse dictionary of
    `(dst_grade, src_grade) -> Sparse | SparseExtensor` blocks."""

    __slots__ = ("_blocks", "_n_grades")
    __array_ufunc__ = None

    def __init__(self, blocks: dict, n_grades: int | None = None) -> None:
        cleaned = {}
        sizes = {}
        max_grade = -1
        for key, block in blocks.items():
            if not (isinstance(key, tuple) and len(key) == 2):
                raise ValueError(f"ChainMap block key must be a (dst_grade, src_grade) pair, got {key!r}")
            dst, src = key
            if (
                not isinstance(dst, int) or isinstance(dst, bool) or dst < 0
                or not isinstance(src, int) or isinstance(src, bool) or src < 0
            ):
                raise ValueError(f"grade indices must be non-negative ints, got {key!r}")
            if not isinstance(block, Sparse):
                raise TypeError(f"ChainMap block at {key} must be a Sparse or SparseExtensor, got {type(block).__name__}")
            max_grade = max(max_grade, dst, src)
            n_dst, n_src = block.shape
            if sizes.setdefault(dst, n_dst) != n_dst:
                raise ValueError(f"inconsistent site count at grade {dst}: {sizes[dst]} vs {n_dst}")
            if sizes.setdefault(src, n_src) != n_src:
                raise ValueError(f"inconsistent site count at grade {src}: {sizes[src]} vs {n_src}")
            if not _is_zero_block(block):
                cleaned[(dst, src)] = block
        inferred = max_grade + 1 if max_grade >= 0 else 0
        if n_grades is None:
            n_grades = inferred
        elif n_grades < inferred:
            raise ValueError(f"n_grades={n_grades} is too small for block grades up to {max_grade}")
        self._blocks = cleaned
        self._n_grades = n_grades

    @classmethod
    def from_blocks(cls, blocks: dict, n_grades: int | None = None) -> ChainMap:
        """Constructs a `ChainMap` from a `(dst_grade, src_grade) -> Sparse` block mapping,
        dropping structurally empty or identically zero blocks."""
        return cls(blocks, n_grades=n_grades)

    @classmethod
    def from_shift(
        cls,
        blocks: Sequence[Sparse | None],
        shift: int = 1,
        n_grades: int | None = None,
    ) -> ChainMap:
        """Places a sequence of per-grade blocks along the `(k + shift, k)` diagonal (for
        `shift >= 0`) or `(k, k - shift)` diagonal (for `shift < 0`)."""
        base_dst = max(shift, 0)
        base_src = max(-shift, 0)
        mapping = {
            (base_dst + grade, base_src + grade): block
            for grade, block in enumerate(blocks)
            if block is not None
        }
        total = len(blocks) + abs(shift) if n_grades is None else n_grades
        return cls(mapping, n_grades=total)

    @classmethod
    def coboundary(
        cls,
        topology: Topology,
        transport: Extensor | None = None,
    ) -> ChainMap:
        """Collects `topology.d` into one shift-`+1` graded coboundary operator satisfying
        `d * d == 0` when flat. When per-edge endomorphisms `transport` (`[E] T <- T`) are supplied
        on a primal `Simplicial` or `Cubical` topology, anchor-shifted incidences carry parallel transport
        along the connecting edge while unshifted incidences carry the identity map on `T`."""
        if transport is None:
            return cls.from_shift(topology.d, shift=1)
        if not hasattr(topology, "coboundary_edges"):
            raise TypeError("edge-transported coboundary requires a primal Topology with coboundary_edges")
        edge_maps = transport.batch() if transport.gatype.fields else transport
        if edge_maps.gatype.arity != 1 or not edge_maps.gatype.is_endomorphism:
            raise TypeError(
                f"coboundary transport must be a per-edge endomorphism (T <- T), got {transport.gatype.signature}"
            )
        n_edges = topology.n_elements[1]
        if edge_maps.shape != (n_edges,):
            raise ValueError(f"expected transport over {n_edges} edges, got shape {edge_maps.shape}")
        ctx = edge_maps.context
        domain = edge_maps.algebra.gatype(
            edge_maps.gatype.input_subspaces[0],
            orientation=edge_maps.gatype.input_orientations[0],
        )
        identity_map = ctx.multivector.scalar() * domain
        pool = concatenate([edge_maps, identity_map[None]])
        blocks = []
        for dk, edge_idx in zip(topology.d, topology.coboundary_edges):
            slots = np.where(edge_idx >= 0, edge_idx, n_edges)
            blocks.append(SparseExtensor(pool[slots] * dk.cells, dk.rows, dk.columns, dk.shape))
        return cls.from_shift(blocks, shift=1)

    @classmethod
    def coboundary_edge_pairing(
        cls,
        topology: Topology,
        left: MultiChain,
        right: MultiChain,
        transport: Extensor | None = None,
    ) -> Extensor:
        """Evaluates the signed regressive pairing `left[k + 1] & transport(right[k])` across all
        anchor-shifted coboundary incidences of `topology` and gathers the sum onto global edges
        `[E]`, yielding the discrete Noether edge flux directly from two `MultiChain`s on a
        `Simplicial` or `Cubical` topology."""
        if not hasattr(topology, "shifted_coboundary"):
            raise TypeError("coboundary_edge_pairing requires a primal Topology with coboundary_edges")
        edge_maps = None
        if transport is not None:
            edge_maps = transport.batch() if transport.gatype.fields else transport
            if edge_maps.gatype.arity != 1:
                raise TypeError(f"transport must be a unary map per edge, got {transport.gatype.signature}")
            n_edges = topology.n_elements[1]
            if edge_maps.shape != (n_edges,):
                raise ValueError(f"expected transport over {n_edges} edges, got shape {edge_maps.shape}")
        terms = []
        for grade, (rows, cols, edges, gather) in enumerate(topology.shifted_coboundary):
            if len(rows) == 0 or (grade + 1) not in left or grade not in right:
                continue
            left_hi = left[grade + 1].batch()[..., rows]
            right_lo = right[grade].batch()[..., cols]
            if edge_maps is not None:
                right_lo = edge_maps[edges](right_lo)
            terms.append(gather * (left_hi & right_lo).field())
        if not terms:
            raise ValueError("no overlapping shifted coboundary grades between left and right MultiChains")
        return reduce(add, terms)

    @classmethod
    def diagonal(cls, weights: MultiChain | Sequence[Extensor | Sparse | None]) -> ChainMap:
        """Places per-grade field weights, per-site map fields, or square `Sparse` operators on the
        grade diagonal `(k, k)`."""
        mapping = {}
        n_grades = 0
        for grade, entry in enumerate(weights):
            n_grades = grade + 1
            if entry is None:
                continue
            if isinstance(entry, Sparse):
                if entry.shape[0] != entry.shape[1]:
                    raise ValueError(f"diagonal block at grade {grade} must be square, got {entry.shape}")
                mapping[(grade, grade)] = entry
            elif isinstance(entry, Extensor):
                mapping[(grade, grade)] = spdiag(entry)
            else:
                raise TypeError(
                    f"diagonal entry at grade {grade} must be an Extensor, Sparse, or None, "
                    f"got {type(entry).__name__}"
                )
        return cls(mapping, n_grades=n_grades)

    @classmethod
    def identity(cls, counts: tuple[int, ...]) -> ChainMap:
        """Algebra-free identity operator over grades with site counts `counts`."""
        return cls(
            {(grade, grade): _identity_sparse(count) for grade, count in enumerate(counts)},
            n_grades=len(counts),
        )

    @classmethod
    def parity(cls, counts: tuple[int, ...]) -> ChainMap:
        """Simplicial grade involution operator `(-1)^k` acting as `+1` on even grades and `-1` on
        odd grades."""
        blocks = {}
        for grade, count in enumerate(counts):
            index = np.arange(count, dtype=np.intp)
            sign = 1.0 if grade % 2 == 0 else -1.0
            blocks[(grade, grade)] = Sparse(np.full(count, sign, dtype=float), index, index, (count, count))
        return cls(blocks, n_grades=len(counts))

    # --- inspection -------------------------------------------------------------------

    @property
    def blocks(self) -> MappingProxyType:
        """Read-only view of active `(dst_grade, src_grade) -> block` entries."""
        return MappingProxyType(self._blocks)

    @property
    def n_grades(self) -> int:
        return self._n_grades

    @property
    def grade_sizes(self) -> tuple[int | None, ...]:
        """Site count at each grade inferred from active blocks, or `None` for untouched grades."""
        sizes = [None] * self._n_grades
        for (dst, src), block in self._blocks.items():
            sizes[dst] = block.shape[0]
            sizes[src] = block.shape[1]
        return tuple(sizes)

    @property
    def _context(self) -> Context | None:
        contexts = [block.cells.context for block in self._blocks.values() if isinstance(block, SparseExtensor)]
        if not contexts:
            return None
        return binding_context(contexts[0], tuple(contexts[1:]))

    def __len__(self) -> int:
        return len(self._blocks)

    def __bool__(self) -> bool:
        return bool(self._blocks)

    def __contains__(self, key: object) -> bool:
        return key in self._blocks

    def __getitem__(self, key: tuple[int, int]) -> Sparse:
        return self._blocks[key]

    # --- application and composition --------------------------------------------------

    def apply(self, chain: MultiChain) -> MultiChain:
        """Evaluates every active `(dst, src)` block on populated grades of `chain` and sums
        contributions per destination grade."""
        n_grades = max(self._n_grades, len(chain))
        accum = [None] * n_grades
        for (dst, src), block in self._blocks.items():
            if src not in chain:
                continue
            term = _apply_block(block, chain[src])
            accum[dst] = term if accum[dst] is None else accum[dst] + term
        return MultiChain(*accum)

    def compose(self, other: ChainMap) -> ChainMap:
        """Composes matching `(dst, mid)` and `(mid, src)` blocks across intermediate grades,
        summing parallel paths and dropping identically zero blocks."""
        accum = {}
        for (dst, mid), left in self._blocks.items():
            for (other_dst, src), right in other._blocks.items():
                if mid != other_dst:
                    continue
                product = _compose_blocks(left, right)
                key = (dst, src)
                accum[key] = product if key not in accum else _add_blocks(accum[key], product)
        return ChainMap(accum, n_grades=max(self._n_grades, other._n_grades))

    def __call__(self, operand: MultiChain | ChainMap) -> MultiChain | ChainMap:
        """Applying a `ChainMap` to a `MultiChain` maps chains across grades; applying it to
        another `ChainMap` composes the two graded operators."""
        if isinstance(operand, MultiChain):
            return self.apply(operand)
        if isinstance(operand, ChainMap):
            return self.compose(operand)
        raise TypeError(f"ChainMap applies to a MultiChain or ChainMap, not {type(operand).__name__}")

    def _applied_by(self, operator: Extensor | MultiChain) -> ChainMap:
        if isinstance(operator, MultiChain):
            return ChainMap.diagonal(operator).compose(self)
        if operator.gatype.fields:
            raise TypeError(
                f"a single-grade field map {operator.gatype.signature} cannot compose with a ChainMap"
            )
        return ChainMap(
            {key: operator(block) for key, block in self._blocks.items()},
            n_grades=self._n_grades,
        )

    # --- adjugate, adjoint, and algebraic operators -----------------------------------

    def adjugate(self) -> ChainMap:
        """Swaps `(dst, src)` to `(src, dst)` and takes each block's metric-free `.adjugate()`,
        preserving complementary `MultiChain` pairings."""
        return ChainMap(
            {(src, dst): _adjugate_block(block) for (dst, src), block in self._blocks.items()},
            n_grades=self._n_grades,
        )

    def adjoint(self) -> ChainMap:
        """Swaps `(dst, src)` to `(src, dst)` and takes each block's metric `.adjoint()`."""
        return ChainMap(
            {(src, dst): _adjoint_block(block) for (dst, src), block in self._blocks.items()},
            n_grades=self._n_grades,
        )

    def __pos__(self) -> ChainMap:
        return self

    def __neg__(self) -> ChainMap:
        return ChainMap({key: -block for key, block in self._blocks.items()}, n_grades=self._n_grades)

    def _scalar_diagonal(self, factor: Any) -> ChainMap:
        sizes = self.grade_sizes
        ctx = self._context
        blocks = {
            (grade, grade): _diagonal_block(factor, count, ctx)
            for grade, count in enumerate(sizes)
            if count is not None
        }
        if not blocks:
            raise ValueError("cannot add a scalar diagonal to an empty ChainMap with unknown grade sizes")
        return ChainMap(blocks, n_grades=self._n_grades)

    def __add__(self, other: object) -> ChainMap | NotImplementedType:
        if isinstance(other, MultiChain):
            other = ChainMap.diagonal(other)
        elif _is_scalar_operand(other) or _is_site_free_algebraic(other):
            other = self._scalar_diagonal(other)
        elif not isinstance(other, ChainMap):
            return NotImplemented
        merged = dict(self._blocks)
        for key, block in other._blocks.items():
            merged[key] = block if key not in merged else _add_blocks(merged[key], block)
        return ChainMap(merged, n_grades=max(self._n_grades, other._n_grades))

    def __radd__(self, other: object) -> ChainMap | NotImplementedType:
        return self.__add__(other)

    def __sub__(self, other: object) -> ChainMap | NotImplementedType:
        if isinstance(other, ChainMap):
            return self + (-other)
        if isinstance(other, MultiChain):
            return self + (-ChainMap.diagonal(other))
        if _is_scalar_operand(other) or _is_site_free_algebraic(other):
            return self + self._scalar_diagonal(-other)
        return NotImplemented

    def __rsub__(self, other: object) -> ChainMap | NotImplementedType:
        if isinstance(other, MultiChain):
            return ChainMap.diagonal(other) + (-self)
        if _is_scalar_operand(other) or _is_site_free_algebraic(other):
            return self._scalar_diagonal(other) + (-self)
        return NotImplemented

    def __mul__(self, other: object) -> MultiChain | ChainMap | NotImplementedType:
        if isinstance(other, MultiChain):
            return self.apply(other)
        if isinstance(other, ChainMap):
            return self.compose(other)
        if _is_scalar_operand(other) or _is_site_free_algebraic(other):
            ctx = self._context
            return ChainMap(
                {key: _scale_block(block, other, right=True, context=ctx) for key, block in self._blocks.items()},
                n_grades=self._n_grades,
            )
        return NotImplemented

    def __rmul__(self, other: object) -> ChainMap | NotImplementedType:
        if _is_scalar_operand(other) or _is_site_free_algebraic(other):
            ctx = self._context
            return ChainMap(
                {key: _scale_block(block, other, right=False, context=ctx) for key, block in self._blocks.items()},
                n_grades=self._n_grades,
            )
        return NotImplemented

    def __truediv__(self, other: object) -> ChainMap | NotImplementedType:
        if isinstance(other, Number):
            return ChainMap({key: block / other for key, block in self._blocks.items()}, n_grades=self._n_grades)
        return NotImplemented

    # --- solver boundary --------------------------------------------------------------

    def to_linear_operator(
        self,
        template: MultiChain,
        out_template: MultiChain | None = None,
    ) -> Any:
        """Wraps this `ChainMap` as a matrix-free `scipy.sparse.linalg.LinearOperator` over the
        flat packed degrees of freedom defined by `template` (and optional `out_template`)."""
        from scipy.sparse.linalg import LinearOperator

        ctx = template.context
        if ctx is None:
            raise ValueError("to_linear_operator requires a non-empty template MultiChain")
        dtype = np.dtype(ctx.dtype)
        n_in = template.size
        probe = template.unpack(np.zeros(n_in, dtype=dtype))
        if out_template is not None:
            out_grades = out_template.grades
            out_sizes = {grade: prod(out_template[grade].structural_shape) for grade in out_grades}
        else:
            sample = self(probe)
            if set(sample.grades).issubset(set(template.grades)):
                out_grades = template.grades
                out_sizes = {
                    grade: prod((sample[grade] if grade in sample else template[grade]).structural_shape)
                    for grade in out_grades
                }
            else:
                out_grades = sample.grades
                out_sizes = {grade: prod(sample[grade].structural_shape) for grade in out_grades}
        n_out = sum(out_sizes.values())

        def pack_output(result: MultiChain, leading: tuple[int, ...]) -> np.ndarray:
            pieces = [
                np.asarray(result[grade].kernel, dtype=dtype).reshape(leading + (out_sizes[grade],))
                if grade in result
                else np.zeros(leading + (out_sizes[grade],), dtype=dtype)
                for grade in out_grades
            ]
            return np.concatenate(pieces, axis=-1) if pieces else np.zeros(leading + (0,), dtype=dtype)

        def matvec(vector: np.ndarray) -> np.ndarray:
            return pack_output(self(probe.unpack(np.asarray(vector, dtype=dtype))), ())

        def matmat(matrix: np.ndarray) -> np.ndarray:
            cols = np.asarray(matrix, dtype=dtype)
            return pack_output(self(probe.unpack(cols.T)), (cols.shape[1],)).T

        return LinearOperator((n_out, n_in), matvec=matvec, matmat=matmat, dtype=dtype)

    def __repr__(self) -> str:
        entries = ", ".join(f"{dst}<-{src}: {block.shape}" for (dst, src), block in sorted(self._blocks.items()))
        return f"ChainMap({entries or 'empty'}, n_grades={self._n_grades})"
