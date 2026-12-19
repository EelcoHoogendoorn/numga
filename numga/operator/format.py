"""An extensor displays its batch shape and oriented type above the coefficient array.
The blade axes follow any batch and field axes, with the output first. `pretty` labels the
coefficient table by blade. `blade_sum` writes a single multivector as a sum of blade
terms. For individual maps, `formula` expands each output blade as a polynomial in
blade-labelled inputs and `python_code` emits a standalone Python function over plain
indexable sequences.

Signed basis layouts (`SubSpace.signs`) appear explicitly in `formula` and `coefficient_table`
headers so negated basis blades (`-zx` versus `xz`) read directly from the labels, whereas
`python_code` indexes raw positional slots `a0[0]` matching the extensor's underlying kernel array.
Formula and Python code views of exact tables are illustrated in `docs/internals.md`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from itertools import product
from math import comb, prod
from typing import TYPE_CHECKING

import numpy as np

from numga.gatype import Orientation

if TYPE_CHECKING:
    from numga.extensor import Extensor
    from numga.subspace import SubSpace


class DisplayText(str):
    """Keep spacing and line breaks when a notebook displays a cell's last expression."""

    def _repr_pretty_(self, printer, cycle: bool) -> None:
        printer.text(self)


def _axis_name(space: SubSpace, orientation: Orientation) -> str:
    """Name a support from its own blades without constructing the full algebra."""
    intrinsic = orientation is Orientation.intrinsic
    sign = "-" if intrinsic else "+"
    dimension = space.algebra.dimension
    grades = {mask.bit_count() for mask in space.masks}
    if not grades:
        return "Empty" + sign
    if len(grades) == 1:
        grade, = grades
        size = comb(dimension, grade)
        degree = dimension - grade if intrinsic and grade else grade
        names = ("scalar", "vector", "bivector", "trivector", "quadvector")
        name = names[degree] if degree < len(names) else f"{degree}-vector"
        if intrinsic and grade:
            name = "anti" + name
        elif grade == dimension and grade:
            name = "pseudoscalar"
    elif len({grade % 2 for grade in grades}) == 1:
        name = "odd" if min(grades) % 2 else "even"
        size = 1 << (dimension - 1)
    else:
        name = "multivector"
        size = 1 << dimension
    label = name.capitalize() + sign
    if len(space) == size:
        return label
    blades = ", ".join(space.blade_names) if len(space) <= 4 else f"{len(space)} blades"
    return f"{label}{{{blades}}}"


def _signature(extensor: Extensor) -> str:
    axes = [_axis_name(space, orientation)
            for space, orientation in zip(extensor.axes, extensor.gatype.orientations)]
    for axis, sites in extensor.gatype.fields:
        axes[axis] += f"[{sites}]"
    output, *inputs = axes
    if inputs:
        arguments = inputs[0] if len(inputs) == 1 else f"({', '.join(inputs)})"
        output += f" <- {arguments}"
    return f"{list(extensor.shape)} {output}"


def display(extensor: Extensor) -> str:
    """The backend controls rounding and elision of the raw coordinates."""
    kernel = extensor.kernel.values if extensor.context.is_exact else extensor.kernel
    return f"{_signature(extensor)}\n{kernel}"


def pretty(extensor: Extensor) -> str:
    """Show the same signature above a bounded selection of labelled tables."""
    return DisplayText(f"{_signature(extensor)}\n{coefficient_table(extensor, preview=True)}")


def _coordinates(extensor: Extensor, index: tuple[int, ...] = ()) -> np.ndarray:
    """Select batch and site indices before transferring coefficients to the host."""
    if extensor.context.is_exact:
        return extensor.kernel.values[index]
    kernel = extensor.kernel[index] if index else extensor.kernel
    if extensor.context.key[0] == "torch":
        return kernel.numpy(force=True)
    return np.asarray(kernel)


def expressions(extensor: Extensor, component: Callable) -> list[str]:
    """Expanding every non-zero kernel entry produces one sum-of-products string per output blade,
    formatting input factors via `component(axis, index)`."""
    kernel = _coordinates(extensor)
    result = []
    for output in range(len(extensor.output_subspace)):
        terms = []
        for indices in product(*(range(len(axis)) for axis in extensor.input_subspaces)):
            coefficient = kernel[(output,) + indices].item()
            if not coefficient:
                continue
            factors = [component(axis, index) for axis, index in enumerate(indices)]
            magnitude = abs(coefficient)
            if magnitude != 1 or not factors:
                factors.insert(0, str(int(magnitude)) if int(magnitude) == magnitude else str(magnitude))
            terms.append(("-" if coefficient < 0 else "+", " * ".join(factors)))
        expression = " ".join(f"{sign} {term}" for sign, term in terms)
        result.append(expression.removeprefix("+ ") or "0")
    return result


def formula(extensor: Extensor) -> str:
    """Formatting each output blade as a signed polynomial labels input coordinates by blade name
    (`out[x] = a0[1] * a1[x] + ...`)."""
    def blade(space: SubSpace, index: int) -> str:
        return ("-" if space.signs[index] < 0 else "") + extensor.algebra.blade_name(space.masks[index])

    terms = expressions(extensor, lambda axis, index: f"a{axis}[{blade(extensor.input_subspaces[axis], index)}]")
    return "\n".join(f"out[{blade(extensor.output_subspace, index)}] = {term}"
                     for index, term in enumerate(terms))


def number(coefficient: complex, precision: int, *, suppress: bool = False, blade: str = "1") -> str:
    """Write a scalar or one blade term at the requested precision."""
    def real(part: float) -> str:
        if abs(part) >= 1e8 or (not suppress and 0 < abs(part) < max(1e-4, 10.0 ** -precision)):
            return np.format_float_scientific(part, precision=precision, trim="-", exp_digits=1)
        return np.format_float_positional(round(part, precision) + 0.0, precision=precision, trim="-")

    scalar = complex(coefficient)
    if blade.startswith("-"):
        blade, scalar = blade[1:], -scalar
    text = real(scalar.real)
    if scalar.imag:
        magnitude = real(abs(scalar.imag))
        if magnitude != "0":
            unit = "i" if magnitude == "1" else magnitude + "i"
            if text == "0":
                text = ("-" if scalar.imag < 0 else "") + unit
            else:
                text += ("-" if scalar.imag < 0 else "+") + unit
                if blade != "1":
                    text = f"({text})"
    if blade == "1" or text == "0":
        return text
    if text in ("1", "-1"):
        return text.removesuffix("1") + blade
    return f"{text} {blade}"


def blade_sum(extensor: Extensor) -> str:
    if extensor.arity or extensor.ndim or extensor.gatype.has_fields:
        raise ValueError("blade_sum requires a single multivector")
    options = np.get_printoptions()
    terms = []
    for blade, value in zip(extensor.output_subspace.blade_names, _coordinates(extensor)):
        term = number(value, options["precision"], suppress=options["suppress"], blade=blade)
        if term == "0":
            continue
        if terms:
            term = " - " + term[1:] if term.startswith("-") else " + " + term
        terms.append(term)
    return DisplayText("".join(terms) or "0")


def _table(rows: Iterable[tuple[str, np.ndarray | None]], columns: tuple[str, ...], *, corner: str = "") -> str:
    options = np.get_printoptions()
    cells = [[corner, *columns]]
    for label, row in rows:
        if row is None:
            cells.append([label, *([""] * len(columns))])
        else:
            cells.append([label, *(number(v, options["precision"], suppress=options["suppress"]) for v in row)])
    widths = [max(map(len, column)) for column in zip(*cells)]
    lines = []
    for row in cells:
        label = row[0].ljust(widths[0]) + "  " if widths[0] else ""
        lines.append((label + "  ".join(cell.rjust(width) for cell, width in zip(row[1:], widths[1:]))).rstrip())
    return "\n".join(lines)


def _sample(shape: tuple[int, ...], limit: int) -> Iterator[tuple[int, ...]]:
    """Show both ends of a series. Split the budget between opposite faces of a grid."""
    if prod(shape) <= limit:
        yield from np.ndindex(shape)
    elif limit == 2:
        yield (0,) * len(shape)
        yield tuple(n - 1 for n in shape)
    elif len(shape) == 1:
        half = limit // 2
        for i in range(half):
            yield (i,)
        for i in range(shape[0] - half, shape[0]):
            yield (i,)
    else:
        ends = (0, shape[0] - 1) if shape[0] > 1 else (0,)
        for i in ends:
            for tail in _sample(shape[1:], limit // len(ends)):
                yield (i, *tail)


def coefficient_table(extensor: Extensor, *, preview: bool = False) -> str:
    """Values have one row per batch and site. A linear map has one row per output blade.
    For two or more inputs the last two span the rows and columns. Each output blade
    labels the upper left corner of its table for each choice of earlier inputs."""
    shape = tuple(extensor.shape) + extensor.gatype.site_shape
    if 0 in shape:
        return "[]"
    if any(not len(axis) for axis in extensor.axes):
        return "0"

    def location(index: tuple[int, ...]) -> str:
        labels = []
        if extensor.ndim:
            batch = list(index[:extensor.ndim])
            labels.append(str(batch) if preview else f"batch {batch}")
        for (axis, _), site in zip(extensor.gatype.fields, index[extensor.ndim:]):
            axis_name = "output" if axis == 0 else f"input {axis}"
            labels.append(f"{axis_name} site {site}")
        return ", ".join(labels)

    def entries() -> Iterator[tuple[str, np.ndarray | None]]:
        limit = 4 if extensor.arity else 8
        if not preview or prod(shape) <= limit:
            kernel = _coordinates(extensor)
            for index in np.ndindex(shape):
                yield location(index), kernel[index]
            return
        previous = -1
        for index in _sample(shape, limit):
            position = np.ravel_multi_index(index, shape)
            if position > previous + 1:
                yield "...", None
            yield location(index), _coordinates(extensor, index)
            previous = position

    if not extensor.arity:
        return _table(entries(), extensor.output_subspace.blade_names)

    *fixed, rows, columns = (space.blade_names for space in extensor.axes)
    tables = []
    for label, value in entries():
        if value is None:
            tables.append("...")
            continue
        for index in np.ndindex(value.shape[:-2]):
            labels = [label] if label else []
            corner = fixed[0][index[0]] if fixed else ""
            for axis, blades in enumerate(fixed[1:], start=1):
                labels.append(f"input {axis} {blades[index[axis]]}")
            title = ", ".join(labels)
            table = _table(zip(rows, value[index]), columns, corner=corner)
            tables.append(f"{title}:\n{table}" if title else table)
    return "\n\n".join(tables)


def python_code(extensor: Extensor, function_name: str = "apply") -> str:
    """Standalone Python source defines `function_name(a0, ...)` returning the output blade
    coefficients as a list of polynomial expressions."""
    terms = expressions(extensor, lambda axis, index: f"a{axis}[{index}]")
    arguments = ", ".join(f"a{axis}" for axis in range(extensor.arity))
    return (f"def {function_name}({arguments}):\n"
            + "    return [\n"
            + "".join(f"        {term},\n" for term in terms)
            + "    ]\n")
