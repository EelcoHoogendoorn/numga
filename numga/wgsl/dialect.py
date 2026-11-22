"""Shaders in the `numga` WGSL dialect write geometric algebra expressions directly inside WGSL using
`numga` operators, methods, basis blades (`mv.t`), and `GAType` identity maps (`a & b`, `a ^ b`,
`a | b`, `a * b`, `rotor >> point`, `gauge(direction)`, `x.dual()`, `Antivector - time * (mv.t & Antivector)`),
with arithmetic and bitwise operator precedence matching Python. Every non-scalar nullary or unary
`GAType` is lowered to a flat struct of `f32` blade coefficients, and each algebraic operation
compiles to a generated WGSL function obtained by evaluating `numga` once over `Polynomial`
coefficients in `SymbolicContext`. Compile-time blades, `GAType` maps, and module `const` or `let`
algebraic values fold directly into those polynomials as float literals.

At runtime, scalars of either orientation are stored as `f32` measured against `+1`, while retaining
their intrinsic or extrinsic orientation throughout algebraic expressions so quotients such as
`facet / (facet & corner)` preserve orientation just as in Python before passing as plain `f32`
values to WGSL builtins, comparisons, and scalar fields. Composite structs whose fields are algebraic
types, scalars, or numeric vectors (`vec2`, `vec3`, `vec4`) support memberwise addition, subtraction,
negation, and scalar multiplication or division for state integration and sample accumulation.

Values returned from a `@vertex` stage struct cross to the `@fragment` stage without manual
`@location` numbering. Builtin fields keep their attributes, while all remaining algebraic, scalar,
and vector fields with matching numeric type and `@interpolate` attributes are packed four components
per `@location` in declaration order (up to WebGPU's sixteen inter-stage locations) and reassembled on
member access in the fragment stage so linearly interpolated multivectors cross intact regardless of
blade count.

Python constants passed at compile time bind by name, declaring unsigned integers as `u32`, floats as
`f32`, and length-two-to-four numeric arrays as `vecN<f32>`, while folding nullary or unary `Extensor`
constants (restricted to their nonzero blade support when nullary) into the operations that reference
them. Length-two-to-four `Extensor` batches such as `stack((mv.x, mv.y, mv.z))` broadcast componentwise
against matching batches or `vecN<f32>` vectors, pack into `vecN<f32>` once reduced to scalars
(`axes & point`), or contract via `.sum()` (`(axes.dual() * place).sum()`). Module-scope `var<uniform>`
declarations are gathered into a single `@binding(0)` struct ahead of storage buffers, textures, and
samplers bound in declaration order. Orientation rules across algebraic expressions follow
`docs/orientation.md`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import operator
import re
from typing import Any

import numpy as np

from numga import Algebra, Orientation
from numga.backend.context import Context
from numga.backend.numpy import NumpyContext
from numga.extensor import Extensor
from numga.gatype import GAType, GATypeError
from numga.units import Unit, UnitGrid, dim, exp_unit, remap_grid_subspaces


# --- symbolic coefficients -------------------------------------------------------------
class Polynomial:
    """Multivariate polynomials in named shader scalar inputs record the exact algebraic combinations
    produced by evaluating `numga` operations symbolically."""

    __slots__ = ("terms",)

    def __init__(self, terms: Mapping[tuple, float]) -> None:
        self.terms = {monomial: coefficient for monomial, coefficient in terms.items() if coefficient != 0}

    @staticmethod
    def variable(name: str) -> Polynomial:
        return Polynomial({(name,): 1.0})

    @staticmethod
    def constant(value: object) -> Polynomial:
        return value if isinstance(value, Polynomial) else Polynomial({(): float(value)})

    def __add__(self, other: object) -> Polynomial:
        terms = dict(self.terms)
        for monomial, coefficient in Polynomial.constant(other).terms.items():
            terms[monomial] = terms.get(monomial, 0.0) + coefficient
        return Polynomial(terms)

    __radd__ = __add__

    def __neg__(self) -> Polynomial:
        return Polynomial({monomial: -coefficient for monomial, coefficient in self.terms.items()})

    def __sub__(self, other: object) -> Polynomial:
        return self + (-Polynomial.constant(other))

    def __rsub__(self, other: object) -> Polynomial:
        return Polynomial.constant(other) - self

    def __mul__(self, other: object) -> Polynomial:
        terms = {}
        for left, a in self.terms.items():
            for right, b in Polynomial.constant(other).terms.items():
                monomial = tuple(sorted(left + right))
                terms[monomial] = terms.get(monomial, 0.0) + a * b
        return Polynomial(terms)

    __rmul__ = __mul__

    def __truediv__(self, other: object) -> Polynomial:
        return self * (1.0 / float(other))

    def __float__(self) -> float:
        if set(self.terms) - {()}:
            raise TypeError("a polynomial in shader values is not a number")
        return self.terms.get((), 0.0)


class SymbolicContext(NumpyContext):
    """Dense object-array storage lets `numga` evaluate multivector kernels over `Polynomial` and float entries."""

    def __init__(self, algebra: Algebra, *, units: bool = False) -> None:
        object.__setattr__(self, "_algebra", algebra)
        object.__setattr__(self, "_dtype", np.dtype(object))
        Context.__init__(self, "dense", units=units)

    @property
    def key(self) -> tuple[object, ...]:
        return ("symbolic", self._units)

    def _with_units(self, units: bool) -> SymbolicContext:
        return SymbolicContext(self._algebra, units=units)

    def prepare_kernel(self, coefficients: object) -> np.ndarray:
        return np.array(coefficients, dtype=object, copy=True)

    def prepare_scalar(self, scalar: object) -> object:
        return scalar


def literal(number: float) -> str:
    """Format a finite Python float with an explicit decimal point or exponent so WGSL parses it as
    a floating-point literal."""
    number = float(number)
    if not np.isfinite(number):
        raise ValueError(f"{number} has no WGSL literal")
    text = repr(number)
    return text if any(mark in text for mark in ".e") else text + ".0"


def polynomial_text(coefficient: object) -> str:
    """Format a symbolic `Polynomial` coefficient into deterministic sums and products of WGSL
    parameter expressions, returning `"0.0"` when empty."""
    if not isinstance(coefficient, Polynomial):
        return literal(coefficient)
    text = ""
    for monomial, number in sorted(coefficient.terms.items(), key=lambda term: (len(term[0]), term[0])):
        factors = list(monomial) if abs(number) == 1 else [literal(abs(number))] + list(monomial)
        body = " * ".join(factors) or literal(abs(number))
        text += ((" - " if number < 0 else " + ") if text else ("-" if number < 0 else "")) + body
    return text or "0.0"


# --- tokens ----------------------------------------------------------------------------
_TOKEN = re.compile(r"""
    (?P<space>\s+)
  | (?P<comment>//[^\n]*|/\*.*?\*/)
  | (?P<number>0[xX][0-9a-fA-F]+[iu]?|(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?[fh]?|\d+[eE][+-]?\d+[fh]?|\d+[fhiu]?)
  | (?P<name>[A-Za-z_]\w*)
  | (?P<symbol><<=|>>=|\*\*|->|&&|\|\||==|!=|<=|>=|<<|>>|\+=|-=|\*=|/=|%=|&=|\|=|\^=|\+\+|--|[-+*/%&|^!~<>=(){}\[\],;:.@])
""", re.VERBOSE | re.DOTALL)


@dataclass
class Token:
    kind: str
    text: str
    line: int


# Identifiers matching unused WGSL reserved words such as `null` gain a trailing underscore during tokenization.
_RESERVED = set("""NULL Self abstract active alignas alignof as asm asm_fragment async attribute auto await become
cast catch class co_await co_return co_yield coherent column_major common compile compile_fragment concept
const_cast consteval constexpr constinit crate debugger decltype delete demote demote_to_helper do
dynamic_cast enum explicit export extends extern external fallthrough filter final finally friend from fxgroup
get goto groupshared highp impl implements import inline instanceof interface layout lowp macro macro_rules
match mediump meta mod module move mut mutable namespace new nil noexcept noinline nointerpolation
non_coherent noncoherent noperspective null nullptr of operator package packoffset partition pass patch
pixelfragment precise precision premerge priv protected pub public readonly ref regardless register
reinterpret_cast require resource restrict self set shared sizeof smooth snorm static static_assert
static_cast std subroutine super target template this thread_local throw trait try type typedef typeid
typename typeof union unless unorm unsafe unsized use using varying virtual volatile wgsl where with
writeonly yield""".split())


def tokens(source: str) -> list[Token]:
    found, position, line = [], 0, 1
    while position < len(source):
        match = _TOKEN.match(source, position)
        if match is None:
            raise SyntaxError(f"line {line}: unexpected {source[position]!r}")
        if match.lastgroup not in ("space", "comment"):
            text = match.group() + ("_" if match.group() in _RESERVED else "")
            found.append(Token(match.lastgroup, text, line))
        line += match.group().count("\n")
        position = match.end()
    return found + [Token("end", "", line)]


# --- syntax ----------------------------------------------------------------------------
@dataclass
class Name:
    id: str
    line: int


@dataclass
class Literal:
    text: str
    line: int


@dataclass
class TypeName:
    text: str
    line: int


@dataclass
class Member:
    object: Any
    name: str
    line: int


@dataclass
class Index:
    object: Any
    index: Any
    line: int


@dataclass
class Call:
    callee: Any
    arguments: list
    line: int


@dataclass
class Unary:
    operator: str
    operand: Any
    line: int


@dataclass
class Binary:
    operator: str
    left: Any
    right: Any
    line: int


@dataclass
class Declaration:
    kind: str
    name: str
    type: str | None
    value: Any
    line: int
    space: str | None = None
    attributes: list = field(default_factory=list)


@dataclass
class Assignment:
    target: Any
    operator: str
    value: Any
    line: int


@dataclass
class Step:
    target: Any
    operator: str
    line: int


@dataclass
class If:
    condition: Any
    then: list
    otherwise: Any
    line: int


@dataclass
class For:
    initial: Any
    condition: Any
    update: Any
    body: list
    line: int


@dataclass
class While:
    condition: Any
    body: list
    line: int


@dataclass
class Loop:
    body: list
    continuing: list | None
    line: int


@dataclass
class Jump:
    keyword: str
    value: Any
    line: int


@dataclass
class Evaluate:
    expression: Any
    line: int


@dataclass
class Struct:
    name: str
    members: list
    line: int


@dataclass
class Function:
    attributes: list
    name: str
    parameters: list
    result_attributes: list
    result: str | None
    body: list
    line: int


@dataclass
class Directive:
    text: str
    line: int


@dataclass
class Alias:
    name: str
    type: str
    line: int


# Arithmetic and bitwise operator precedences follow Python so `numga` expressions parse identically,
# while logical and comparison operators follow WGSL.
_BINARY = {"||": 1, "&&": 2, "==": 3, "!=": 3, "<": 3, ">": 3, "<=": 3, ">=": 3, "|": 4, "^": 5, "&": 6,
           "<<": 7, ">>": 7, "+": 8, "-": 8, "*": 9, "/": 9, "%": 9}
_ASSIGNMENTS = {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="}
_TEMPLATED = {"vec2", "vec3", "vec4", "array", "bitcast", "ptr", "atomic"} | {
    f"mat{columns}x{rows}" for columns in (2, 3, 4) for rows in (2, 3, 4)}


class Parser:
    def __init__(self, source: str) -> None:
        self.tokens = tokens(source)
        self.position = 0

    def peek(self, offset: int = 0) -> Token:
        return self.tokens[min(self.position + offset, len(self.tokens) - 1)]

    def take(self) -> Token:
        token = self.peek()
        self.position += 1
        return token

    def accept(self, text: str) -> bool:
        if self.peek().text == text and self.peek().kind != "end":
            self.position += 1
            return True
        return False

    def expect(self, text: str) -> Token:
        token = self.peek()
        if token.text == ">" or text != ">" or token.text != ">>":
            if token.text != text:
                raise SyntaxError(f"line {token.line}: expected {text!r}, found {token.text!r}")
            return self.take()
        # Splitting a `>>` token consumes the inner closing `>` of nested template arguments while leaving the outer `>` next.
        token.text = ">"
        return Token("symbol", ">", token.line)

    def name(self) -> str:
        token = self.take()
        if token.kind != "name":
            raise SyntaxError(f"line {token.line}: expected a name, found {token.text!r}")
        return token.text

    # --- module
    def module(self) -> list:
        items = []
        while self.peek().kind != "end":
            line = self.peek().line
            attributes = self.attributes()
            word = self.peek().text
            if word == "struct":
                items.append(self.struct())
            elif word == "fn":
                items.append(self.function(attributes))
            elif word in ("var", "const", "override", "let"):
                declaration = self.declaration()
                declaration.attributes = attributes
                self.expect(";")
                items.append(declaration)
            elif word == "alias":
                self.take()
                name = self.name()
                self.expect("=")
                items.append(Alias(name, self.type(), line))
                self.expect(";")
            elif word in ("enable", "requires", "diagnostic", "const_assert"):
                text = []
                while not self.accept(";"):
                    text.append(self.take().text)
                items.append(Directive(" ".join(text) + ";", line))
            else:
                raise SyntaxError(f"line {line}: unexpected {word!r} at module scope")
        return items

    def attributes(self) -> list[str]:
        found = []
        while self.accept("@"):
            text = "@" + self.name()
            if self.peek().text == "(":
                text += self.balanced()
            found.append(text)
        return found

    def balanced(self) -> str:
        depth, text = 0, ""
        while True:
            token = self.take()
            depth += {"(": 1, ")": -1}.get(token.text, 0)
            text += token.text + (" " if token.text == "," else "")
            if depth == 0:
                return text

    def struct(self) -> Struct:
        line = self.take().line
        name = self.name()
        self.expect("{")
        members = []
        while not self.accept("}"):
            attributes = self.attributes()
            member = self.name()
            self.expect(":")
            members.append((attributes, member, self.type()))
            self.accept(",")
        self.accept(";")
        return Struct(name, members, line)

    def function(self, attributes: list) -> Function:
        line = self.take().line
        name = self.name()
        self.expect("(")
        parameters = []
        while not self.accept(")"):
            parameter_attributes = self.attributes()
            parameter = self.name()
            self.expect(":")
            parameters.append((parameter_attributes, parameter, self.type()))
            self.accept(",")
        result_attributes, result = [], None
        if self.accept("->"):
            result_attributes = self.attributes()
            result = self.type()
        return Function(attributes, name, parameters, result_attributes, result, self.block(), line)

    def type(self) -> str:
        name = self.name()
        if self.peek().text not in ("<", "<<"):
            return normalized_type(name)
        self.expect("<")
        arguments = []
        while True:
            if self.peek().kind == "name":
                arguments.append(self.type())
            else:
                arguments.append(self.take().text)
            if not self.accept(","):
                break
            if self.peek().text in (">", ">>"):
                break
        self.expect(">")
        return normalized_type(f"{name}<{', '.join(arguments)}>")

    # --- statements
    def block(self) -> list:
        self.expect("{")
        statements = []
        while not self.accept("}"):
            statements.append(self.statement())
        return statements

    def declaration(self) -> Declaration:
        token = self.take()
        space = None
        if token.text == "var" and self.peek().text == "<":
            self.take()
            parts = [self.name()]
            while self.accept(","):
                parts.append(self.name())
            self.expect(">")
            space = ", ".join(parts)
        name = self.name()
        declared = self.type() if self.accept(":") else None
        value = self.expression() if self.accept("=") else None
        return Declaration(token.text, name, declared, value, token.line, space)

    def statement(self) -> Any:
        token = self.peek()
        word = token.text if token.kind == "name" else None
        if token.text == "{":
            return If(Literal("true", token.line), self.block(), None, token.line)
        if word in ("let", "var", "const"):
            declaration = self.declaration()
            self.expect(";")
            return declaration
        if word == "if":
            return self.conditional()
        if word == "for":
            self.take()
            self.expect("(")
            initial = None if self.peek().text == ";" else self.simple()
            self.expect(";")
            condition = None if self.peek().text == ";" else self.expression()
            self.expect(";")
            update = None if self.peek().text == ")" else self.simple()
            self.expect(")")
            return For(initial, condition, update, self.block(), token.line)
        if word == "while":
            self.take()
            return While(self.expression(), self.block(), token.line)
        if word == "loop":
            self.take()
            self.expect("{")
            body, continuing = [], None
            while not self.accept("}"):
                if self.accept("continuing"):
                    continuing = self.block()
                else:
                    body.append(self.statement())
            return Loop(body, continuing, token.line)
        if word in ("break", "continue", "return", "discard"):
            self.take()
            if word == "break" and self.accept("if"):
                word = "break if"
            value = None if self.peek().text == ";" else self.expression()
            self.expect(";")
            return Jump(word, value, token.line)
        statement = self.simple()
        self.expect(";")
        return statement

    def conditional(self) -> If:
        line = self.take().line
        condition = self.expression()
        then = self.block()
        otherwise = None
        if self.accept("else"):
            otherwise = self.conditional() if self.peek().text == "if" else self.block()
        return If(condition, then, otherwise, line)

    def simple(self) -> Any:
        token = self.peek()
        if token.text in ("let", "var", "const"):
            return self.declaration()
        if token.text == "_" and self.peek(1).text == "=":
            self.take(), self.take()
            return Assignment(Name("_", token.line), "=", self.expression(), token.line)
        target = self.expression()
        if self.peek().text in _ASSIGNMENTS:
            return Assignment(target, self.take().text, self.expression(), token.line)
        if self.peek().text in ("++", "--"):
            return Step(target, self.take().text, token.line)
        return Evaluate(target, token.line)

    # --- expressions
    def expression(self, level: int = 1) -> Any:
        left = self.unary()
        while True:
            token = self.peek()
            strength = _BINARY.get(token.text) if token.kind == "symbol" else None
            if strength is None or strength < level:
                return left
            self.take()
            left = Binary(token.text, left, self.expression(strength + 1), token.line)

    def unary(self) -> Any:
        token = self.peek()
        if token.kind == "symbol" and token.text in ("-", "!", "~", "&", "*"):
            self.take()
            return Unary(token.text, self.unary(), token.line)
        base = self.postfix()
        if self.peek().text == "**":
            line = self.take().line
            return Binary("**", base, self.unary(), line)
        return base

    def postfix(self) -> Any:
        node = self.primary()
        while True:
            token = self.peek()
            if self.accept("."):
                node = Member(node, self.name(), token.line)
            elif self.accept("["):
                node = Index(node, self.expression(), token.line)
                self.expect("]")
            elif self.accept("("):
                arguments = []
                while not self.accept(")"):
                    arguments.append(self.expression())
                    self.accept(",")
                node = Call(node, arguments, token.line)
            else:
                return node

    def primary(self) -> Any:
        token = self.peek()
        if token.kind == "number":
            self.take()
            return Literal(token.text, token.line)
        if token.kind == "name":
            if token.text in _TEMPLATED and self.peek(1).text == "<":
                return TypeName(self.type(), token.line)
            self.take()
            if token.text in ("true", "false"):
                return Literal(token.text, token.line)
            return Name(token.text, token.line)
        if self.accept("("):
            node = self.expression()
            self.expect(")")
            return node
        raise SyntaxError(f"line {token.line}: unexpected {token.text!r}")


def normalized_type(text: str) -> str:
    """Expand shorthand WGSL vector and matrix aliases such as `vec3f` into their parameterized
    forms such as `vec3<f32>`."""
    shorthand = re.fullmatch(r"(vec[234]|mat[234]x[234])([fhiu])", text)
    if shorthand:
        scalar = {"f": "f32", "h": "f16", "i": "i32", "u": "u32"}[shorthand.group(2)]
        return f"{shorthand.group(1)}<{scalar}>"
    return text


def template(text: str) -> tuple[str, list]:
    """Split a parameterized WGSL type string into its outer constructor name and top-level
    comma-separated template arguments."""
    if "<" not in text:
        return text, []
    name, inner = text[:text.index("<")], text[text.index("<") + 1:-1]
    arguments, depth, current = [], 0, ""
    for character in inner:
        depth += {"<": 1, ">": -1}.get(character, 0)
        if character == "," and depth == 0:
            arguments.append(current.strip())
            current = ""
        else:
            current += character
    return name, arguments + [current.strip()]


# --- meaning ---------------------------------------------------------------------------
@dataclass
class Value:
    """Typed expression results pair generated WGSL source `text` with a `GAType` or WGSL type string,
    carrying compile-time `Extensor` or numeric values in `constant` (`text` is `None` for
    unmaterialized compile-time `Extensor`s and batches)."""
    text: str | None
    type: Any
    constant: Any = None


_MV = "mv"
_ABSTRACT = "abstract"
# Compile-time `Extensor` batches propagate elementwise until reduced to scalars or summed.
_BATCH = "batch"
# Non-polynomial scalar methods on `Extensor` map to their corresponding WGSL numeric builtins.
_SCALAR_FUNCTIONS = {"square_root": "sqrt", "inverse_square_root": "inverseSqrt", "exp": "exp", "log": "log",
                     "cos": "cos", "sin": "sin", "tan": "tan", "arccos": "acos", "arcsin": "asin", "arctan": "atan",
                     "cosh": "cosh", "sinh": "sinh", "tanh": "tanh", "abs": "abs", "clip": "clamp"}
# WebGPU guarantees at least 16 four-component inter-stage `@location` slots (`maxInterStageShaderVariables`).
_LOCATIONS = 16
# Elementwise WGSL builtins preserve argument type, whereas reducing builtins return a single scalar component.
_ELEMENTWISE = {"abs", "sqrt", "exp", "exp2", "log", "log2", "sin", "cos", "tan", "asin", "acos", "atan",
                "atan2", "sinh", "cosh", "tanh", "pow", "min", "max", "clamp", "mix", "smoothstep", "step",
                "floor", "ceil", "fract", "round", "trunc", "sign", "normalize", "select", "inverseSqrt",
                "fma", "saturate", "degrees", "radians",
                "fwidth", "dpdx", "dpdy", "fwidthFine", "dpdxFine", "dpdyFine", "fwidthCoarse", "dpdxCoarse", "dpdyCoarse"}
_REDUCING = {"length", "distance", "dot", "determinant"}
# Geometric WGSL builtins excluded from the dialect report their `numga` equivalents in diagnostics.
_REJECTED = {"cross": "a join or a meet, `a & b` or `a ^ b`", "reflect": "a sandwich, `mirror >> x`"}
# Euclidean norm and dot builtins rejected on `vec3`/`vec4` direct callers to metric `Extensor` methods.
_MEASURING = {"normalize": "`x.normalized()`", "length": "`x.norm()`", "distance": "`(a - b).norm()`",
              "dot": "a pairing, `plane & point`, or the metric, `a.dot(b)`"}
_OPERATORS = {"+": operator.add, "-": operator.sub, "*": operator.mul,
                                   "&": operator.and_, "|": operator.or_, "^": operator.xor,
                                   ">>": operator.rshift, "<<": operator.lshift}


@dataclass
class Binding:
    """Resource descriptors record the `@binding` index, identifier, resource category (`"uniforms"`,
    `"storage"`, `"texture"`, or `"sampler"`), WGSL or `GAType` element type, and storage access mode."""
    index: int
    name: str
    kind: str
    type: GAType | str
    access: str = "read"


@dataclass
class Program:
    """Compiled dialect output bundles generated WGSL `code` with ordered resource `bindings`,
    `uniforms` and `structs` member layouts, named `gatypes`, `@compute` `entry_points` with
    `(x, y, z)` workgroup sizes, optional `vertex` and `fragment` entry names, and the fragment colour
    attachment count `targets`."""
    code: str
    bindings: list[Binding]
    uniforms: list[tuple]
    structs: dict[str, list]
    gatypes: dict[str, GAType]
    entry_points: list[tuple]
    vertex: str | None
    fragment: str | None
    targets: int


class Compiler:
    def __init__(
        self, algebra: Algebra, types: Mapping[str, GAType], constants: Mapping[str, Any], *, units: bool = False
    ) -> None:
        self.algebra = algebra
        self.units = units
        self.given = constants
        self.context = SymbolicContext(algebra, units=units)
        self.scalar = algebra.gatype.scalar().derive.dimensionless if units else algebra.gatype.scalar()
        # Intrinsic and extrinsic canonical scalars both lower to `f32` measured against `+1`.
        self.scalars = {
            Orientation.extrinsic: self.scalar,
            Orientation.intrinsic: algebra.gatype(
                algebra.subspace.scalar(), orientation=Orientation.intrinsic, unit=dim.none if units else None
            ),
        }
        self.names = {}
        self.types = {"f32": self.scalar}
        self.aliases = []
        self.native_aliases = {}
        for name, gatype in types.items():
            if not units:
                gatype = gatype.derive.unchecked
            elif not gatype.has_units:
                gatype = gatype.derive.dimensionless
            if self.is_number(gatype):
                self.types[name] = self.number_type(gatype)
                continue
            self.types[name] = gatype
            layout = gatype.derive.unchecked
            if layout in self.names:
                self.aliases.append(f"alias {name} = {self.names[layout]};")
            else:
                self.names[layout] = name
        self.helpers = {}
        self.structs = {}
        self.functions = {}
        self.globals = {}
        self.bindings = []
        self.uniforms = []
        self.entry_points = []
        self.stages = {}
        self.targets = 0
        self.member_attributes = {}
        # Inter-stage structs map to packed `@location` fields and per-member component expressions.
        self.crossing = {}

    def error(self, line: int, message: str) -> SyntaxError:
        return SyntaxError(f"line {line}: {message}")

    # --- types
    def resolve(self, text: str | None) -> GAType | str | None:
        if text is None:
            return None
        if text in self.types:
            return self.types[text]
        if text in self.native_aliases:
            return self.resolve(self.native_aliases[text])
        name, arguments = template(text)
        if arguments:
            # Expanding native aliases inside template arguments resolves composite types such as `array<Sample>`.
            return f"{name}<{', '.join(self.native_aliases.get(argument, argument) for argument in arguments)}>"
        return text

    def wgsl(self, kind: GAType | str) -> str:
        """Algebraic `GAType`s map to `f32` when scalar or to a named coefficient struct (assigning
        `GA0`, `GA1`, ... to unnamed intermediate types)."""
        if isinstance(kind, GAType):
            if self.is_number(kind):
                return "f32"
            layout = kind.derive.unchecked
            if layout not in self.names:
                self.names[layout] = f"GA{len(self.names)}"
            return self.names[layout]
        name, arguments = template(kind)
        if arguments:
            return f"{name}<{', '.join(self.wgsl(self.resolve(argument)) for argument in arguments)}>"
        return kind

    def is_algebra(self, kind: Any) -> bool:
        return isinstance(kind, GAType)

    def is_scalar(self, value: Value) -> bool:
        return value.type == _ABSTRACT or self.is_number(value.type)

    def is_number(self, kind: Any) -> bool:
        """Return whether `kind` is a nullary scalar `GAType` (represented at runtime as `f32`)."""
        return isinstance(kind, GAType) and kind.arity == 0 and kind.is_scalar

    def number_type(self, kind: GAType) -> GAType:
        """Return the canonical `+1`-basis scalar `GAType` matching `kind`'s orientation (and unit when `units=True`)."""
        base = self.scalars[kind.orientation]
        return base.derive.unit(kind.units) if self.units and kind.has_units else base

    def scalar_unit(self, value: Value) -> Unit | None:
        """Return the single `Unit` of a scalar `Value`, or `None` for polymorphic literal zero / unchecked values."""
        if value.type == _ABSTRACT:
            return None if value.constant == 0 else dim.none
        if isinstance(value.type, GAType):
            if value.type.units.is_unchecked or value.type.units.is_zero:
                return None
            return value.type.units.uniform
        return dim.none

    def is_state(self, kind: Any) -> bool:
        """Non-inter-stage structs whose fields are exclusively algebraic `GAType`s, scalars, or
        numeric vectors support memberwise linear arithmetic."""
        return kind in self.structs and kind not in self.crossing and all(
            isinstance(member, GAType) or template(member)[0] in ("vec2", "vec3", "vec4")
            for _, member in self.structs[kind])

    # --- between shader stages
    def numbers(self, kind: GAType | str, line: int) -> tuple[str, int]:
        """Decompose an inter-stage struct field into its scalar WGSL component type and flattened
        component count."""
        if isinstance(kind, GAType):
            return "f32", 1 if self.is_number(kind) else int(np.prod([len(subspace) for subspace in kind.subspaces]))
        name, arguments = template(kind)
        if name in ("f32", "f16", "i32", "u32"):
            return name, 1
        if name in ("vec2", "vec3", "vec4") and arguments[0] in ("f32", "f16", "i32", "u32"):
            return arguments[0], int(name[3])
        raise self.error(line, f"a struct between shader stages carries numbers, vectors of them and values of the "
                               f"algebra, not a {kind}")

    def place(self, struct_name: str, line: int) -> None:
        """Packing a `@vertex` return struct preserves `@builtin` fields and groups remaining fields
        of matching component type and interpolation attributes into four-component `@location` vectors."""
        fields, places, runs = [], {}, {}
        for attributes, (member, kind) in zip(self.member_attributes[struct_name], self.structs[struct_name]):
            if any(attribute.startswith("@builtin") for attribute in attributes):
                fields.append((attributes, member, self.wgsl(kind), None))
                continue
            if any(attribute.startswith("@location") for attribute in attributes):
                raise self.error(line, f"{struct_name} crosses between shader stages, and the dialect places what it "
                                       f"carries: its {member} names no @location")
            number, count = self.numbers(kind, line)
            runs.setdefault((number, tuple(attributes)), []).extend((member, index) for index in range(count))
        locations = 0
        for (number, attributes), run in runs.items():
            for start in range(0, len(run), 4):
                # Each `@location` slot packs up to four components of the same scalar type and interpolation mode.
                held = run[start:start + 4]
                field = f"ga_location{locations}"
                fields.append(([f"@location({locations})", *attributes], field,
                               f"vec{len(held)}<{number}>" if len(held) > 1 else number, held))
                for axis, (member, _) in zip("xyzw", held):
                    places.setdefault(member, []).append(f"{field}.{axis}" if len(held) > 1 else field)
                locations += 1
        if locations > _LOCATIONS:
            raise TypeError(f"line {line}: {struct_name} carries {sum(len(run) for run in runs.values())} numbers between "
                            f"shader stages, which fill {locations} locations, and WebGPU grants {_LOCATIONS}")
        self.crossing[struct_name] = (fields, places)

    def component(self, kind: GAType | str, value: str, index: int) -> str:
        """Extracting scalar component `index` indexes `.c{index}` on multi-blade structs, swizzles
        numeric vectors, and returns scalars unchanged."""
        if isinstance(kind, GAType) and not self.is_number(kind):
            return f"{value}.c{index}"
        if isinstance(kind, str) and template(kind)[0] in ("vec2", "vec3", "vec4"):
            return f"{value}.{'xyzw'[index]}"
        return value

    def carrying(self, struct_name: str) -> str:
        """Generated constructor helpers pack logical vertex-output struct arguments into their
        `@location` fields."""
        key = ("carry", struct_name)
        if key not in self.helpers:
            helper = f"ga_carry_{len(self.helpers)}"
            members = dict(self.structs[struct_name])
            parameters = ", ".join(f"{member}: {self.wgsl(kind)}" for member, kind in self.structs[struct_name])
            arguments = []
            for _, field, kind, held in self.crossing[struct_name][0]:
                numbers = [self.component(members[member], member, index) for member, index in held or []]
                arguments.append(field if held is None else numbers[0] if len(numbers) == 1 else
                                 f"{kind}({', '.join(numbers)})")
            code = f"fn {helper}({parameters}) -> {struct_name} {{\n    return {struct_name}({', '.join(arguments)});\n}}\n"
            self.helpers[key] = (helper, code, struct_name)
        return self.helpers[key][0]

    def unpacked_member(self, struct_name: str, member: str, carrier: Value) -> Value:
        """Generated accessor helpers reconstruct a logical struct member in the fragment stage from
        its packed `@location` components."""
        key = ("lift", struct_name, member)
        if key not in self.helpers:
            helper = f"ga_lift_{len(self.helpers)}"
            kind = dict(self.structs[struct_name])[member]
            numbers = [f"carried.{place}" for place in self.crossing[struct_name][1][member]]
            alone = self.is_number(kind) or isinstance(kind, str) and kind in ("f16", "i32", "u32")
            body = numbers[0] if alone else f"{self.wgsl(kind)}({', '.join(numbers)})"
            code = f"fn {helper}(carried: {struct_name}) -> {self.wgsl(kind)} {{\n    return {body};\n}}\n"
            self.helpers[key] = (helper, code, kind)
        helper, _, kind = self.helpers[key]
        return Value(f"{helper}({self.text(carrier)})", kind)

    def element(self, kind: str) -> GAType | str:
        """Indexing an `array`, `vecN`, or `matCxR` type yields its element, scalar component, or
        column vector type."""
        name, arguments = template(kind)
        if name == "array":
            return self.resolve(arguments[0])
        if name.startswith("vec"):
            return self.resolve(arguments[0])
        if name.startswith("mat"):
            return f"vec{name[5]}<{arguments[0]}>"
        raise TypeError(f"{kind} has no elements")

    # --- values
    def constant(self, value: Any) -> Value:
        """Compile-time inputs lower into `SymbolicContext`, keeping extrinsic scalars as abstract
        floats and preserving orientation on intrinsic scalars."""
        if isinstance(value, GAType):
            value = value._identity()
        if isinstance(value, Extensor):
            value = self.context.lower(value)
            if value.gatype.is_scalar and value.gatype.arity == 0:
                number = self.as_scalar(value)
                if number.gatype == self.scalar:
                    return Value(None, _ABSTRACT, float(np.asarray(number.kernel).ravel()[0]))
                return Value(None, number.gatype, number)
            return Value(None, value.gatype, value)
        return Value(literal(value), _ABSTRACT, float(value))

    def as_scalar(self, scalar: Extensor) -> Extensor:
        """Reoriented scalars stored against `-1` negate their coefficient so every runtime scalar is
        represented against `+1`."""
        sign = -1 if scalar.gatype.is_reoriented_scalar else 1
        return self.context.extensor(self.number_type(scalar.gatype), sign * np.asarray(scalar.kernel))

    def number(self, value: Value) -> float:
        """Compile-time scalars of either orientation extract their underlying Python `float` value."""
        return value.constant if value.type == _ABSTRACT else float(np.asarray(value.constant.kernel).ravel()[0])

    def text(self, value: Value) -> str:
        """Materializing an expression emits its WGSL source string or constructs a compile-time
        `Extensor` literal from its float coefficients."""
        if value.text is not None:
            return value.text
        if value.type == _BATCH:
            raise TypeError(f"a batch of {len(value.constant)} values is no WGSL value: gather it into numbers or "
                            f"sum it")
        if value.type == _ABSTRACT:
            return literal(value.constant)
        coefficients = ", ".join(literal(float(Polynomial.constant(c))) for c in np.asarray(value.constant.kernel).ravel())
        return f"{self.wgsl(value.type)}({coefficients})"

    def symbol(self, value: Value, name: str) -> Extensor:
        """Symbolic evaluation keeps compile-time `Extensor` constants intact and wraps runtime
        operands in `Extensor`s of `Polynomial` parameter variables."""
        if value.text is None and value.type != _ABSTRACT:
            return value.constant
        kind = self.scalar if value.type == _ABSTRACT else value.type
        shape = tuple(len(subspace) for subspace in kind.subspaces)
        kernel = np.empty(shape, dtype=object)
        for index, position in enumerate(np.ndindex(shape)):
            kernel[position] = Polynomial.variable(name if self.is_number(kind) else f"{name}.c{index}")
        return self.context.extensor(kind, kernel)

    def operation(self, label: str, compute: Callable, operands: list[Value], line: int) -> Value:
        """Algebraic operations fold at compile time when all operands are constant and otherwise
        memoize a generated WGSL helper evaluated over symbolic `Polynomial` coefficients."""
        if all(operand.text is None or operand.type == _ABSTRACT for operand in operands):
            numbers = [operand.constant if operand.type != _ABSTRACT else operand.constant for operand in operands]
            try:
                return self.constant(compute(*numbers))
            # Bare Python floats lack `Extensor` methods and fall through to typed scalar evaluation below.
            except (TypeError, AttributeError):
                pass
        # Abstract numeric constants promote to `f32` parameters so one generated helper serves all literal values;
        # additive literal zero stays polymorphic when `units=True`.
        zero_scalar = self.scalar.derive.unit(UnitGrid.zero((1,))) if self.units else self.scalar
        operands = [
            Value(self.text(operand), zero_scalar if self.units and label in ("add", "subtract") and operand.constant == 0 else self.scalar)
            if operand.type == _ABSTRACT else operand
            for operand in operands
        ]
        signature = tuple(
            ("value", operand.type) if operand.text is not None else
            ("constant", operand.type, tuple(literal(float(Polynomial.constant(c))) for c in np.asarray(operand.constant.kernel).ravel()))
            for operand in operands)
        key = (label, signature)
        if key not in self.helpers:
            try:
                result = compute(*(self.symbol(operand, f"a{index}") for index, operand in enumerate(operands)))
            except Exception as failure:
                described = ", ".join(str(operand.type) for operand in operands)
                raise self.error(line, f"numga cannot {label} on ({described}): {failure}") from failure
            if not isinstance(result, Extensor):
                result = self.context.extensor(self.scalar, np.array([result], dtype=object))
            if result.gatype.is_scalar and result.gatype.arity == 0:
                result = self.as_scalar(result)
            kind = result.gatype
            name = f"ga_{label}_{len(self.helpers)}"
            parameters = ", ".join(f"a{index}: {self.wgsl(operand.type)}"
                                   for index, operand in enumerate(operands) if operand.text is not None)
            components = [polynomial_text(Polynomial.constant(c) if not isinstance(c, Polynomial) else c)
                          for c in np.asarray(result.kernel).ravel()]
            body = components[0] if self.is_number(kind) else (
                f"{self.wgsl(kind)}(\n        " + ",\n        ".join(components) + ")")
            code = f"fn {name}({parameters}) -> {self.wgsl(kind)} {{\n    return {body};\n}}\n"
            self.helpers[key] = (name, code, kind)
        name, _, kind = self.helpers[key]
        arguments = ", ".join(operand.text for operand in operands if operand.text is not None)
        return Value(f"{name}({arguments})", kind)

    def coerce(self, value: Value, target: GAType | str | None, line: int) -> str:
        """Assigning or passing `value` as `target` embeds narrower subspaces of matching arity,
        orientation, and (when `units=True`) per-blade units, rejecting incompatible types."""
        if target is None or value.type == target:
            return self.text(value)
        if isinstance(target, GAType):
            if self.is_number(target) and self.is_scalar(value):
                if self.units and target.has_units:
                    target_unit = None if target.units.is_zero else target.units.uniform
                    value_unit = self.scalar_unit(value)
                    if target_unit is not None and value_unit is not None and value_unit != target_unit:
                        if value.type == _ABSTRACT:
                            raise self.error(line, f"a bare number is not a {target}")
                        raise self.error(line, f"a {value.type} is not a {target}")
                    if target == self.scalar or (isinstance(value.type, GAType) and value.type.orientation is target.orientation) or value.type == _ABSTRACT:
                        return self.text(value)
                    raise self.error(line, f"a {value.type} is not a {target}")
                # Plain `f32` targets accept scalars of either orientation, whereas explicitly oriented scalar targets require matching orientation.
                if target == self.scalar:
                    return self.text(value)
                raise self.error(line, f"a {value.type} is not a {target}")
            if isinstance(value.type, GAType) and self.embeds(value.type, target):
                return self.text(self.operation(f"cast_{self.wgsl(target)}", lambda x: self.cast(x, target), [value], line))
            raise self.error(line, f"a {value.type} is not a {target}; cast it with .cast()")
        if isinstance(value.type, GAType) and not self.is_number(value.type):
            raise self.error(line, f"a {value.type} is not a {target}")
        if self.units and isinstance(value.type, GAType):
            value_unit = self.scalar_unit(value)
            if value_unit is not None and value_unit != dim.none:
                raise self.error(line, f"a {value.type} is not a {target}")
        return self.text(value)

    def cast(self, extensor: Extensor, target: GAType) -> Extensor:
        """Casting `extensor` to `target` re-wraps the kernel in `target` (keeping casted units when
        unit-checked) so traits dropped by `.cast()` do not linger."""
        casted = extensor.cast(target)
        result_type = target.derive.unit(casted.gatype.units) if self.units else target
        return extensor.context.extensor(result_type, casted.kernel)

    def embeds(self, source: GAType, target: GAType) -> bool:
        if not (source.arity == target.arity and source.orientation is target.orientation
                and all(a.support_is_subset_of(b) for a, b in zip(source.subspaces, target.subspaces))):
            return False
        if not (self.units and source.has_units and target.has_units):
            return True
        remapped = remap_grid_subspaces(source.units, source.subspaces, target.subspaces)
        return all(target.units.get(pos) == unit for pos, unit in remapped.items)

    # --- expressions
    def value(self, node: Any, scope: list[dict]) -> Value:
        if isinstance(node, Literal):
            return self.literal(node)
        if isinstance(node, Name):
            for frame in reversed(scope):
                if node.id in frame:
                    return frame[node.id]
            if node.id in self.globals:
                return self.globals[node.id]
            if node.id == _MV:
                return Value(None, _MV)
            if node.id in self.types and node.id != "f32":
                return self.constant(self.types[node.id])
            raise self.error(node.line, f"unknown name {node.id!r}")
        if isinstance(node, Member):
            return self.member(node, scope)
        if isinstance(node, Index):
            base = self.value(node.object, scope)
            index = self.value(node.index, scope)
            return Value(f"{self.text(base)}[{self.text(index)}]", self.element(base.type))
        if isinstance(node, Call):
            return self.call(node, scope)
        if isinstance(node, Unary):
            operand = self.value(node.operand, scope)
            if node.operator == "-" and operand.type == _BATCH:
                return self.gathered([self.operation("negate", operator.neg, [element], node.line)
                                      for element in operand.constant])
            if node.operator == "-" and (isinstance(operand.type, GAType) and operand.type != self.scalar or operand.text is None):
                return self.operation("negate", operator.neg, [operand], node.line)
            if node.operator == "-" and operand.type == _ABSTRACT:
                return Value(f"(-{operand.text})", _ABSTRACT, -operand.constant)
            if node.operator == "-" and self.is_state(operand.type):
                return self.state(node.line, "*", operand, Value("-1.0", self.scalar))
            return Value(f"({node.operator}{self.text(operand)})", "bool" if node.operator == "!" else operand.type)
        if isinstance(node, Binary):
            return self.binary(node.line, node.operator, self.value(node.left, scope), self.value(node.right, scope))
        if isinstance(node, TypeName):
            return Value(self.wgsl(node.text), "type")
        raise self.error(getattr(node, "line", 0), f"unexpected {node}")

    def literal(self, node: Literal) -> Value:
        text = node.text
        if text in ("true", "false"):
            return Value(text, "bool")
        if text.endswith("u"):
            return Value(text, "u32")
        if text.endswith("i"):
            return Value(text, "i32")
        if text.endswith("f"):
            return Value(text, self.scalar)
        if text.startswith(("0x", "0X")):
            return Value(text, "i32")
        if any(mark in text for mark in ".eE"):
            return Value(text, _ABSTRACT, float(text))
        return Value(text, _ABSTRACT, int(text))

    def member(self, node: Member, scope: list[dict]) -> Value:
        base = self.value(node.object, scope)
        if base.type == _MV:
            blade = getattr(self.context.multivector, node.name)
            return self.constant(blade)
        if isinstance(base.type, GAType):
            raise self.error(node.line, f"read a coefficient of a {base.type} by pairing it, not as .{node.name}")
        if base.type in self.structs:
            members = dict(self.structs[base.type])
            if node.name not in members:
                raise self.error(node.line, f"{base.type} has no member {node.name!r}")
            if base.type in self.crossing and node.name in self.crossing[base.type][1]:
                return self.unpacked_member(base.type, node.name, base)
            return Value(f"{self.text(base)}.{node.name}", members[node.name])
        name, arguments = template(base.type)
        if name.startswith("vec"):
            count = len(node.name)
            component = self.resolve(arguments[0])
            kind = component if count == 1 else f"vec{count}<{arguments[0]}>"
            return Value(f"{self.text(base)}.{node.name}", kind)
        raise self.error(node.line, f"{base.type} has no member {node.name!r}")

    def binary(self, line: int, symbol: str, left: Value, right: Value) -> Value:
        if _BATCH in (left.type, right.type):
            return self.batched(line, symbol, left, right)
        algebra = any(isinstance(side.type, GAType) and (side.type != self.scalar or side.text is None)
                      for side in (left, right))
        if symbol not in _OPERATORS and symbol != "/" and all(not isinstance(side.type, GAType) or self.is_number(side.type)
                                                              for side in (left, right)):
            # Scalar values of either orientation use native WGSL comparison and logical operators.
            if self.units and symbol in ("==", "!=", "<", ">", "<=", ">="):
                left_unit, right_unit = self.scalar_unit(left), self.scalar_unit(right)
                if left_unit is not None and right_unit is not None and left_unit != right_unit:
                    raise self.error(line, f"cannot compare {left.type} and {right.type}")
            algebra = False
        if symbol == "**":
            exponent = right.constant
            if right.type == _ABSTRACT and float(exponent).is_integer() and exponent >= 1:
                return self.operation(f"power{int(exponent)}", lambda x: _power(x, int(exponent)), [left], line)
            if self.units:
                left_unit = self.scalar_unit(left)
                right_unit = self.scalar_unit(right)
                if left_unit is not None and left_unit != dim.none:
                    raise self.error(line, f"cannot raise dimensioned {left.type} to non-integer power")
                if right_unit is not None and right_unit != dim.none:
                    raise self.error(line, f"power exponent must be dimensionless, not {right.type}")
            return Value(f"pow({self.text(left)}, {self.text(right)})", left.type)
        if self.is_state(left.type) or self.is_state(right.type):
            return self.state(line, symbol, left, right)
        if symbol == "/" and (algebra or left.text is None):
            if not self.is_scalar(right) and not (right.text is None and right.type == _ABSTRACT):
                # Dividing by a non-scalar multivector multiplies on the right by its versor inverse.
                return self.binary(line, "*", left, self.method(line, right, "inverse", [], []))
            # Scalar reciprocals preserve orientation and invert physical unit when `units=True`.
            if right.type == _ABSTRACT and right.text is not None:
                reciprocal = self.constant(1 / right.constant)
            elif right.text is None and right.type != _ABSTRACT:
                reciprocal = self.constant(right.constant.inverse())
            else:
                if right.type == _ABSTRACT:
                    inv_type = self.scalar
                elif self.units and right.type.has_units and not right.type.units.is_zero:
                    inv_type = right.type.derive.unit(right.type.units.uniform.inverse())
                else:
                    inv_type = right.type
                reciprocal = Value(f"(1.0 / {self.text(right)})", inv_type)
            return self.binary(line, "*", left, reciprocal)
        if algebra and symbol in _OPERATORS:
            return self.operation({"+": "add", "-": "subtract", "*": "product", "&": "regressive",
                                   "|": "inner", "^": "wedge", ">>": "sandwich", "<<": "reverse_sandwich"}[symbol],
                                  _OPERATORS[symbol], [left, right], line)
        if algebra:
            raise self.error(line, f"{symbol!r} does not take a {left.type} and a {right.type}")
        if left.type == _ABSTRACT and right.type == _ABSTRACT and symbol in ("+", "-", "*", "/"):
            number = _OPERATORS.get(symbol, operator.truediv)(left.constant, right.constant)
            return Value(f"({self.text(left)} {symbol} {self.text(right)})", _ABSTRACT, number)
        kind = "bool" if symbol in ("==", "!=", "<", ">", "<=", ">=", "&&", "||") else (
            right.type if left.type == _ABSTRACT or (left.type == self.scalar and str(right.type).startswith("vec"))
            else left.type)
        return Value(f"({self.text(left)} {symbol} {self.text(right)})", kind)

    def batched(self, line: int, symbol: str, left: Value, right: Value) -> Value:
        """Binary operators over compile-time `Extensor` batches evaluate elementwise against
        matching-length batches, `vecN` components, or broadcast singletons."""
        count = len((left if left.type == _BATCH else right).constant)

        def elements(side: Value) -> list[Value]:
            if side.type == _BATCH:
                if len(side.constant) != count:
                    raise self.error(line, f"cannot {symbol} batches of {count} and {len(side.constant)} values")
                return side.constant
            name, arguments = template(side.type) if isinstance(side.type, str) else (None, [])
            if name is not None and name.startswith("vec"):
                if int(name[3]) != count:
                    raise self.error(line, f"cannot {symbol} a batch of {count} values and a {side.type}")
                return [Value(f"{self.text(side)}.{axis}", self.resolve(arguments[0])) for axis in "xyzw"[:count]]
            return [side] * count
        return self.gathered([self.binary(line, symbol, a, b) for a, b in zip(elements(left), elements(right))])

    def gathered(self, values: list[Value]) -> Value:
        """Batch results whose elements are all scalars pack into a `vecN<f32>` constructor, while
        multi-blade results remain a compile-time batch."""
        if all(self.is_scalar(value) for value in values):
            kind = f"vec{len(values)}<f32>"
            return Value(f"{kind}({', '.join(self.text(value) for value in values)})", kind)
        return Value(None, _BATCH, values)

    def state(self, line: int, symbol: str, left: Value, right: Value) -> Value:
        """State structs generate memoized WGSL helpers for memberwise addition, subtraction, and
        scalar multiplication or division."""
        if symbol in ("+", "-"):
            if left.type != right.type:
                raise self.error(line, f"cannot {symbol} a {left.type} and a {right.type}")
            kind, operands = left.type, [left, right]
        elif symbol in ("*", "/") and self.is_state(left.type) and self.is_scalar(right):
            kind, operands = left.type, [left, Value(self.text(right), self.scalar)]
        elif symbol == "*" and self.is_state(right.type) and self.is_scalar(left):
            kind, operands = right.type, [right, Value(self.text(left), self.scalar)]
        else:
            raise self.error(line, f"cannot {symbol} a {left.type} and a {right.type}")
        key = ("state", symbol, kind, operands[1].type)
        if key not in self.helpers:
            name = f"ga_state_{len(self.helpers)}"
            first = lambda member, member_type: Value(f"a.{member}", member_type)
            second = lambda member, member_type: (Value(f"b.{member}", member_type) if operands[1].type == kind
                                                  else Value("b", self.scalar))
            members = [self.coerce(self.binary(line, symbol, first(member, member_type), second(member, member_type)),
                                   member_type, line)
                       for member, member_type in self.structs[kind]]
            code = (f"fn {name}(a: {kind}, b: {self.wgsl(operands[1].type)}) -> {kind} {{\n"
                    f"    return {kind}(\n        " + ",\n        ".join(members) + ");\n}\n")
            self.helpers[key] = (name, code, kind)
        name, _, _ = self.helpers[key]
        return Value(f"{name}({self.text(operands[0])}, {self.text(operands[1])})", kind)

    def call(self, node: Call, scope: list[dict]) -> Value:
        callee = node.callee
        if isinstance(callee, Member):
            base = self.value(callee.object, scope)
            if base.type != _MV and (isinstance(base.type, GAType) or base.type in (_ABSTRACT, _BATCH)):
                return self.method(node.line, base, callee.name, callee.arguments if False else node.arguments, scope)
        if isinstance(callee, TypeName):
            arguments = ", ".join(self.text(self.value(argument, scope)) for argument in node.arguments)
            name = template(callee.text)[0]
            kind = self.resolve(template(callee.text)[1][0]) if name == "bitcast" else callee.text
            return Value(f"{self.wgsl(callee.text)}({arguments})", kind)
        if isinstance(callee, Name) and not any(callee.id in frame for frame in scope) and callee.id not in self.globals:
            name = callee.id
            if name in self.functions:
                parameters, result = self.functions[name]
                if len(parameters) != len(node.arguments):
                    raise self.error(node.line, f"{name} takes {len(parameters)} arguments")
                arguments = ", ".join(self.coerce(self.value(argument, scope), parameter, node.line)
                                      for argument, parameter in zip(node.arguments, parameters))
                return Value(f"{name}({arguments})", result)
            if name in self.structs:
                members = self.structs[name]
                arguments = ", ".join(self.coerce(self.value(argument, scope), member, node.line)
                                      for argument, (_, member) in zip(node.arguments, members))
                built = self.carrying(name) if name in self.crossing else name
                return Value(f"{built}({arguments})", name)
            if name in self.types and name != "f32":
                # Calling a `GAType` name applies its identity map to embed or project the argument.
                return self.operation("apply", lambda kind, x: kind(x),
                                      [self.constant(self.types[name])] + [self.value(a, scope) for a in node.arguments], node.line)
            return self.builtin(node, name, [self.value(argument, scope) for argument in node.arguments])
        mapping = self.value(callee, scope)
        if isinstance(mapping.type, GAType) and mapping.type.arity > 0:
            arguments = [self.value(argument, scope) for argument in node.arguments]
            return self.operation("apply", lambda map_, *xs: map_(*xs), [mapping] + arguments, node.line)
        raise self.error(node.line, f"cannot call a {mapping.type}")

    def method(self, line: int, base: Value, name: str, nodes: list, scope: list[dict]) -> Value:
        if name.endswith("_") and name[:-1] in _RESERVED:
            name = name[:-1]
        if base.type == _BATCH:
            if name == "sum":
                # Summing a compile-time batch folds all elements together in a single symbolic operation.
                return self.operation("sum", lambda *values: sum(values[1:], values[0]), base.constant, line)
            return self.gathered([self.method(line, value, name, nodes, scope) for value in base.constant])
        if name == "cast":
            if len(nodes) != 1 or not isinstance(nodes[0], Name) or nodes[0].id not in self.types:
                raise self.error(line, "cast takes the name of a type of the algebra")
            target = self.types[nodes[0].id]
            if base.text is None:
                return self.constant(self.cast(base.constant, target))
            return self.operation(f"cast_{self.wgsl(target)}", lambda x: self.cast(x, target), [base], line)
        arguments = [self.value(argument, scope) for argument in nodes]
        if self.is_scalar(base):
            if name in _SCALAR_FUNCTIONS:
                return self.scalar_function(line, base, name, arguments)
            if name == "inverse":
                return self.binary(line, "/", Value("1.0", _ABSTRACT, 1.0), base)
        if name == "norm":
            return self.method(line, self.method(line, base, "symmetric_reverse_product", [], scope), "square_root", [], scope)
        if name == "antinorm":
            return self.method(line, self.operation("antidot", lambda x: x.dot(x), [base], line), "square_root", [], scope)
        if name == "normalized":
            return self.binary(line, "/", base, self.method(line, base, "norm", [], scope))
        if name == "inverse":
            measure = self.method(line, base, "symmetric_reverse_product", [], scope)
            if not self.is_scalar(measure):
                raise self.error(line, f"the shader inverts only values whose reverse product is a scalar, not a {base.type}")
            return self.binary(line, "/", self.method(line, base, "reverse", [], scope), measure)
        if name == "exp":
            return self.exponential(line, base, scope)
        return self.operation(name, lambda x, *xs: getattr(x, name)(*xs), [base] + arguments, line)

    def scalar_function(self, line: int, base: Value, name: str, arguments: list[Value]) -> Value:
        """Non-polynomial scalar methods delegate to `numga` on a probe scalar to validate domain,
        orientation, and units, folding constants at compile time and emitting the matching WGSL builtin at runtime."""
        known = [argument.text is None or argument.type == _ABSTRACT for argument in arguments]
        # Evaluating `numga` on the known constant or a `0.5` probe determines the result's scalar orientation and checks validity.
        number = self.number(base) if base.text is None else 0.5
        probe_context = NumpyContext(self.algebra, units=self.units)
        numeric = probe_context.extensor(self.scalar if base.type == _ABSTRACT else base.type, [number])
        probe_args = []
        for argument, given in zip(arguments, known):
            if self.units and isinstance(argument.type, GAType) and argument.type.has_units:
                probe_args.append(probe_context.extensor(argument.type, [self.number(argument) if given else 0.5]))
            else:
                probe_args.append(self.number(argument) if given else 0.0)
        try:
            result = getattr(numeric, name)(*probe_args)
        except Exception as failure:
            raise self.error(line, f"numga cannot {name} on ({base.type}): {failure}") from failure
        if base.text is None and all(known):
            return self.constant(result)
        texts = ", ".join(self.text(operand) for operand in [base] + arguments)
        return Value(f"{_SCALAR_FUNCTIONS[name]}({texts})", self.number_type(result.gatype))

    def exponential(self, line: int, base: Value, scope: list[dict]) -> Value:
        """Exponentiating an algebraic element whose square is a scalar selects the trigonometric,
        hyperbolic, or linear series branch in closed form."""
        square = self.method(line, base, "squared", [], scope)
        if not self.is_scalar(square):
            raise self.error(line, f"the shader exponentiates only values that square to a scalar, not a {base.type}")
        if self.units and isinstance(base.type, GAType) and base.type.has_units:
            try:
                exp_unit(base.type)
            except GATypeError as failure:
                raise self.error(line, f"numga cannot exp on ({base.type}): {failure}") from failure
        if base.text is None:
            return self.constant(base.constant.exp())
        key = ("exp", base.type)
        if key not in self.helpers:
            name = f"ga_exp_{len(self.helpers)}"
            square_inside = self.method(line, Value("a", base.type), "squared", [], scope)
            size = "sqrt(abs(s))"
            even = "select(select(1.0, cosh(r), s > 0.0), cos(r), s < 0.0)"
            odd = "select(select(1.0, sinh(r) / r, s > 0.0), sin(r) / r, s < 0.0)"
            result = self.binary(line, "+", Value("c", self.scalar), self.binary(line, "*", Value("k", self.scalar), Value("a", base.type)))
            code = (f"fn {name}(a: {self.wgsl(base.type)}) -> {self.wgsl(result.type)} {{\n"
                    f"    let s = {square_inside.text};\n    let r = {size};\n"
                    f"    let c = {even};\n    let k = {odd};\n    return {result.text};\n}}\n")
            self.helpers[key] = (name, code, result.type)
        name, _, kind = self.helpers[key]
        return Value(f"{name}({self.text(base)})", kind)

    def builtin(self, node: Call, name: str, arguments: list[Value]) -> Value:
        if name in _REJECTED:
            raise self.error(node.line, f"{name} is not in the dialect: the algebra has it, as {_REJECTED[name]}")
        measured = [argument.type for argument in arguments if str(argument.type).startswith(("vec3", "vec4"))]
        if name in _MEASURING and measured:
            raise self.error(node.line, f"{name} of a {measured[0]} measures numbers that a value of the algebra would "
                                        f"hold: hold them as one, and write {_MEASURING[name]}")
        if name == "select" and isinstance(arguments[0].type, GAType) and not self.is_number(arguments[0].type):
            # Selecting between two non-scalar algebraic values emits a typed conditional helper.
            kind = arguments[0].type
            key = ("select", kind)
            if key not in self.helpers:
                wgsl = self.wgsl(kind)
                code = (f"fn ga_select_{len(self.helpers)}(otherwise: {wgsl}, chosen: {wgsl}, condition: bool) -> {wgsl} {{\n"
                        f"    if (condition) {{\n        return chosen;\n    }}\n    return otherwise;\n}}\n")
                self.helpers[key] = (f"ga_select_{len(self.helpers)}", code, kind)
            helper, _, _ = self.helpers[key]
            return Value(f"{helper}({self.text(arguments[0])}, {self.coerce(arguments[1], kind, node.line)}, "
                         f"{self.text(arguments[2])})", kind)
        for argument in arguments:
            if isinstance(argument.type, GAType) and not self.is_number(argument.type):
                raise self.error(node.line, f"{name} does not take a {argument.type}")
        if self.units and any(
            isinstance(argument.type, GAType) and (unit := self.scalar_unit(argument)) is not None and unit != dim.none
            for argument in arguments
        ):
            kind = self._builtin_unit(node.line, name, arguments)
            texts = ", ".join(self.text(argument) for argument in arguments)
            return Value(f"{name}({texts})", kind)
        # Native WGSL builtins accept scalars of either orientation as plain `f32` arguments.
        arguments = [Value(self.text(argument), self.scalar) if isinstance(argument.type, GAType) and argument.type != self.scalar
                     else argument for argument in arguments]
        texts = ", ".join(self.text(argument) for argument in arguments)
        concrete = [argument.type for argument in arguments if argument.type != _ABSTRACT]
        if name in _ELEMENTWISE:
            # Type inference for `select` inspects its two value branches rather than its boolean condition.
            branches = arguments[:2] if name == "select" else arguments
            kind = next((argument.type for argument in branches if argument.type not in (_ABSTRACT, "bool")),
                        "i32" if all(isinstance(argument.constant, int) for argument in branches) else self.scalar)
        elif name in _REDUCING:
            kind = self.element(concrete[0]) if concrete and str(concrete[0]).startswith("vec") else self.scalar
        elif name in ("f32", "u32", "i32", "bool"):
            kind = self.resolve(name)
        elif normalized_type(name) != name:
            kind = normalized_type(name)
        elif name in ("textureSampleLevel", "textureSample", "textureLoad", "unpack4x8unorm"):
            kind = "vec4<f32>"
        elif name == "textureDimensions":
            kind = "vec2<u32>"
        elif name == "arrayLength":
            kind = "u32"
        elif name in ("any", "all"):
            kind = "bool"
        elif name.startswith("atomic"):
            kind = "u32"
        else:
            raise self.error(node.line, f"unknown function {name!r}")
        return Value(f"{name}({texts})", kind)

    def _builtin_unit(self, line: int, name: str, arguments: list[Value]) -> GAType:
        """Validate and derive the scalar `GAType` for a WGSL builtin when `units=True` and at least
        one argument carries a physical dimension."""
        def common_unit(values: list[Value]) -> Unit:
            found: Unit | None = None
            for value in values:
                unit = self.scalar_unit(value)
                if unit is None:
                    continue
                if found is None:
                    found = unit
                elif unit != found:
                    raise self.error(line, f"{name} requires matching units; got {found} and {unit}")
            return dim.none if found is None else found

        if name == "abs":
            return self.number_type(arguments[0].type)
        if name == "sqrt":
            unit = self.scalar_unit(arguments[0])
            return self.scalar.derive.unit(unit.root(2)) if unit is not None else self.scalar
        if name == "inverseSqrt":
            unit = self.scalar_unit(arguments[0])
            return self.scalar.derive.unit(unit.root(2).inverse()) if unit is not None else self.scalar
        if name == "sign":
            return self.scalar
        if name in ("min", "max", "clamp"):
            return self.scalar.derive.unit(common_unit(arguments))
        if name == "select":
            return self.scalar.derive.unit(common_unit(arguments[:2]))
        if name == "mix":
            weight_unit = self.scalar_unit(arguments[2])
            if weight_unit is not None and weight_unit != dim.none:
                raise self.error(line, f"mix weight must be dimensionless, not {arguments[2].type}")
            return self.scalar.derive.unit(common_unit(arguments[:2]))
        if name in ("step", "smoothstep", "atan2"):
            common_unit(arguments)
            return self.scalar
        if name == "fma":
            u_a = self.scalar_unit(arguments[0]) or dim.none
            u_b = self.scalar_unit(arguments[1]) or dim.none
            u_ab = u_a * u_b
            u_c = self.scalar_unit(arguments[2])
            if u_c is not None and u_c != u_ab:
                raise self.error(line, f"fma requires matching units; got {u_ab} and {u_c}")
            return self.scalar.derive.unit(u_ab)
        raise self.error(line, f"{name} takes dimensionless scalars, not {', '.join(str(a.type) for a in arguments)}")

    # --- statements
    def statements(self, nodes: list, scope: list[dict], result: Any, indent: str) -> list[str]:
        lines = []
        for node in nodes:
            lines.extend(self.statement(node, scope, result, indent))
        return lines

    def statement(self, node: Any, scope: list[dict], result: Any, indent: str) -> list[str]:
        if isinstance(node, Declaration):
            return [indent + line for line in self.declaration(node, scope)]
        if isinstance(node, Assignment):
            return [indent + self.simple(node, scope) + ";"]
        if isinstance(node, (Step, Evaluate)):
            return [indent + self.simple(node, scope) + ";"]
        if isinstance(node, If):
            return self.conditional(node, scope, result, indent)
        if isinstance(node, For):
            scope.append({})
            initial = self.simple(node.initial, scope) if node.initial is not None else ""
            condition = self.text(self.value(node.condition, scope)) if node.condition is not None else ""
            update = self.simple(node.update, scope) if node.update is not None else ""
            body = self.block(node.body, scope, result, indent)
            scope.pop()
            return [f"{indent}for ({initial}; {condition}; {update}) {{"] + body + [indent + "}"]
        if isinstance(node, While):
            condition = self.text(self.value(node.condition, scope))
            return [f"{indent}while ({condition}) {{"] + self.block(node.body, scope, result, indent) + [indent + "}"]
        if isinstance(node, Loop):
            lines = [indent + "loop {"] + self.block(node.body, scope, result, indent)
            if node.continuing is not None:
                lines += [indent + "    continuing {"] + self.block(node.continuing, scope, result, indent + "    ") + [indent + "    }"]
            return lines + [indent + "}"]
        if isinstance(node, Jump):
            if node.value is None:
                return [f"{indent}{node.keyword};"]
            value = self.value(node.value, scope)
            text = self.coerce(value, result, node.line) if node.keyword == "return" else self.text(value)
            return [f"{indent}{node.keyword} {text};"]
        raise self.error(getattr(node, "line", 0), f"unexpected statement {node}")

    def block(self, nodes: list, scope: list[dict], result: Any, indent: str) -> list[str]:
        scope.append({})
        lines = self.statements(nodes, scope, result, indent + "    ")
        scope.pop()
        return lines

    def conditional(self, node: If, scope: list[dict], result: Any, indent: str, prefix: str = "") -> list[str]:
        condition = self.text(self.value(node.condition, scope))
        lines = [f"{indent}{prefix}if ({condition}) {{"] + self.block(node.then, scope, result, indent)
        if isinstance(node.otherwise, If):
            following = self.conditional(node.otherwise, scope, result, indent, "} else ")
            return lines + following
        if node.otherwise is not None:
            lines += [indent + "} else {"] + self.block(node.otherwise, scope, result, indent)
        return lines + [indent + "}"]

    def declaration(self, node: Declaration, scope: list[dict]) -> list[str]:
        declared = self.resolve(node.type)
        value = self.value(node.value, scope) if node.value is not None else None
        if node.kind in ("let", "const") and declared is None and value is not None and value.text is None:
            # Unannotated `let` and `const` bindings of compile-time `Extensor`s stay symbolic and fold at use sites.
            scope[-1][node.name] = value
            return []
        if value is not None and value.type == _ABSTRACT and declared is None:
            declared = self.scalar if isinstance(value.constant, float) else "i32"
        kind = declared if declared is not None else value.type
        if isinstance(kind, str) and kind in ("type", _MV):
            raise self.error(node.line, f"{node.name} names no value")
        scope[-1][node.name] = Value(node.name, kind)
        initial = (f" = {self.coerce(value, kind, node.line)}" if value is not None else
                   f" = {self.wgsl(kind)}()" if node.kind == "var" else "")
        keyword = "let" if node.kind == "const" else node.kind
        # Explicit type annotations carry through to WGSL while unannotated bindings rely on WGSL type inference.
        annotation = f": {self.wgsl(kind)}" if node.type is not None else ""
        return [f"{keyword} {node.name}{annotation}{initial};"]

    def simple(self, node: Any, scope: list[dict]) -> str:
        if isinstance(node, Declaration):
            return self.declaration(node, scope)[0][:-1]
        if isinstance(node, Assignment):
            if isinstance(node.target, Name) and node.target.id == "_":
                return f"_ = {self.text(self.value(node.value, scope))}"
            carrier = self.value(node.target.object, scope).type if isinstance(node.target, Member) else None
            if carrier in self.crossing and node.target.name in self.crossing[carrier][1]:
                raise self.error(node.line, f"{carrier} crosses between shader stages packed: build it whole, its "
                                            f"{node.target.name} with the rest")
            target = self.value(node.target, scope)
            value = self.value(node.value, scope)
            if node.operator != "=" and (isinstance(target.type, GAType) or self.is_state(target.type)):
                value = self.binary(node.line, node.operator[:-1], target, value)
                return f"{target.text} = {self.coerce(value, target.type, node.line)}"
            return f"{target.text} {node.operator} {self.coerce(value, target.type, node.line) if node.operator == '=' else self.text(value)}"
        if isinstance(node, Step):
            return f"{self.text(self.value(node.target, scope))}{node.operator}"
        if isinstance(node, Evaluate):
            return self.text(self.value(node.expression, scope))
        raise self.error(getattr(node, "line", 0), f"unexpected {node}")

    # --- module
    def compile(self, source: str) -> Program:
        items = Parser(source).module()
        directives = [item.text for item in items if isinstance(item, Directive)]
        for item in items:
            if isinstance(item, Alias):
                target = self.resolve(item.type)
                if isinstance(target, GAType):
                    self.types[item.name] = target
                else:
                    self.native_aliases[item.name] = item.type
                directives.append(f"alias {item.name} = {self.wgsl(target)};")
        for item in items:
            if isinstance(item, Struct):
                self.structs[item.name] = [(member, self.resolve(kind)) for _, member, kind in item.members]
                self.member_attributes[item.name] = [attributes for attributes, _, _ in item.members]
            elif isinstance(item, Function):
                self.functions[item.name] = ([self.resolve(kind) for _, _, kind in item.parameters], self.resolve(item.result))
        for item in items:
            # Structs returned by `@vertex` entry points pack automatically into inter-stage `@location` slots.
            if isinstance(item, Function) and "@vertex" in item.attributes and self.functions[item.name][1] in self.structs:
                self.place(self.functions[item.name][1], item.line)
        constants = [line for name, value in self.given.items() for line in self.given_constant(name, value)]
        for item in items:
            if isinstance(item, Declaration):
                if item.name in self.given:
                    raise self.error(item.line, f"{item.name} is a constant given from Python")
                constants.extend(self.global_(item))
        functions = []
        for item in items:
            if isinstance(item, Function):
                functions.append(self.function(item))
        structs = [self.struct_code(name, members) for name, members in self.structs.items()]
        if self.uniforms:
            members = ",\n".join(f"    {name}: {self.wgsl(kind)}" for name, kind in self.uniforms)
            structs.append(f"struct Uniforms {{\n{members},\n}};\n")
            self.bindings.insert(0, Binding(0, "uniforms", "uniforms", "Uniforms"))
        for index, binding in enumerate(self.bindings):
            binding.index = index
        declarations = []
        for binding in self.bindings:
            space = {"uniforms": "<storage, read>", "storage": f"<storage, {binding.access}>"}.get(binding.kind, "")
            declarations.append(f"@group(0) @binding({binding.index}) var{space} {binding.name}: {self.wgsl(binding.type)};")
        helpers = [code for _, code, _ in self.helpers.values()]
        # Coefficient structs emit after function compilation so unnamed intermediate `GAType`s discovered in helpers are included.
        algebra_structs = []
        for kind, name in self.names.items():
            shape = int(np.prod([len(subspace) for subspace in kind.subspaces]))
            fields = "\n".join(f"    c{index}: f32," for index in range(shape))
            algebra_structs.append(f"// {kind}\nstruct {name} {{\n{fields}\n}};\n")
        code = "\n".join(directives + algebra_structs + self.aliases + structs + declarations + constants
                         + helpers + functions)
        # Primary struct names precede secondary aliases so `Layout` resolves each `GAType` to its canonical struct.
        named = {name: kind for kind, name in self.names.items()}
        named |= {name: kind for name, kind in self.types.items() if name != "f32" and kind != self.scalar}
        return Program(code, self.bindings, self.uniforms, dict(self.structs), named, self.entry_points,
                       self.stages.get("vertex"), self.stages.get("fragment"), self.targets)

    def struct_code(self, name: str, members: list) -> str:
        if name in self.crossing:
            fields = [(attributes, field, kind) for attributes, field, kind, _ in self.crossing[name][0]]
        else:
            attributes = self.member_attributes.get(name, [[] for _ in members])
            fields = [(attribute, member, self.wgsl(kind)) for attribute, (member, kind) in zip(attributes, members)]
        lines = "\n".join(f"    {' '.join(attribute + [member])}: {kind}," for attribute, member, kind in fields)
        return f"struct {name} {{\n{lines}\n}};\n"

    def given_constant(self, name: str, value: Any) -> list[str]:
        """Bind a Python constant as a folded symbolic `Extensor` (or length-two-to-four batch) or
        emit a module-scope `u32`, `f32`, or `vecN<f32>` `const` declaration."""
        if isinstance(value, Extensor):
            if value.shape not in ((), (2,), (3,), (4,)):
                raise ValueError(f"the constant {name} is a batch {value.shape}, not one value or two to four")
            self.globals[name] = (self.constant(self.narrowed(value)) if value.shape == () else
                                  Value(None, _BATCH, [self.constant(self.narrowed(value[index]))
                                                       for index in range(value.shape[0])]))
            return []
        if isinstance(value, (bool, np.bool_)):
            raise TypeError(f"the constant {name} is a truth value, which the shader takes as no number")
        if isinstance(value, (int, np.integer)):
            if value < 0:
                raise ValueError(f"the constant {name} is a negative integer, not a u32")
            self.globals[name] = Value(name, "u32")
            return [f"const {name}: u32 = {int(value)}u;"]
        if isinstance(value, (float, np.floating)):
            self.globals[name] = Value(name, self.scalar)
            return [f"const {name}: f32 = {literal(value)};"]
        numbers = np.asarray(value, dtype=float)
        if numbers.shape not in ((2,), (3,), (4,)):
            raise ValueError(f"the constant {name} of shape {numbers.shape} is no vector of two to four numbers")
        kind = f"vec{len(numbers)}<f32>"
        self.globals[name] = Value(name, kind)
        return [f"const {name}: {kind} = {kind}({', '.join(literal(number) for number in numbers)});"]

    def narrowed(self, extensor: Extensor) -> Extensor:
        """Restrict a nullary `Extensor` constant to its nonzero blades so symbolic operations omit
        identically zero terms."""
        names = [name for name, coefficient in zip(extensor.gatype.subspaces[0].blade_names, np.asarray(extensor.kernel))
                 if coefficient != 0] if extensor.gatype.arity == 0 else []
        return extensor.restrict_subspace(self.algebra.subspace(names)) if names else extensor

    def global_(self, node: Declaration) -> list[str]:
        if node.kind in ("const", "let") or node.kind == "override":
            value = self.value(node.value, [{}]) if node.value is not None else None
            if node.kind != "override" and value is not None and value.text is None:
                self.globals[node.name] = value
                return []
            declared = self.resolve(node.type)
            kind = declared if declared is not None else (self.scalar if value.type == _ABSTRACT else value.type)
            self.globals[node.name] = Value(node.name, kind)
            initial = f" = {self.coerce(value, kind, node.line)}" if value is not None else ""
            return [f"{node.kind} {node.name}: {self.wgsl(kind)}{initial};"]
        kind = self.resolve(node.type)
        space = node.space or ""
        if space == "uniform":
            self.uniforms.append((node.name, kind))
            self.globals[node.name] = Value(f"uniforms.{node.name}", kind)
            return []
        if space.startswith("storage"):
            access = "read_write" if "read_write" in space else "read"
            self.bindings.append(Binding(0, node.name, "storage", kind, access))
        elif str(kind).startswith("texture"):
            self.bindings.append(Binding(0, node.name, "texture", kind))
        elif kind == "sampler":
            self.bindings.append(Binding(0, node.name, "sampler", kind))
        else:
            self.globals[node.name] = Value(node.name, kind)
            return [f"var<{space}> {node.name}: {self.wgsl(kind)};"]
        self.globals[node.name] = Value(node.name, kind)
        return []

    def function(self, node: Function) -> str:
        for attribute in node.attributes:
            match = re.fullmatch(r"@workgroup_size\((.*)\)", attribute.replace(" ", ""))
            if match and "@compute" in node.attributes:
                sizes = [int(size) for size in match.group(1).split(",")]
                self.entry_points.append((node.name, tuple(sizes + [1] * (3 - len(sizes)))))
        for stage in ("vertex", "fragment"):
            if f"@{stage}" in node.attributes:
                self.stages[stage] = node.name
        if "@fragment" in node.attributes:
            # Fragment stages returning a struct write one colour attachment per `@location` field, whereas scalar or vector returns write one.
            located = [any(attribute.startswith("@location") for attribute in attributes)
                       for attributes in self.member_attributes.get(node.result, [])]
            self.targets = sum(located) if node.result in self.structs else 1
        parameters, result = self.functions[node.name]
        frame = {name: Value(name, kind) for (_, name, _), kind in zip(node.parameters, parameters)}
        signature = ", ".join(" ".join(attributes + [f"{name}: {self.wgsl(kind)}"])
                              for (attributes, name, _), kind in zip(node.parameters, parameters))
        returns = f" -> {' '.join(node.result_attributes + [self.wgsl(result)])}" if result is not None else ""
        body = self.statements(node.body, [frame], result, "    ")
        header = " ".join(node.attributes + [f"fn {node.name}({signature}){returns} {{"])
        return "\n".join([header] + body + ["}"]) + "\n"


def _power(base: Any, exponent: int) -> Any:
    result = base
    for _ in range(exponent - 1):
        result = result * base
    return result


def compile(
    source: str, algebra: Algebra, types: Mapping[str, GAType], constants: Mapping[str, Any], *, units: bool = False
) -> Program:
    """Compiling dialect `source` against `algebra`, named `types`, and Python `constants` lowers
    algebraic expressions to WGSL and returns the resulting `Program`. Passing `units=True` enforces
    per-blade physical unit consistency across operations, constants, and bindings."""
    return Compiler(algebra, types, constants, units=units).compile(source)
