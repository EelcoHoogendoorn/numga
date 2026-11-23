"""numga's WGSL dialect computes with scalars of either orientation as numga does: in a shader, a quotient, a product
or a reciprocal has numga's value and numga's orientation, which decides where it may be stored, and a function of a
number has numga's orientation, or is refused where numga refuses the number. A value of the algebra of any size crosses
from the vertex stage to the fragment stage whole."""

from itertools import product

import numpy as np
import pytest

pytest.importorskip("wgpu")

from numga import Algebra, GATypeError, NumpyContext, Orientation, dim, stack
from numga.algebras import PGA3D

from numga.render.drawing import Draw, Target, drawn
from numga.wgsl import Shader

ga = Algebra("x+y+z+w+")
mv = NumpyContext(ga).multivector
Point = ga.gatype.antivector()                      # Antivector-
Plane = ga.gatype.vector()                          # Vector+
# The join of three points, and an amount, what is integrated over the space.
Facet = ga.gatype.antitrivector()                   # Antitrivector-
Amount = ga.gatype.antiscalar()                     # Antiscalar-
types = dict(Point=Point, Plane=Plane, Facet=Facet, Amount=Amount)
# Single precision against numga's double, relative to each result's largest size.
SINGLE_PRECISION = 3e-4
n_cases = 64

# A tetrahedron's corners, a plane and an amount for each case; each expression's result stored as the type numga
# gives it.
source = """
var<storage, read> corners: array<Point>;
var<storage, read> planes: array<Plane>;
var<storage, read> amounts: array<Amount>;
var<storage, read_write> ramps: array<Plane>;
var<storage, read_write> facets_over_readings: array<Facet>;
var<storage, read_write> scaled_planes: array<Plane>;
var<storage, read_write> facets_over_volumes: array<Plane>;
var<storage, read_write> reciprocals: array<Amount>;

@compute @workgroup_size(8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let k = id.x;
    if (k >= arrayLength(&planes)) {
        return;
    }
    let corner = corners[4u * k];
    let facet = corners[4u * k + 1u] & corners[4u * k + 2u] & corners[4u * k + 3u];
    let volume = corner & facet;
    ramps[k] = facet / (facet & corner);
    facets_over_readings[k] = facet / (planes[k] & corner);
    scaled_planes[k] = (volume * volume) * planes[k];
    facets_over_volumes[k] = (1.0 / volume) * facet;
    reciprocals[k] = amounts[k].inverse();
}
"""


def cases() -> tuple:
    random = np.random.default_rng(3)
    corners = mv.vector(random.normal(size=(n_cases, 4, 4))).dual()            # [cases, corners] Point-
    planes = mv.vector(random.normal(size=(n_cases, 4)))                         # [cases] Plane+
    amounts = mv.scalar(random.normal(size=(n_cases, 1))).dual()               # [cases] Amount-
    return corners, planes, amounts


def test_quotients_products_and_reciprocals_are_numgas():
    corners, planes, amounts = cases()
    traced = Shader(source, ga, types, {})((1, n_cases), corners=corners.reshape(-1), planes=planes,
                                            amounts=amounts)
    corner = corners[:, 0]                                                        # [cases] Point-
    facet = corners[:, 1] & corners[:, 2] & corners[:, 3]                        # [cases] Facet-
    volume = corner & facet                                                       # [cases] Scalar-
    expected = dict(ramps=facet / (facet & corner), facets_over_readings=facet / (planes & corner),
                    scaled_planes=(volume * volume) * planes, facets_over_volumes=volume.inverse() * facet,
                    reciprocals=amounts.inverse())
    for name, value in expected.items():
        # The difference is numga's, which takes only values of one orientation.
        error = np.asarray((traced[name][0] - value).kernel)
        assert np.abs(error).max() <= SINGLE_PRECISION * np.abs(np.asarray(value.kernel)).max(), name


def test_a_quotient_of_the_other_orientation_is_not_stored():
    # A facet over a reading of a point by a plane stays a facet, intrinsic: no extrinsic plane holds it.
    wrong = source.replace("var<storage, read_write> facets_over_readings: array<Facet>;",
                           "var<storage, read_write> facets_over_readings: array<Plane>;")
    with pytest.raises(SyntaxError):
        Shader(wrong, ga, types, {})


# The product of two planes, a scalar and a bivector, seven coefficients, carried from the vertices of a triangle over
# the whole picture to its fragments with a point after it, and the point turned by it there, read by the planes x, y,
# z and w.
crossing_source = """
var<uniform> first: Plane;
var<uniform> second: Plane;
var<uniform> place: Point;

struct Corner {
    @builtin(position) position: vec4<f32>,
    turn: Turn,
    place: Point,
}

@vertex
fn spread(@builtin(vertex_index) index: u32) -> Corner {
    let corner = array<vec2<f32>, 3>(vec2<f32>(-1, -1), vec2<f32>(3, -1), vec2<f32>(-1, 3))[index];
    return Corner(vec4<f32>(corner, 0.5, 1.0), first * second, place);
}

@fragment
fn shade(corner: Corner) -> @location(0) vec4<f32> {
    let moved = corner.turn >> corner.place;
    return vec4<f32>(mv.x & moved, mv.y & moved, mv.z & moved, mv.w & moved);
}
"""


def test_a_value_of_seven_coefficients_crosses_between_stages():
    random = np.random.default_rng(5)
    first, second = mv.vector(random.normal(size=(2, 4)))                      # [] Plane+, Plane+
    place = mv.vector(random.normal(size=4)).dual()                             # [] Point-
    turn = first * second                                                       # [] Even+
    shader = Shader(crossing_source, ga, types | dict(Turn=turn.gatype), {})
    image, = drawn([Draw(shader, (4, 4), 3, dict(first=first, second=second, place=place))], Target(("rgba32float",), False), 1)
    expected = (stack((mv.x, mv.y, mv.z, mv.w)) & (turn >> place)).to_array()   # [4]
    assert np.abs(image - expected).max() <= SINGLE_PRECISION * np.abs(expected).max()


# numga's functions of a number, with the bounds of the one that takes them, and two that numga has not.
functions = dict(square_root=(), inverse_square_root=(), exp=(), log=(), sin=(), cos=(), tan=(), arcsin=(), arccos=(),
                 arctan=(), sinh=(), cosh=(), tanh=(), abs=(), inverse=(), clip=(0.0, 1.0), sign=(), floor=())
# A number of either orientation, by the name of a uniform of it.
numbers = dict(extrinsic=ga.gatype.scalar(), intrinsic=ga.gatype.antipseudoscalar())


def test_functions_of_numbers_have_numgas_orientation():
    disagreements = []
    for (name, bounds), orientation, given in product(functions.items(), numbers, (False, True)):
        number = mv(numbers[orientation], [0.5])                                # [] Scalar+ or Scalar-
        try:
            result = getattr(number, name)(*bounds).gatype.orientation.value
        except (GATypeError, AttributeError):
            result = None
        # The function of a number read at run time, or given when the shader compiles, added to a number of the
        # orientation numga gives its result: numga adds only numbers of one orientation.
        source = f"""
var<uniform> extrinsic: f32;
var<uniform> intrinsic: Intrinsic;
{"" if given else "var<uniform> number: Number;"}
var<storage, read_write> results: array<f32>;

@compute @workgroup_size(1)
fn main() {{
    results[0] = number.{name}({", ".join(map(str, bounds))}) + {result or "extrinsic"};
}}
"""
        try:
            Shader(source, ga, dict(Intrinsic=numbers["intrinsic"], Number=numbers[orientation]),
                   dict(number=number) if given else {})
            taken = True
        except SyntaxError:
            taken = False
        if taken != (result is not None):
            disagreements.append((name, orientation, "given" if given else "read"))
    assert not disagreements


def test_units_checked_shader_propagates_per_blade_units():
    pmv = NumpyContext(PGA3D).multivector
    Scalar = PGA3D.gatype.scalar()
    Plane = PGA3D.gatype.vector().derive.projective(dim.length)
    WorldPoint = PGA3D.gatype.antivector().derive.projective(dim.length)
    Bivector = PGA3D.gatype.bivector()
    Antibivector = PGA3D.gatype.antibivector()

    Length = Scalar.derive.unit(dim.length)
    Duration = Scalar.derive.unit(dim.time)
    Energy = Scalar.derive.unit(dim.mass * dim.length**2 / dim.time**2)
    Power = Scalar.derive.unit(dim.mass * dim.length**2 / dim.time**3)
    Rate = Bivector.derive.unit(1 / dim.time).derive.projective(dim.length)
    SpinRate = Bivector.derive.nondegenerate.derive.unit(1 / dim.time)
    Momentum = Antibivector.derive.unit(dim.mass * dim.length / dim.time).derive.projective(dim.length)
    Forque = Antibivector.derive.unit(dim.mass * dim.length / dim.time**2).derive.projective(dim.length)

    coords = np.array([[2.0, 0.5, -0.3], [0.4, -1.2, 0.8], [3.0, 1.0, 0.2]])
    points = pmv.point(coords, unit=dim.length)
    masses = pmv.scalar([[1.2], [0.8], [1.5]], unit=dim.mass)
    inertia = (points.regressive(points.commutator(Bivector)) * masses).sum(axis=0)
    Inertia = inertia.gatype

    unit_types = dict(
        Plane=Plane, Point=WorldPoint, Length=Length, Duration=Duration,
        Energy=Energy, Power=Power, Rate=Rate, SpinRate=SpinRate, Momentum=Momentum, Forque=Forque, Inertia=Inertia,
    )
    dt_val = pmv.scalar(0.25, unit=dim.time)
    offset_val = pmv.scalar(1.5, unit=dim.length)

    unit_source = """
var<uniform> inertia: Inertia;
var<uniform> step_dt: Duration;
var<storage, read> points: array<Point>;
var<storage, read> rates: array<Rate>;
var<storage, read> spins: array<SpinRate>;
var<storage, read> forques: array<Forque>;
var<storage, read_write> moved: array<Point>;
var<storage, read_write> momenta: array<Momentum>;
var<storage, read_write> distances: array<Length>;
var<storage, read_write> energies: array<Energy>;
var<storage, read_write> powers: array<Power>;

@compute @workgroup_size(8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&points)) {
        return;
    }
    let plane = mv.x - offset * mv.w;
    let p = points[i];
    let r = rates[i];
    let m = inertia(r);
    let d_plane = plane & p;
    let d_origin = p.antinorm();
    let d_clamped = select(d_origin, max(d_plane, 0.0), d_plane > 0.0);
    let area = d_clamped ** 2;
    moved[i] = (spins[i] * step_dt).exp() >> p;
    momenta[i] = m;
    distances[i] = sqrt(area);
    energies[i] = (r & m) / 2.0;
    powers[i] = r & forques[i];
}
"""
    shader = Shader(unit_source, PGA3D, unit_types, dict(offset=offset_val))

    rates = pmv(Rate, [[0.3, -0.2, 0.4, 0.5, -0.1, 0.2], [0.1, 0.4, -0.3, -0.2, 0.6, 0.1], [-0.2, 0.1, 0.5, 0.3, 0.2, -0.4]])
    spins = pmv(SpinRate, [[0.3, -0.2, 0.4], [0.1, 0.4, -0.3], [-0.2, 0.1, 0.5]])
    forques = pmv(Forque, [[1.0, -0.5, 0.3, 0.4, 0.2, -0.1], [-0.3, 0.8, 0.2, -0.5, 0.1, 0.6], [0.2, 0.3, -0.7, 0.1, -0.4, 0.2]])

    out = shader((3,), inertia=inertia, step_dt=dt_val, points=points, rates=rates, spins=spins, forques=forques)

    assert out["moved"].gatype == WorldPoint
    assert out["momenta"].gatype == Momentum
    assert out["distances"].gatype == Length
    assert out["energies"].gatype == Energy
    assert out["powers"].gatype == Power

    expected_moved = (spins * dt_val).exp() >> points
    expected_momenta = inertia(rates)
    expected_energies = (rates & expected_momenta) / 2.0
    expected_powers = rates & forques
    plane = pmv.x - offset_val * pmv.w
    d_plane = plane & points
    d_origin = points.antinorm()
    expected_dist = np.where(d_plane > 0, np.maximum(d_plane.to_array(), 0.0), d_origin.to_array())

    np.testing.assert_allclose(out["moved"].kernel, expected_moved.kernel, atol=2e-4)
    np.testing.assert_allclose(out["momenta"].kernel, expected_momenta.kernel, atol=2e-4)
    np.testing.assert_allclose(out["distances"].to_array(), expected_dist, atol=2e-4)
    np.testing.assert_allclose(out["energies"].kernel, expected_energies.kernel, atol=2e-4)
    np.testing.assert_allclose(out["powers"].kernel, expected_powers.kernel, atol=2e-4)

    # Dispatch boundary refuses wrong-unit extensors and bare numbers for dimensioned inputs.
    with pytest.raises(GATypeError):
        shader((3,), inertia=inertia, step_dt=offset_val, points=points, rates=rates, spins=spins, forques=forques)
    with pytest.raises(GATypeError):
        shader((3,), inertia=inertia, step_dt=0.25, points=points, rates=rates, spins=spins, forques=forques)
    with pytest.raises(GATypeError):
        shader((3,), inertia=inertia, step_dt=dt_val, points=points, rates=rates, spins=spins, forques=expected_momenta)


def test_units_checked_shader_refuses_mismatches():
    Scalar = PGA3D.gatype.scalar()
    Plane = PGA3D.gatype.vector().derive.projective(dim.length)
    WorldPoint = PGA3D.gatype.antivector().derive.projective(dim.length)
    Bivector = PGA3D.gatype.bivector()
    Antibivector = PGA3D.gatype.antibivector()

    Length = Scalar.derive.unit(dim.length)
    Duration = Scalar.derive.unit(dim.time)
    Rate = Bivector.derive.unit(1 / dim.time).derive.projective(dim.length)
    Momentum = Antibivector.derive.unit(dim.mass * dim.length / dim.time).derive.projective(dim.length)
    Forque = Antibivector.derive.unit(dim.mass * dim.length / dim.time**2).derive.projective(dim.length)
    unit_types = dict(
        Plane=Plane, Point=WorldPoint, Length=Length, Duration=Duration,
        Rate=Rate, Momentum=Momentum, Forque=Forque,
    )

    bad_bodies = [
        "let x = length + duration;",
        "let x = momentum + forque;",
        "let x = (mv.x - 2.0 * mv.w) & point;",
        "let x = rate.exp();",
        "let x = length.exp();",
        "let x = exp(length);",
        "let x = pow(length, 0.5);",
        "let x = min(length, duration);",
        "let x = length < duration;",
        "let x = length < 1.0;",
        "out_length[0] = duration;",
        "out_f32[0] = length;",
        "out_momentum[0] = forque;",
    ]
    for body in bad_bodies:
        bad_source = f"""
var<uniform> length: Length;
var<uniform> duration: Duration;
var<uniform> point: Point;
var<uniform> rate: Rate;
var<uniform> momentum: Momentum;
var<uniform> forque: Forque;
var<storage, read_write> out_length: array<Length>;
var<storage, read_write> out_f32: array<f32>;
var<storage, read_write> out_momentum: array<Momentum>;

@compute @workgroup_size(1)
fn main() {{
    {body}
}}
"""
        with pytest.raises(SyntaxError, match="line"):
            Shader(bad_source, PGA3D, unit_types, {})


def test_cast_drops_narrow_traits_for_function_arguments():
    # Embedding a degenerate direction (which carries ReverseProductZero) into a Point argument must emit
    # the declared `Point` struct, not a separate trait-carrying struct, in both dimensionless and dimensioned shaders.
    plain_source = """
var<uniform> camera: Motor;
var<storage, read_write> out: array<f32>;

fn read_z(p: Point) -> f32 {
    return mv.z & p;
}

@compute @workgroup_size(1)
fn main() {
    let direction = camera >> -mv.z.dual();
    out[0] = read_z(direction);
}
"""
    shader = Shader(plain_source, PGA3D, dict(Point=PGA3D.gatype.antivector(), Motor=PGA3D.gatype.rotor()), {})
    out = shader((1,), camera=NumpyContext(PGA3D).multivector.rotor())
    assert np.allclose(out["out"], [-1.0])

    Point = PGA3D.gatype.antivector().derive.projective(dim.length)
    Motor = PGA3D.gatype.rotor().derive.projective(dim.length)
    Length = PGA3D.gatype.scalar().derive.unit(dim.length)
    checked_source = """
var<uniform> camera: Motor;
var<uniform> step: Length;
var<storage, read_write> out: array<Length>;

fn read_z(p: Point) -> Length {
    return mv.z & p;
}

@compute @workgroup_size(1)
fn main() {
    let direction = camera >> (-mv.z.dual() * step);
    out[0] = read_z(direction);
}
"""
    mv = NumpyContext(PGA3D).multivector
    checked = Shader(checked_source, PGA3D, dict(Point=Point, Motor=Motor, Length=Length), {})
    out = checked((1,), camera=mv.rotor().retyped(Motor), step=mv.scalar(2.0, unit=dim.length))
    assert np.allclose(out["out"].to_array(), [-2.0])
    assert out["out"].unit == dim.length


def test_quadric_crossings_and_typed_array_constructors():
    """`solids.quadric_crossings` returns a unit-typed `Crossings` struct rather than `vec2<f32>`,
    and `vecN`/`array` constructors enforce element physical units."""
    from numga.render import solids

    u = solids.mv.units
    source = """
var<uniform> quadric: Quadric;
var<uniform> start: Point;
var<uniform> direction: Direction;
var<storage, read_write> out: array<Distance>;

@compute @workgroup_size(1)
fn main() {
    let along = along_ray(quadric, start, direction);
    let roots = crossings(along);
    let pair = array<Distance, 2>(roots.first, roots.second);
    out[0] = entry(along);
    out[1] = pair[0];
    out[2] = pair[1];
}
"""
    shader = Shader(
        solids.quadric_crossings() + source,
        PGA3D,
        solids.ray_types(dim.length),
        solids.ray_constants(dim.length),
    )
    sphere = solids.ball(solids.origin, 2.0 * u.length)
    start = solids.origin + solids.mv.z.dual() * (5.0 * u.length)
    direction = -solids.mv.z.dual()
    out = shader((3,), quadric=sphere, start=start, direction=direction)["out"]
    assert out.unit == dim.length
    assert np.allclose(out.to_array(), [3.0, 7.0, 3.0], atol=1e-5)

    # Putting a dimensioned scalar into `vec2<f32>` or a wrong-unit scalar into `array<Distance, 2>` fails compilation.
    for bad_line in (
        "let bad = vec2<f32>(roots.first, roots.second);",
        "let bad = array<Distance, 2>(roots.first, along.b);",
    ):
        bad_src = f"""
var<uniform> quadric: Quadric;
var<uniform> start: Point;
var<uniform> direction: Direction;
var<storage, read_write> out: array<Distance>;

@compute @workgroup_size(1)
fn main() {{
    let along = along_ray(quadric, start, direction);
    let roots = crossings(along);
    {bad_line}
    out[0] = roots.first;
}}
"""
        with pytest.raises(SyntaxError, match="line"):
            Shader(solids.quadric_crossings() + bad_src, PGA3D, solids.ray_types(dim.length), solids.ray_constants(dim.length))
