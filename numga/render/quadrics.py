"""Implicit quadric regions, conics, and linear flats are evaluated directly on the GPU in the
scene's own algebra without introducing a metric.

Each subpixel sample maps back into the scene through `camera`'s least-squares `preimage`, yielding
`point = origin + x * step_across + y * step_up` in the complementary grade and opposite orientation
of `camera`'s planes. Every quadric (`Form <- Point`, of either output orientation) and optional
linear flat (`Form`) evaluates `(quadric(point) & point) + (flat & point)` with the extrinsic factor
placed first, so conics and lines render identically across projective planes, vector planes, and
spacetime diagrams.

A `REGION` layer covers samples where all `bounds` forms of a region are negative, whereas a `CURVE`
layer (`curves` and `flats`) anti-aliases the zero set to a constant thickness of `width` pixels by
dividing the form's value by its screen-space variation `fwidth`, making curve width independent of
overall form sign or scale.
"""
from __future__ import annotations

from enum import IntEnum
from functools import cache

import numpy as np

from numga import GATypeError, NumpyContext, UnitGrid, dim
from numga.extensor import Extensor
from numga.gatype import GAType
from numga.units import remap_grid_subspaces
from numga.wgsl import Shader, level_lines, samples_per_side

from .camera import Camera, extrinsic_first, placing, preimage, read, reading, whole
from .drawing import Draw


class Kind(IntEnum):
    """Coverage mode selecting negative-interior filling (`REGION`) or zero-set stroking (`CURVE`)."""
    REGION = 0
    CURVE = 1


source = """
// The quadrics, maps from points to the planes of their forms, and their linear parts, such planes, `bounds` to a region
// or one to a curve; each region's or curve's colour, and how much it covers.
var<storage, read> quadrics: array<Quadric>;
var<storage, read> flats: array<Form>;
var<storage, read> colours: array<vec3<f32>>;
var<uniform> opacity: f32;
var<uniform> bounds: u32;
// What the quadrics cover, a `Kind`, and a curve's width, in samples.
var<uniform> kind: f32;
var<uniform> width: f32;
// The picture's samples across and down; the point the camera reads at the origin of its readings, and the steps it
// reads as one across and one up.
var<uniform> samples: vec2<f32>;
var<uniform> origin: Point;
var<uniform> step_across: StepAcross;
var<uniform> step_up: StepUp;
var<uniform> form_scale: FormVal;

struct Corner {
    @builtin(position) position: vec4<f32>,
    @interpolate(flat) index: u32,
}

// Each quadric a pair of triangles over the whole picture.
@vertex
fn place(@builtin(vertex_index) index: u32) -> Corner {
    let corner = array<vec2<f32>, 6>(vec2<f32>(-1, -1), vec2<f32>(1, -1), vec2<f32>(1, 1),
                                     vec2<f32>(-1, -1), vec2<f32>(1, 1), vec2<f32>(-1, 1))[index % 6];
    return Corner(vec4<f32>(corner, 0.5, 1.0), index / 6);
}

@fragment
fn shade(corner: Corner) -> @location(0) vec4<f32> {
    // The sample's readings across and up, and the point the camera reads there.
    let framed = vec2<f32>(corner.position.x / samples.x * 2.0 - 1.0, 1.0 - corner.position.y / samples.y * 2.0);
    let reading_x = screen_middle_x + screen_half_x * framed.x;
    let reading_y = screen_middle_y + screen_half_y * framed.y;
    let point = origin + step_across * reading_x + step_up * reading_y;
    // The forms at the point, with their linear parts: a curve's own and its change across one sample; a region's
    // largest, negative where all of them are.
    var value = -1e30;
    for (var bound = 0u; bound < bounds; bound++) {
        let index = corner.index * bounds + bound;
        let current = (quadric_paired(quadrics[index](point), point) + flat_paired(flats[index], point)) / form_scale;
        value = max(value, current);
    }
    let rate = fwidth(value);
    let covered = select(level_mark(value, rate, width), select(0.0, 1.0, value < 0.0), kind == 0.0);
    if (covered <= 0.0) { discard; }
    return vec4<f32>(colours[corner.index] * opacity * covered, opacity * covered);
}
"""


@cache
def shader(
    Point: GAType, AcrossPlane: GAType, UpPlane: GAType, TowardPlane: GAType, WeightPlane: GAType,
    Screen: GAType, Depth: GAType, Weight: GAType, RawScreen: GAType, RawDepth: GAType,
    StepAcross: GAType, StepUp: GAType, Quadric: GAType, QuadricForm: GAType, Form: GAType, FormVal: GAType,
) -> Shader:
    """Compile and cache the unit-checked implicit-quadric shader."""
    q_pair = "plane & point" if extrinsic_first(QuadricForm) else "point & plane"
    f_pair = "plane & point" if extrinsic_first(Form) else "point & plane"
    form_pairing = f"""
fn quadric_paired(plane: QuadricForm, point: Point) -> FormVal {{
    return {q_pair};
}}

fn flat_paired(plane: Form, point: Point) -> FormVal {{
    return {f_pair};
}}
"""
    types = dict(
        Point=Point, AcrossPlane=AcrossPlane, UpPlane=UpPlane, TowardPlane=TowardPlane, WeightPlane=WeightPlane,
        Screen=Screen, Depth=Depth, Weight=Weight, RawScreen=RawScreen, RawDepth=RawDepth,
        StepAcross=StepAcross, StepUp=StepUp, Quadric=Quadric, QuadricForm=QuadricForm, Form=Form, FormVal=FormVal,
    )
    return Shader(level_lines() + placing(AcrossPlane) + form_pairing + source, Point.algebra, types, {})


def _full_quadric(quadrics: Extensor, Point: GAType) -> tuple[GAType, GAType]:
    algebra = quadrics.algebra
    out_base = form_of(quadrics)
    if quadrics.units.is_zero or not np.any(quadrics.kernel):
        q_form = out_base.derive.unit(UnitGrid.zero((len(out_base.output_subspace),)))
        q_type = algebra.gatype((out_base, Point)).derive.unit(
            UnitGrid.zero((len(out_base.output_subspace), len(Point.output_subspace)))
        )
        return q_type, q_form
    q_base = algebra.gatype((out_base, Point))
    q_units = remap_grid_subspaces(quadrics.gatype.units, quadrics.gatype.subspaces, q_base.subspaces)
    return q_base.derive.unit(q_units), out_base


def layer(quadrics: Extensor, flats: Extensor, kind: Kind, width: Extensor | float, colours: np.ndarray,
          camera: Camera, opacity: float) -> Draw:
    """Build a full-screen `Draw` pass evaluating `quadrics` (`[n, bounds]`) plus linear `flats`
    (`[n, bounds]`) over `camera` according to `kind`, with RGB `colours` (`[n, 3]` or `[3]`) and
    stroke `width` in pixels."""
    algebra = quadrics.algebra
    Plane = whole(camera.across, algebra)
    Point_base = points_read_by(Plane)
    origin, step_across, step_up, _ = preimage(camera, Point_base)
    if isinstance(width, Extensor):
        if not width.units.is_zero and width.unit != dim.pixel:
            raise GATypeError(f"quadric width must carry pixel units; got {width.gatype.signature}")
        width_px = float(width.to_array())
    else:
        width_px = float(width)
    screen_u = camera.screen_unit
    probe = origin + step_across * screen_u + step_up * screen_u
    has_q = not quadrics.units.is_zero and np.any(quadrics.kernel)
    has_f = not flats.units.is_zero and np.any(flats.kernel)
    q_val = read(quadrics(probe), probe) if has_q else None
    f_val = read(flats, probe) if has_f else None
    if q_val is not None and f_val is not None:
        combined = q_val + f_val
        form_u = dim.none if combined.units.is_zero else combined.unit
    elif q_val is not None:
        form_u = dim.none if q_val.units.is_zero else q_val.unit
    elif f_val is not None:
        form_u = dim.none if f_val.units.is_zero else f_val.unit
    else:
        form_u = dim.none

    cam_types = reading(probe, camera)
    Point = cam_types["Point"]
    Quadric, q_out_base = _full_quadric(quadrics, Point)
    QuadricForm = whole(quadrics(probe), algebra) if has_q else q_out_base
    Form = whole(flats, algebra, zero_if_empty=True)
    FormVal = algebra.gatype.scalar().derive.unit(form_u)
    StepAcross = whole(step_across, algebra)
    StepUp = whole(step_up, algebra)
    side = samples_per_side()
    rows, columns = camera.shape
    return Draw(
        shader(**cam_types, StepAcross=StepAcross, StepUp=StepUp, Quadric=Quadric,
               QuadricForm=QuadricForm, Form=Form, FormVal=FormVal),
        camera.shape, 6 * len(quadrics),
        dict(
            quadrics=quadrics.reshape(-1), flats=flats.reshape(-1),
            bounds=quadrics.shape[1], colours=np.broadcast_to(colours, (len(quadrics), 3)), opacity=opacity, kind=float(kind),
            width=width_px * side, samples=np.array([columns * side, rows * side], dtype=float),
            origin=origin, step_across=step_across, step_up=step_up,
            form_scale=camera.across.context.multivector.scalar(1.0, unit=form_u),
            **camera.uniforms(1.0, points=probe),
        ),
    )


def points_read_by(Plane: GAType) -> GAType:
    """Return the full-grade `GAType` of complementary grade and opposite orientation paired by
    `Plane`."""
    algebra = Plane.algebra
    grade = bin(int(Plane.output_subspace.masks[0])).count("1")
    return algebra.gatype.from_grades([len(algebra.signature) - grade]).derive.with_orientations(
        Plane.derive.flipped_orientation.orientations)


def nothing(kind: GAType, shape: tuple[int, ...]) -> Extensor:
    """Return a zero-filled polymorphic `Extensor` of `kind` with batch `shape`."""
    zero_kind = kind.derive.unit(UnitGrid.zero(tuple(len(s) for s in kind.subspaces)))
    return NumpyContext(kind.algebra).extensor(zero_kind, np.zeros(shape + kind.structural_shape))


def form_of(quadrics: Extensor) -> GAType:
    """Return the full-grade output `GAType` of `quadrics` with its orientation preserved."""
    output = quadrics.gatype.derive.output
    grade = bin(int(output.output_subspace.masks[0])).count("1")
    return quadrics.algebra.gatype.from_grades([grade]).derive.with_orientations(output.orientations)


def regions(quadrics: Extensor, colours: np.ndarray, camera: Camera, opacity: float = 1.0) -> Draw:
    """Draw `n` filled regions where all `bounds` forms in `quadrics` (`[n, bounds]`, mapping points
    to planes of either orientation) are negative, coloured by `colours` (`[n, 3]` or `[3]`)."""
    return layer(quadrics, nothing(form_of(quadrics), quadrics.shape), Kind.REGION, 0.0, colours, camera, opacity)


def curves(quadrics: Extensor, width: float, colours: np.ndarray, camera: Camera, opacity: float = 1.0) -> Draw:
    """Draw the zero-set curves of `quadrics` (`[n]`, mapping points to planes of either orientation)
    at `width` pixels wide in `colours` (`[n, 3]` or `[3]`), independent of overall form sign."""
    return layer(quadrics[:, None], nothing(form_of(quadrics), quadrics.shape + (1,)), Kind.CURVE, width, colours,
                 camera, opacity)


def flats(planes: Extensor, width: float, colours: np.ndarray, camera: Camera, opacity: float = 1.0) -> Draw:
    """Draw the zero-set lines of linear `planes` (`[n]`, of either orientation) across `camera` at
    `width` pixels wide in `colours` (`[n, 3]` or `[3]`)."""
    Form = whole(planes, planes.algebra)
    Point = points_read_by(whole(camera.across, planes.algebra))
    return layer(nothing(planes.algebra.gatype((Form, Point)), planes.shape + (1,)), planes[:, None], Kind.CURVE, width,
                 colours, camera, opacity)
