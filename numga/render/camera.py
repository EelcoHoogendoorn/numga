"""A camera reads the points of a scene directly in the scene's own algebra through three planes: `across & point`,
`up & point`, and `toward & point` measure horizontal position, vertical position, and depth toward the viewer, each
divided by the affine weight `weight & point + unit`. In a projective algebra `weight` pairs with the plane at infinity;
in a vector algebra or a chart whose generators are all degenerate, points are offsets from the origin with unit weight
(`weight = 0`, `unit = 1`); choosing another plane gives a central projection, such as viewing the three-sphere along
`w`.

Because the regressive product requires no metric, the same shader source compiles for every signature and dimension,
reading projective spaces, vector spaces, and spacetime diagrams alike without moving geometry into another algebra.
Callers declare every camera plane explicitly, including `weight`, because neither generator names nor metric signature
determine which plane weighs points when a degenerate generator instead carries an auxiliary quantity such as entropy.

Orientation governs factor order in every camera pairing: the extrinsic factor stands on the left and the intrinsic
factor on the right (`extrinsic_first`), matching `mv.x & point` and `wavevector & direction`. Reconstructing scene
points from picture readings (`preimage`) inverts the four camera pairings on `Point`'s basis via least squares when a
view leaves directions along the sightline unconstrained. Orientation rules for regressive pairings are detailed in
`docs/orientation.md`.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from numga import Algebra, GATypeError, NumpyContext, Unit, UnitGrid, dim
from numga.extensor import Extensor
from numga.gatype import GAType, Orientation
from numga.units import remap_grid_subspaces


def _framing_pair(value: Extensor | np.ndarray, name: str) -> tuple[np.ndarray, Unit | None]:
    """Read a 2-element framing pair (`middle` or `half`) and its physical unit (`dim.none` for
    plain arrays, `None` for structurally zero extensors)."""
    if isinstance(value, Extensor):
        unit = None if value.units.is_zero else value.unit
        return np.asarray(value.to_array(), dtype=float).reshape(2), unit
    return np.asarray(value, dtype=float).reshape(2), dim.none


class Camera(NamedTuple):
    """Camera planes (`across`, `up`, `toward`), affine weight (`weight`, `unit`), picture centre and half-extents in
    camera readings (`middle`, `half`), and optional horizontal resolution (`pixels`) determine a view in
    `across.algebra`. `across & point / weight` and `up & point / weight` must match the screen-reading unit of
    `middle` and `half` (`dim.pixel` for pixel-mapped cameras, `dim.none` for dimensionless cameras, or a consistent
    scene length unit with explicit `pixels`)."""
    across: Extensor
    up: Extensor
    toward: Extensor
    weight: Extensor
    unit: float
    middle: Extensor | np.ndarray
    half: Extensor | np.ndarray
    pixels: int | None = None

    @property
    def algebra(self) -> Algebra:
        return self.across.algebra

    @property
    def screen_unit(self) -> Unit:
        """Physical unit of `middle` and `half` camera readings (rejecting conflicting units or
        non-pixel cameras without explicit `pixels`)."""
        _, mid_u = _framing_pair(self.middle, "middle")
        _, half_u = _framing_pair(self.half, "half")
        if mid_u is not None and half_u is not None and mid_u != half_u:
            raise GATypeError(f"Camera.middle unit {mid_u} does not match Camera.half unit {half_u}")
        unit = half_u if half_u is not None else (mid_u if mid_u is not None else dim.none)
        if unit != dim.pixel and self.pixels is None:
            raise GATypeError(f"non-pixel Camera ({unit}) requires explicit horizontal resolution `pixels`")
        return unit

    @property
    def _middle_array(self) -> np.ndarray:
        return _framing_pair(self.middle, "middle")[0]

    @property
    def _half_array(self) -> np.ndarray:
        return _framing_pair(self.half, "half")[0]

    @property
    def _columns(self) -> int:
        if self.pixels is not None:
            return int(self.pixels)
        return round(float(2 * self._half_array[0]))

    @property
    def pixel(self) -> Extensor | float:
        """One horizontal pixel spans `2 * half[0] / columns` in camera readings (`Scalar+` carrying
        `screen_unit` for dimensional cameras, bare `float` for dimensionless cameras)."""
        size = float(2 * self._half_array[0] / self._columns)
        unit = self.screen_unit
        if unit == dim.none:
            return size
        return self.across.context.multivector.scalar(size, unit=unit)

    @property
    def shape(self) -> tuple[int, int]:
        """Row and column counts preserve the aspect ratio of `half` at `_columns` columns across."""
        half = self._half_array
        if self.pixels is None:
            return round(float(2 * half[1])), round(float(2 * half[0]))
        return round(float(self.pixels * half[1] / half[0])), int(self.pixels)

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """Horizontal and vertical bounds `(left, right, bottom, top)` span `middle - half` to `middle + half`."""
        middle, half = self._middle_array, self._half_array
        left, bottom = middle - half
        right, top = middle + half
        return float(left), float(right), float(bottom), float(top)

    def uniforms(
        self, depth: Extensor | float, *, points: Extensor | None = None,
    ) -> dict[str, Extensor | np.ndarray | float]:
        """Bind camera planes, typed framing readings, and symmetric depth range `depth` to the
        `placing` uniform names."""
        if points is not None:
            screen_u, depth_u, weight_u = check_projection(points, self)
            raw_orient, weight_orient, screen_orient = _pairing_orientations(points, self)
        else:
            screen_u = self.screen_unit
            depth_u, weight_u = screen_u, dim.none
            raw_orient = weight_orient = screen_orient = Orientation.extrinsic
        mv = self.across.context.multivector
        Scalar = self.algebra.gatype.scalar()
        RawScalar = Scalar.derive.with_orientations((raw_orient,))
        WeightScalar = Scalar.derive.with_orientations((weight_orient,))
        ScreenScalar = Scalar.derive.with_orientations((screen_orient,))
        middle, half = self._middle_array, self._half_array
        if isinstance(depth, Extensor):
            if not depth.units.is_zero and depth.unit != depth_u:
                raise GATypeError(f"camera depth unit {depth.unit} does not match expected {depth_u}")
            depth_scalar = depth
        else:
            depth_scalar = mv(ScreenScalar.derive.unit(depth_u), float(depth))

        def _plane(plane: Extensor) -> Extensor:
            return 0 * plane if not plane.units.is_zero and not np.any(plane.kernel) else plane

        return dict(
            screen_across=_plane(self.across),
            screen_up=_plane(self.up),
            screen_toward=_plane(self.toward),
            screen_weight=_plane(self.weight),
            screen_unit=mv(WeightScalar.derive.unit(weight_u), float(self.unit)),
            screen_middle_x=mv(ScreenScalar.derive.unit(screen_u), float(middle[0])),
            screen_middle_y=mv(ScreenScalar.derive.unit(screen_u), float(middle[1])),
            screen_half_x=mv(ScreenScalar.derive.unit(screen_u), float(half[0])),
            screen_half_y=mv(ScreenScalar.derive.unit(screen_u), float(half[1])),
            screen_depth=depth_scalar,
            screen_scale=mv(RawScalar.derive.unit(screen_u * weight_u), 1.0),
            depth_scale=mv(ScreenScalar.derive.unit(depth_u), 1.0),
        )


def whole(element: Extensor, algebra: Algebra, *, zero_if_empty: bool = False) -> GAType:
    """Expanding `element`'s support to all blades of its occupied grades in `algebra` while keeping
    its orientation and per-blade units gives the full-grade shader type that fits narrower subspaces
    and multi-grade values alike."""
    # Count set bits in each blade mask to collect every occupied grade.
    grades = sorted({bin(int(mask)).count("1") for mask in element.gatype.output_subspace.masks})
    base = algebra.gatype.from_grades(grades).derive.with_orientations(element.gatype.orientations)
    if zero_if_empty and not np.any(element.kernel):
        return base.derive.unit(UnitGrid.zero((len(base.output_subspace),)))
    units = remap_grid_subspaces(element.gatype.units, element.gatype.subspaces, base.subspaces)
    return base.derive.unit(units)


def check_projection(points: Extensor, camera: Camera) -> tuple[Unit, Unit, Unit]:
    """Verify that `camera` planes map `points` into `camera.screen_unit` after homogeneous weighting,
    returning `(screen_unit, depth_unit, weight_unit)`."""
    screen_u = camera.screen_unit
    weight_u = dim.none
    if not camera.weight.units.is_zero and np.any(camera.weight.kernel):
        weighted = read(camera.weight, points)
        if not weighted.units.is_zero:
            if camera.unit != 0:
                if weighted.unit != dim.none:
                    raise GATypeError(
                        f"camera.weight must map points to dimensionless weight when camera.unit != 0; got {weighted.gatype.signature}"
                    )
            else:
                weight_u = weighted.unit
    for name, plane in (("across", camera.across), ("up", camera.up)):
        if plane.units.is_zero or not np.any(plane.kernel):
            continue
        projected = read(plane, points)
        if not projected.units.is_zero and projected.unit / weight_u != screen_u:
            raise GATypeError(
                f"camera.{name} must map points to {screen_u}; got {projected.unit / weight_u}"
            )
    depth_u = screen_u
    if not camera.toward.units.is_zero and np.any(camera.toward.kernel):
        projected = read(camera.toward, points)
        if not projected.units.is_zero:
            depth_u = projected.unit / weight_u
    return screen_u, depth_u, weight_u


def _pairing_orientations(points: Extensor, camera: Camera) -> tuple[Orientation, Orientation, Orientation]:
    """Orientations of `(raw_reading, weight_reading, screen_reading)` when `camera` pairs with `points`."""
    raw_orient = Orientation.extrinsic
    for plane in (camera.across, camera.up):
        if not plane.units.is_zero and np.any(plane.kernel):
            raw_orient = read(plane, points).gatype.orientation
            break
    weight_orient = (
        read(camera.weight, points).gatype.orientation
        if camera.unit == 0 and not camera.weight.units.is_zero and np.any(camera.weight.kernel)
        else Orientation.extrinsic
    )
    screen_orient = Orientation.extrinsic if raw_orient is weight_orient else Orientation.intrinsic
    return raw_orient, weight_orient, screen_orient


def reading(points: Extensor, camera: Camera) -> dict[str, GAType]:
    """Full-grade unit-checked `Point`, camera plane, and screen scalar shader types for `points` and `camera`."""
    screen_u, depth_u, weight_u = check_projection(points, camera)
    raw_orient, weight_orient, screen_orient = _pairing_orientations(points, camera)
    algebra = points.algebra
    Scalar = algebra.gatype.scalar()
    RawScalar = Scalar.derive.with_orientations((raw_orient,))
    WeightScalar = Scalar.derive.with_orientations((weight_orient,))
    ScreenScalar = Scalar.derive.with_orientations((screen_orient,))
    return dict(
        Point=whole(points, algebra),
        AcrossPlane=whole(camera.across, algebra, zero_if_empty=True),
        UpPlane=whole(camera.up, algebra, zero_if_empty=True),
        TowardPlane=whole(camera.toward, algebra, zero_if_empty=True),
        WeightPlane=whole(camera.weight, algebra, zero_if_empty=True),
        Screen=ScreenScalar.derive.unit(screen_u),
        Depth=ScreenScalar.derive.unit(depth_u),
        Weight=WeightScalar.derive.unit(weight_u),
        RawScreen=RawScalar.derive.unit(screen_u * weight_u),
        RawDepth=RawScalar.derive.unit(depth_u * weight_u),
    )


def preimage(camera: Camera, Point: GAType) -> tuple[Extensor, Extensor, Extensor, Extensor]:
    """Solving the camera's four pairings on `Point`'s basis in least squares yields `(origin, across, up, toward)` at
    unit weight for `origin` and zero weight for the three steps, so readings `(x, y, z)` map back to
    `origin + x * across + y * up + z * toward`. `origin` carries scene point units and the three steps carry
    `scene_unit / screen_unit`."""
    bare_point = Point.derive.dimensionless
    bare_context = NumpyContext(bare_point.algebra)
    n_coefficients = len(bare_point.output_subspace.masks)
    eye = np.eye(n_coefficients)
    basis = bare_context.extensor(bare_point, eye)                               # [coefficients] Point
    readers = (camera.across, camera.up, camera.toward, camera.weight)
    readings = np.stack([
        read(
            Extensor._from_prepared_kernel(bare_context, reader.gatype.derive.dimensionless, np.asarray(reader.kernel)),
            basis,
        ).to_array()
        for reader in readers
    ])
    # Columns specify target (across, up, toward, weight) readings for origin and unit steps along each axis.
    wanted = np.zeros((4, 4))
    wanted[[0, 1, 2], [1, 2, 3]] = 1.0
    wanted[3, 0] = 1.0 - camera.unit
    coefficients = np.linalg.lstsq(readings, wanted, rcond=None)[0]              # [coefficients, 4]

    screen_u = camera.screen_unit
    context = camera.across.context
    targets = (screen_u, screen_u, screen_u, dim.none)
    point_units: dict[int, Unit] = {}
    for reader, target_unit in zip(readers, targets):
        if reader.units.is_zero or not np.any(reader.kernel):
            continue
        for j in range(n_coefficients):
            basis_j = context.extensor(
                bare_point.derive.unit(UnitGrid.from_entries((n_coefficients,), {j: dim.none})),
                eye[j],
            )
            value = read(reader, basis_j)
            if value.units.is_zero or abs(float(value.to_array())) == 0.0:
                continue
            blade_unit = target_unit / value.unit
            prev = point_units.get(j)
            if prev is not None and prev != blade_unit:
                raise GATypeError(
                    f"camera planes assign incompatible units {prev} and {blade_unit} to preimage blade"
                )
            point_units[j] = blade_unit

    step_scales = (dim.none, 1 / screen_u, 1 / screen_u, 1 / screen_u)
    results = []
    for index, scale in enumerate(step_scales):
        column = coefficients[:, index].copy()
        peak = float(np.max(np.abs(column))) if column.size else 0.0
        tol = 1e-12 * max(peak, 1.0)
        column[np.abs(column) <= tol] = 0.0
        entries = {
            j: point_units[j] * scale
            for j in range(n_coefficients)
            if column[j] != 0.0 and j in point_units
        }
        gatype = bare_point.derive.unit(UnitGrid.from_entries((n_coefficients,), entries))
        results.append(context.extensor(gatype, column))
    return tuple(results)


def extrinsic_first(Plane: GAType) -> bool:
    """Non-intrinsic camera planes stand on the left of `&` when paired against intrinsic scene elements."""
    return Plane.orientation is not Orientation.intrinsic


def read(plane: Extensor, point: Extensor) -> Extensor:
    """Pairing `plane` with `point` via `&` places the extrinsic factor on the left."""
    return plane & point if extrinsic_first(plane.gatype) else point & plane


def placing(Plane: GAType) -> str:
    """The WGSL camera block defines `across_of`, `up_of`, `toward_of`, `weight_of`, `clip`, and
    `screen_of` with factor order determined by `Plane`'s orientation."""
    pair = (lambda p, q: f"{p} & {q}") if extrinsic_first(Plane) else (lambda p, q: f"{q} & {p}")
    return f"""
var<uniform> screen_across: AcrossPlane;
var<uniform> screen_up: UpPlane;
var<uniform> screen_toward: TowardPlane;
var<uniform> screen_weight: WeightPlane;
var<uniform> screen_unit: Weight;
var<uniform> screen_middle_x: Screen;
var<uniform> screen_middle_y: Screen;
var<uniform> screen_half_x: Screen;
var<uniform> screen_half_y: Screen;
var<uniform> screen_depth: Depth;
var<uniform> screen_scale: RawScreen;
var<uniform> depth_scale: Depth;

// Camera plane pairings with the extrinsic factor on the left.
fn across_of(point: Point) -> RawScreen {{
    return {pair("screen_across", "point")};
}}

fn up_of(point: Point) -> RawScreen {{
    return {pair("screen_up", "point")};
}}

fn toward_of(point: Point) -> RawDepth {{
    return {pair("screen_toward", "point")};
}}

// Affine point weight from pairing with the weight plane plus the constant offset.
fn weight_of(point: Point) -> Weight {{
    return ({pair("screen_weight", "point")}) + screen_unit;
}}

// Clip-space position and normalized depth from weight-divided camera readings.
fn clip(point: Point) -> vec4<f32> {{
    let weight = weight_of(point);
    let x = (across_of(point) / weight - screen_middle_x) / screen_half_x;
    let y = (up_of(point) / weight - screen_middle_y) / screen_half_y;
    let z = 0.5 - (toward_of(point) / weight) / screen_depth;
    return vec4<f32>(x, y, z, 1.0);
}}

// Unweighted horizontal and vertical camera readings of a displacement or direction.
fn screen_of(direction: Point) -> vec2<f32> {{
    return vec2<f32>(across_of(direction) / screen_scale, up_of(direction) / screen_scale);
}}
"""

