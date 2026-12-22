# WebGPU shaders and rendering

This document is the reference for GPU scene rendering (`numga.render`) and custom WebGPU shaders (`numga.wgsl`, requiring the optional extra `numga[wgpu]`). Cameras read geometric objects directly in their own algebra, and algebraic expressions compile straight into WGSL shaders, so 2D panels, 3D scenes and custom GPU kernels run without unpacking coordinates in Python.

## Cameras and algebraic readings

Values pass into `numga.render` in their own algebra, at their own grade and orientation. A `Camera` declares the reading planes (`across`, `up`, `toward`) and affine weight (`weight`, `unit`) that read each scene element through the regressive product `&` with the extrinsic factor placed first:

```text
(across & point) / ((weight & point) + unit)
```

Callers specify `weight` explicitly because the metric signature alone does not distinguish the projective weight plane `w` from a null extensive quantity such as entropy. Because `&` requires no metric, the same shaders draw projective points (`weight=mv.w, unit=0.0`), vector offsets (`weight=0 * mv.x, unit=1.0`), spin bivectors (`across=mv.yz, up=mv.zx`), or states with null thermodynamic directions (`x+ y+ w0 i0 h0`). Elements pass in directly without conversion to points or coordinate extraction.

## 2D marks and compositing

2D rendering separates into mark constructors and a single `composited` pass. Marks (`quadrics`, `simplices`, `contours`) take algebraic geometry, a `Camera` and visual styling and return GPU `Draw` passes, while `flow.layer` returns a straight-RGBA `[rows, columns, 4]` overlay directly. `composited` accepts both `Draw` passes and straight-RGBA arrays in order, rasterizing passes at subpixel resolution into a final straight-RGBA `[rows, columns, 4]` image.

On implicit quadrics, `quadrics.regions` accepts `[n, bounds]` (intersecting `bounds` bounding quadrics per region), whereas `quadrics.curves` accepts `[n]` (one quadric per curve):

```python
import numpy as np

from numga import NumpyContext
from numga.algebras import PGA2D
from numga.render import Camera, composited, quadrics, simplices
from numga.topology import Simplicial

mv = NumpyContext(PGA2D).multivector
Point = PGA2D.gatype.antivector()                                        # Antivector-

blue, copper, slate = np.array([
    [0.15, 0.48, 0.78], [0.78, 0.32, 0.16], [0.24, 0.30, 0.38],
])
camera = Camera(
    across=mv.x, up=mv.y, toward=0 * mv.x, weight=mv.w, unit=0.0,
    middle=np.zeros(2), half=np.array([1.3, 1.0]), pixels=240,
)
ellipse = 0.7 * mv.x * (mv.x & Point) + 1.6 * mv.y * (mv.y & Point) - mv.w * (mv.w & Point)  # [] Plane+ <- Point-
turns = (mv.xy * np.linspace(0, np.pi, 5, endpoint=False)).exp()         # [5] Motor+
pentagon = turns >> mv.point([0.92, 0.0])                                # [5] Point-

rgba = composited([
    quadrics.regions(ellipse[None, None], blue[None], camera, opacity=0.20),
    quadrics.curves(ellipse[None], 2.0, blue[None], camera),
    simplices.strokes(pentagon, Simplicial.loops([5]), copper, 2.2, camera),
    simplices.markers(pentagon, slate, 4.0, camera),
])
print(rgba.shape)
```

```text
(185, 240, 4)
```

<p align="center"><img src="../plots/rendering_2d.png" alt="A translucent blue implicit ellipse and its anti-aliased boundary curve behind a five-sided copper polygon with dark vertex markers" width="240" /></p>

| Mark helper | Output & what it draws |
| --- | --- |
| `quadrics.regions` | `Draw` pass filling `[n, bounds]` intersections where every bounding quadric satisfies `quadric(point) & point < 0` |
| `quadrics.curves`, `quadrics.flats` | `Draw` pass stroking `[n]` zero contours anti-aliased to uniform pixel width via screen-space derivatives `fwidth` |
| `simplices.strokes`, `simplices.markers` | `Draw` passes for polygonal curves and edges over a `Topology`, or vertex markers directly from points |
| `contours.picture` | `Draw` pass for shaded scalar fields and level lines across a `Simplicial` topology ([Topologies](topology.md)) |
| `flow.layer` | straight-RGBA `[rows, columns, 4]` overlay of feathered streaks along directed or symmetric fields |

In Matplotlib figures (`examples/util/panels.py`), `panel(ax, mv.x, mv.y, mv.w)` and `offset_panel(ax, ...)` size a `Camera` to an `Axes`, and `overlay` pins the composited image onto whole canvas pixels without resampling.

## 3D scenes

In `PGA3D`, 3D scenes combine analytic quadric ray tracing with rasterized surfaces and curves under one `Scene` compositor:

| Component | Role |
| --- | --- |
| `solids` (`ball`, `ellipsoid`, `rods`, `boxes`, `plates`, `polyhedra`) | ray-traces intersections of quadrics and oriented half-spaces analytically per subpixel |
| `meshes.samples`, `simplices.tubes` | rasterizes triangulated surfaces and 3D curves into per-sample colour and depth buffers |
| `Scene` | caches fixed static surface samples on the GPU across frames and composites static and per-frame moving elements in depth order |

Constructing `Scene(view, background, parts, meshes, inks, translucent)` fixes the view, background colour, and static solids, surfaces, surface inks (`Ink`) and translucent solids, caching static `meshes` on the GPU on the first frame. Each subsequent `scene.draw(parts, inks, translucent, meshes)` returns `uint8` RGB `[rows, columns, 3]`, while `scene.frame(...)` returns RGBA and depth; both rasterize only per-frame moving surfaces and trace all static and moving elements together:

```python
import numpy as np

from numga.render import meshes, solids
from numga.render.scene import Scene
from numga.topology import Simplicial

copper, slate, sand = np.array([
    [0.78, 0.32, 0.16], [0.24, 0.30, 0.38], [0.86, 0.78, 0.64],
])
sm = solids.mv
n_major, n_minor = 32, 16
torus = Simplicial.torus((n_major, n_minor))
major = (sm.xy * np.linspace(0, np.pi, n_major, endpoint=False)).exp()   # [n_major] Motor+
minor = (sm.xz * np.linspace(0, np.pi, n_minor, endpoint=False)).exp()   # [n_minor] Motor+
ring = (sm.xw * 0.35).exp() >> (minor >> sm.point([0.24, 0, 0]))         # [n_minor] Point-
surface_points = (major[:, None] >> ring).reshape(-1)                    # [n_major * n_minor] Point-

ends = sm.point([[0, -0.55, -0.48], [0, 0.55, 0.48]])                    # [2] Point-
rod = solids.rods(ends[0], ends[1], 0.055)[None]                         # [1, 3] Plane+ <- Point-
balls = solids.ball(ends, 0.14)[:, None]                                 # [2, 1] Plane+ <- Point-

view = solids.view([surface_points, ends], reach=0.18, elevation=0.5, azimuth=0.55, margin=0.10, pixels=260)
surface = meshes.samples(surface_points, torus.elements[2], sand,
                         meshes.smooth(surface_points, torus), view, np.zeros(1), meshes.plain, gloss=0.28)
scene = Scene(view, np.ones(3), [(rod, slate), (balls, copper)], [(surface, 1.0)], inks=[], translucent=[])
rgb = scene.draw([], [], [], [])
print(rgb.shape)
```

```text
(198, 260, 3)
```

<p align="center"><img src="../plots/rendering_3d.png" alt="A smooth triangulated torus swept by PGA3D motors with a ray-traced slate rod capped by copper spheres threaded through its hole" width="260" /></p>

`meshes.smooth` sums the joined tangent planes (`a & b & c`) of incident triangles around each vertex so lighting operates directly on intrinsic tangent planes paired against the camera's screen frame. Analytic quadrics and triangulated surfaces therefore share identical key-lamp, sky-ground fill, headlight and specular shading.

## Custom WGSL shaders

`Shader(source, algebra, types, constants)` compiles WGSL written in the numga dialect once against an `Algebra`. Each `GAType` in `types` maps to a generated WGSL struct of `f32` blade coefficients, with grades and orientations checked at compile time under numga's rules ([Orientation in numga](orientation.md)):

```python
import numpy as np

from numga import NumpyContext
from numga.algebras import PGA2D
from numga.wgsl import Shader

mv = NumpyContext(PGA2D).multivector
Plane, Point = PGA2D.gatype.vector(), PGA2D.gatype.antivector()          # Vector+, Antivector-
Motor = PGA2D.gatype.rotor()                                             # Even+
Quadric = PGA2D.gatype((Plane, Point))                                   # Vector+ <- Antivector-

source = """
var<uniform> motor: Motor;
var<uniform> disk: Quadric;
var<storage, read> points: array<Point>;
var<storage, read_write> moved: array<Point>;
var<storage, read_write> values: array<f32>;

@compute @workgroup_size(64)
fn step(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&points)) { return; }
    let p = motor >> points[id.x];
    moved[id.x] = p;
    values[id.x] = disk(p) & p;
}
"""

shader = Shader(source, PGA2D, dict(Point=Point, Motor=Motor, Quadric=Quadric), {})
turn = (0.4 * mv.xy + 0.2 * mv.xw).exp()                                 # [] Motor+
unit_disk = mv.x * (mv.x & Point) + mv.y * (mv.y & Point) - mv.w * (mv.w & Point)  # [] Plane+ <- Point-
pts = mv.point([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]])                     # [3] Point-

out = shader((len(pts),), motor=turn, disk=unit_disk, points=pts)
print(out["moved"].shape, out["moved"].gatype.signature, out["values"].shape)
print(np.round(out["values"].ravel(), 3))
```

```text
(3,) intrinsic bivector (3, 1)
[-0.848  0.869  3.758]
```

Products (`*`, `^`, `&`, `|`, `>>`, `<<`), map calls (`disk(p)`), `~`, `.involute()`, `.dual()` and `.adjugate()` lower into exact WGSL polynomial functions. By contrast, `.inverse()`, `.norm()`, `.antinorm()` and `.exp()` emit division, square-root and trigonometric or hyperbolic helpers, inspectable via `shader.code`. Native WGSL scalar builtins also accept algebraic scalars as `f32`. Inside shaders, `.inverse()` requires an operand whose reverse product is a scalar, and `.exp()` requires an operand whose square is a scalar.

### Dispatch, precision and reuse

Calling `shader(shape, **values)` packs uniform and input storage buffers, allocates and zero-clears omitted `read_write` storage buffers to `shape`, dispatches each `@compute` entry point in sequence, and reads back omitted output arrays:

| Buffer / output kind | Precision & host return type |
| --- | --- |
| Device uniforms & storage | `float32` (`f32` blades on `GAType` structs) or native `i32`/`u32`; omitted `read_write` buffers zero-clear to `shape` |
| Non-scalar `GAType` outputs | `float64` `Extensor` batches of batch shape `shape` |
| Scalar & numeric vector outputs | NumPy arrays `shape + (n_components,)` (`float32` for `f32`/`Scalar`/float vectors, `int32`/`uint32` for integers; trailing axis of length `1` even for `f32`) |

For multi-frame simulations and interactive apps, `handle = shader.resident(name, value)` uploads a storage array once into a `Resident` GPU handle that subsequent calls bind by passing `name=handle` without copying through host memory. `numga.wgsl.page` bundles compiled WGSL and packed buffers into standalone browser `.html` applications such as [Kerr black-hole ray tracing](../examples/relativity/kerr/kerr_webgpu.html) and [gravitational waves](../examples/relativity/gravitational_waves/gravitational_waves_webgpu.html).
