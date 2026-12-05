"""`numga.render.volumes`: a field filling a torus or a three-sphere, seen by an eye inside it."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from numga import Algebra, NumpyContext
from numga.render import volumes
from numga.topology import Simplicial

pytest.importorskip("wgpu")

shape = (48, 64)
# A web of no strength draws nothing.
unseen = volumes.Web(strength=0.0)


def test_a_torus_shows_its_field_once_and_dimmer_the_farther():
    sites = (8, 8, 8)
    look = volumes.Look(volumes.blade_inks, exposure=1.0, opacity=2.0, shading=0.0)
    middle = volumes.mv.vector([4.0, 4.0, 4.0]).dual()                          # [] Point-
    # An eye a good half period from what it looks at, its rays reaching one period.
    view = volumes.looking(middle, 4.5, azimuth=0.0, elevation=0.0, half_angle=0.5, reach=8.0, shape=shape)
    empty = volumes.torus(np.zeros(sites + (3,)), np.full(3, 8.0), look, view, unseen, np.full(3, 8.0))
    assert np.all(empty == empty[0, 0])
    # A red lump at the place the eye looks at shows there, and nowhere beside it however wide the picture.
    readings = np.zeros(sites + (3,))
    readings[4, 4, 4, 0] = -1.0
    ahead = volumes.torus(readings, np.full(3, 8.0), look, view, unseen, np.full(3, 8.0))
    assert ahead[24, 32, 0] > 120 and ahead[24, 32, 1] < 40
    wide = volumes.torus(readings, np.full(3, 8.0), look, view._replace(half_angle=1.2), unseen, np.full(3, 8.0))
    lit = wide[..., 0] > 60
    assert lit[24, 32] and not lit[:, :12].any() and not lit[:, -12:].any()
    # The same lump farther along the rays' reach is dimmer.
    nearer = volumes.looking(middle, 2.0, azimuth=0.0, elevation=0.0, half_angle=0.5, reach=8.0, shape=shape)
    farther = volumes.looking(middle, 6.5, azimuth=0.0, elevation=0.0, half_angle=0.5, reach=8.0, shape=shape)
    seen = [volumes.torus(readings, np.full(3, 8.0), look, each, unseen, np.full(3, 8.0))[24, 32, 0] for each in (nearer, farther)]
    assert seen[0] > seen[1] + 40


def test_a_sphere_shows_the_vertex_its_eye_faces():
    ga = Algebra("x+y+z+w+")
    mv = NumpyContext(ga).multivector
    # The sixteen tetrahedra between one end of each of the four axes.
    coordinates = np.concatenate([-np.eye(4), np.eye(4)])
    corners = np.array([[axis + 4 * end for axis, end in enumerate(ends)] for ends in product((0, 1), repeat=4)])
    points = mv.vector(coordinates).dual().field()                             # Point-[V]
    cells = volumes.cells(Simplicial(8, corners), points)
    # An eye between the vertices, facing the vertex on `x`.
    tilt = (mv.xw * 0.11).exp() * (mv.yz * 0.07).exp() * (mv.zw * 0.05).exp()   # [] Rotor+
    eye, toward, across, up = tilt >> mv.vector(np.eye(4)[[3, 0, 1, 2]]).dual()
    look = volumes.Look(volumes.blade_inks, exposure=1.0, opacity=3.0, shading=0.0)
    circles = volumes.six_hundred_cell(mv.vector(np.eye(4)).dual())             # [n_circles, 2] Point-
    assert circles.shape == (72, 2)
    view = volumes.View(eye, toward, across, up, half_angle=0.6, reach=np.pi, shape=shape)
    empty = volumes.sphere(cells, np.zeros((8, 3)), look, view, unseen, circles)
    assert np.all(empty == empty[0, 0])
    readings = np.zeros((8, 3))
    readings[4, 2] = 1.0
    image = volumes.sphere(cells, readings, look, view, unseen, circles)
    assert image[24, 32, 2] > 150 and image[24, 32, 0] < 40


def test_a_web_draws_lines_where_the_space_is_empty():
    look = volumes.Look(volumes.blade_inks, exposure=1.0)
    web = volumes.Web(width=2.0, strength=1.0)
    middle = volumes.mv.vector([4.0, 4.0, 4.0]).dual()                          # [] Point-
    view = volumes.looking(middle, 3.3, azimuth=0.3, elevation=0.2, half_angle=0.6, reach=20.0, shape=shape)
    grid = volumes.torus(np.zeros((8, 8, 8, 3)), np.full(3, 8.0), look, view, web, np.full(3, 4.0))
    empty = volumes.torus(np.zeros((8, 8, 8, 3)), np.full(3, 8.0), look, view, unseen, np.full(3, 4.0))
    assert (grid.astype(int) - empty).max() > 40 and np.any(np.all(grid == empty, axis=-1))
    np.testing.assert_allclose(volumes.grid_spacing((64, 32, 14), np.array([64.0, 32.0, 14.0]), reach=80.0), [16, 16, 2])
    # A line a hair's breadth before the eye is drawn as any other: nothing near the eye is cut away.
    close = volumes.looking(middle, 0.02, azimuth=0.0, elevation=0.0, half_angle=0.6, reach=20.0, shape=shape)
    crossing = volumes.torus(np.zeros((8, 8, 8, 3)), np.full(3, 8.0), look, close, web, np.full(3, 4.0))
    assert crossing[24, 32].astype(int).sum() > empty[24, 32].astype(int).sum() + 100


def test_a_picture_gathers_its_light_by_its_own_function_and_through_a_fisheye():
    # A function of the picture's own: wherever the relief is above a level, a flat colour hides all behind it.
    level_set = volumes.Gathering("""
    var<uniform> level: f32;
    var<uniform> paint: vec3<f32>;

    fn gathered(light: Light, reading: vec4<f32>, height: f32, surface: vec3<f32>, stretch: f32, depth: f32) -> Light {
        if (height < level) { return light; }
        return Light(light.colour + light.passing * paint, 0.0);
    }
    """, {}, {})
    readings = np.zeros((8, 8, 8, 1))
    relief = np.zeros((8, 8, 8))
    relief[4, 4, 4] = 1.0
    middle = volumes.mv.vector([4.0, 4.0, 4.0]).dual()                          # [] Point-
    values = dict(level=np.float32(0.5), paint=np.array([0.0, 1.0, 0.0]), background=np.zeros(3))
    for fisheye in (False, True):
        view = volumes.looking(middle, 3.5, azimuth=0.0, elevation=0.0, half_angle=0.5, reach=8.0, shape=shape)
        image = volumes.trace_torus(readings, relief, np.full(3, 8.0), view._replace(fisheye=fisheye), unseen,
                                    np.full(3, 8.0), level_set, values)
        assert tuple(image[24, 32]) == (0, 255, 0) and tuple(image[0, 0]) == (0, 0, 0)
