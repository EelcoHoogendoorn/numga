"""Typed discrete derivatives, viscous channel flow and independence of edge directions."""

import matplotlib.pyplot as plt
import numpy as np

from numga import dim
from examples.fluids.dec_stokes import core, render, scenarios


def flow(topology, vertices, inlet, outlet):
    operators = core.Operators(topology, vertices)
    prescribed = scenarios.boundary_flux(topology, vertices, inlet, outlet)
    boundary_circulation = operators.dual_patches * core.mv.scalar(0.0, unit=1 / dim.time)
    result = core.stokes_flow(operators, scenarios.viscosity, prescribed, topology.exterior[1], boundary_circulation)
    return operators, prescribed, result


def test_incidence_is_topological_and_hodges_supply_geometry_and_duality():
    topology, vertices, *_ = scenarios.channel(8)
    V, E, F = topology.n_elements
    operators = core.Operators(topology, vertices)
    for derivative in (operators.d0, operators.d1):
        assert derivative.gatype == core.ga.gatype((core.Scalar, core.Scalar)).derive.unit(dim.none)
        np.testing.assert_array_equal(np.unique(derivative.cells.kernel), [-1, 1])
    assert operators.d0_vorticity.gatype == core.ga.gatype((core.Bivector, core.Bivector)).derive.unit(dim.none)
    assert not np.any(operators.d1(operators.d0).cells.kernel)

    # Scaling and stretching geometry leave every oriented boundary sum unchanged.
    scale = 1.7
    scaled = core.Operators(topology, scale * vertices)
    stretch = core.mv.x.dual() * (1.2 * core.mv.x & core.Point) + core.mv.y.dual() * (0.85 * core.mv.y & core.Point)
    stretched = core.Operators(topology, stretch(vertices))
    for changed in (scaled, stretched):
        np.testing.assert_array_equal(changed.d0.cells.kernel, operators.d0.cells.kernel)
        np.testing.assert_array_equal(changed.d1.cells.kernel, operators.d1.cells.kernel)
    np.testing.assert_allclose(scaled.star0.cells.kernel, scale**2 * operators.star0.cells.kernel, atol=1e-11)
    np.testing.assert_allclose(scaled.star1.cells.kernel, operators.star1.cells.kernel, atol=1e-11)
    np.testing.assert_allclose(scaled.star2.cells.kernel, operators.star2.cells.kernel / scale**2, atol=1e-11)
    np.testing.assert_allclose(stretched.areas.kernel, 1.2 * 0.85 * operators.areas.kernel, atol=1e-11)
    assert np.max(np.abs(stretched.edge_ratios.kernel - operators.edge_ratios.kernel)) > 0.01

    # Circumcentres are equidistant from each triangle's corners; dual weights are length ratios.
    corners = topology.incidence[2, 0] * vertices
    radii_squared = (corners - operators.circumcentres).norm_squared()
    np.testing.assert_allclose((radii_squared - radii_squared[0]).kernel, 0, atol=1e-11)
    ratio = operators.dual_edges.norm() / operators.edges.norm()
    np.testing.assert_allclose(operators.edge_ratios.kernel, ratio.kernel, atol=1e-11)
    assert np.all(operators.edge_ratios.kernel > 0)

    # Constant flow reads positive circulation along the displayed dual direction.
    gradient = core.mv.y - 0.3 * core.mv.x
    potential = gradient & vertices
    circulation = -gradient.dual() & operators.dual_edges
    np.testing.assert_allclose(operators.star1(operators.d0(potential)).kernel,
                               circulation.kernel, atol=1e-11)

    for hodge, expected_unit in (
        (operators.star0, dim.length**2),
        (operators.star1, dim.none),
        (operators.star2, dim.length**-2),
    ):
        assert hodge.gatype == core.ga.gatype((core.Patch, core.Scalar)).derive.unit(expected_unit)
    assert operators.curl.gatype == core.ga.gatype((core.Bivector, core.Scalar)).derive.unit(dim.length**-2)

    vertex_values = core.mv.scalar(np.cos(np.arange(V))[:, None]).field()
    vertex_vorticity = (core.mv.xy * np.cos(np.arange(V))).field()
    edge_values = core.mv.scalar(np.sin(np.arange(E))[:, None]).field()
    dual_edges = operators.star1(edge_values)
    np.testing.assert_allclose(operators.star0.solve(operators.star0(vertex_values)).kernel,
                               vertex_values.kernel, atol=1e-11)
    np.testing.assert_allclose(operators.inverse_star0(operators.star0(vertex_values)).kernel,
                               vertex_vorticity.kernel, atol=1e-11)
    np.testing.assert_allclose(operators.star1.solve(dual_edges).kernel, edge_values.kernel, atol=1e-11)

    # The incidence's adjugate and the Hodge map's adjugate read the same dissipation from all three sides.
    vertex_work = (vertex_vorticity & operators.d0_vorticity.adjugate()(dual_edges)).sites.sum()
    dual_edge_work = (operators.d0_vorticity(vertex_vorticity) & dual_edges).sites.sum()
    primal_edge_work = (operators.star1.adjugate()(operators.d0_vorticity(vertex_vorticity)) & edge_values).sites.sum()
    np.testing.assert_allclose(vertex_work.kernel, dual_edge_work.kernel, atol=1e-11)
    np.testing.assert_allclose(dual_edge_work.kernel, primal_edge_work.kernel, atol=1e-11)

    # Reflecting the vertices transforms the vorticity bivector by the reflection and leaves the viscous map unchanged.
    mirror = core.mv.y
    mirrored = core.Operators(topology, mirror >> vertices)
    np.testing.assert_allclose(mirrored.curl(edge_values).kernel,
                               (mirror >> operators.curl(edge_values)).kernel, atol=1e-11)
    viscous = operators.star1.adjugate()(operators.d0_vorticity(operators.curl))
    mirrored_viscous = mirrored.star1.adjugate()(mirrored.d0_vorticity(mirrored.curl))
    np.testing.assert_allclose(mirrored_viscous.cells.kernel, viscous.cells.kernel, atol=1e-11)


def test_straight_channel_converges_to_poiseuille_velocity_pressure_and_vorticity():
    errors = []
    for n_divisions in (8, 16):
        topology, vertices, inlet, outlet, _ = scenarios.plain_channel(n_divisions)
        operators, _, (flux, pressure, vorticity, velocity) = flow(topology, vertices, inlet, outlet)
        assert flux.gatype.unit == dim.length**2 / dim.time
        assert pressure.gatype.unit == dim.mass / (dim.length * dim.time**2)
        assert vorticity.gatype.unit == dim.time**-1
        assert velocity.gatype.unit == dim.length / dim.time
        ordinate = core.mv.y & operators.face_centres
        exact_velocity = core.mv.x.dual() * (1.5 * scenarios.mean_speed) * (1 - 4 * ordinate.squared() / scenarios.height.squared())
        exact_pressure = -12 * scenarios.viscosity * scenarios.mean_speed * (core.mv.x & operators.circumcentres) / scenarios.height.squared()
        exact_pressure -= (exact_pressure * operators.areas).sites.sum() / operators.areas.sites.sum()
        exact_vorticity = core.mv.xy * (12 * scenarios.mean_speed * (core.mv.y & vertices) / scenarios.height.squared())

        velocity_error = (((velocity - exact_velocity).norm_squared() * operators.areas).sites.sum()
                          / operators.areas.sites.sum()).square_root()
        pressure_error = (((pressure - exact_pressure).squared() * operators.areas).sites.sum()
                          / operators.areas.sites.sum()).square_root()
        vorticity_error = (((vorticity - exact_vorticity).norm_squared() * operators.dual_areas).sites.sum()
                           / operators.dual_areas.sites.sum()).square_root()
        errors.append([velocity_error.to_array(), pressure_error.to_array(), vorticity_error.to_array()])

    coarse, fine = np.array(errors)
    assert np.all(fine < 0.75 * coarse)
    assert np.all(fine < [0.05, 0.08, 0.04])


def test_obstacle_flow_balances_every_face_and_preserves_boundary_flux():
    topology, vertices, inlet, outlet, walls = scenarios.channel(12)
    V, E, F = topology.n_elements
    operators, prescribed, (flux, pressure, vorticity, velocity) = flow(topology, vertices, inlet, outlet)
    np.testing.assert_allclose((topology.d[1] * flux).kernel, 0, atol=1e-10)
    on_boundary = topology.reading(topology.exterior[1], 1)
    on_walls = topology.reading(walls, 1)
    np.testing.assert_allclose((on_boundary * flux).kernel, (on_boundary * prescribed).kernel, atol=1e-11)
    np.testing.assert_allclose((on_walls * flux).kernel, 0, atol=1e-11)

    # Summing oriented face boundaries cancels every interior edge and reads the net throughflow.
    one = core.mv.scalar(np.ones((F, 1))).field()
    boundary = topology.d[1].adjugate() * one
    outgoing = boundary * flux
    on_inlet = topology.reading(inlet, 1)
    on_outlet = topology.reading(outlet, 1)
    throughflow = (scenarios.height * scenarios.mean_speed).to_array()
    np.testing.assert_allclose((on_inlet * outgoing).sites.sum().to_array(), -throughflow, atol=1e-11)
    np.testing.assert_allclose((on_outlet * outgoing).sites.sum().to_array(), throughflow, atol=1e-11)

    abscissa = (core.mv.x & operators.face_centres).to_array()
    pressure_values = pressure.to_array()
    assert pressure_values[abscissa < 0.5].mean() > pressure_values[abscissa > float(scenarios.length.to_array()) - 0.5].mean()
    assert (vorticity.norm_squared() * operators.dual_areas).sites.sum().to_array() > 0
    assert np.isfinite(velocity.kernel).all()


def test_reversing_edges_changes_readings_and_preserves_physical_flow():
    topology, vertices, inlet, outlet, _ = scenarios.channel(12)
    V, E, F = topology.n_elements
    _, _, result = flow(topology, vertices, inlet, outlet)
    reversed_topology = core.Topology(V, topology.elements[2].copy())
    reversed_edges = np.arange(E) % 3 == 0
    reversed_topology.elements[1][reversed_edges] = reversed_topology.elements[1][reversed_edges, ::-1]
    reversed_topology.boundary_indices[0][reversed_edges] = reversed_topology.boundary_indices[0][reversed_edges, ::-1]
    reversed_topology.orientation[1][...] *= np.where(reversed_edges[reversed_topology.boundary_indices[1]], -1, 1)
    _, _, changed = flow(reversed_topology, vertices, inlet, outlet)

    signs = core.mv.scalar(np.where(reversed_edges, -1, 1)[:, None]).field()
    np.testing.assert_allclose(changed[0].kernel, (result[0] * signs).kernel, atol=1e-10)
    for before, after in zip(result[1:], changed[1:]):
        np.testing.assert_allclose(after.kernel, before.kernel, atol=1e-9)


def test_render_draws_triangulation_complex_fields_and_flow():
    topology, vertices, inlet, outlet, _ = scenarios.channel(8)
    operators, _, (flux, pressure, vorticity, velocity) = flow(topology, vertices, inlet, outlet)
    streamfunction = (topology.d[0] * core.Scalar).lstsq(flux)
    for fig in (
        render.draw_triangulation(topology, vertices),
        render.draw_complex(topology, vertices, operators.circumcentres, operators.dual_edges),
        render.draw_fields(topology, vertices, pressure, vorticity, streamfunction),
        render.draw_flow(topology, vertices, pressure, velocity),
    ):
        plt.close(fig)
