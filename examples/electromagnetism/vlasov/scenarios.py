"""Three scenes of Vlasov and magnetized plasma kinetics in `x+ y+ t- u0 v0`: full four-dimensional charged-particle
orbits under Souriau's twisted symplectic bivector, electrostatic two-stream cat's-eye vortices in `(x, u)` phase
space, and magnetized diocotron ring vortices in a circular conducting trap in `(x, y)`."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.electromagnetism.vlasov import core
from examples.util import shapes
from numga import stack
from numga.sparse import Sparse
from numga.topology import Simplicial

mv = core.mv

# Common particle charge and smooth animation cadence (25 frames per second).
charge = -1.0
frame_duration_ms = 40

# Scene 1: 4D twisted symplectic phase loop in a harmonic electric well and graded magnetic field.
well_stiffness = 0.35
base_magnetic, magnetic_gradient = 2.4, 0.35
n_loop = 48
orbit_dt, orbit_n_frames, orbit_stride, orbit_fixed_point = 0.025, 100, 4, 6

# Scene 2: Electrostatic two-stream instability and vortex coalescence in `(x, u)`.
two_stream_period, u_max = 8 * np.pi, 4.4
n_x, n_u = 96, 72
beam_speed, beam_spread = 1.55, 0.45
mode_two_amp, mode_one_amp = 0.08, 0.04
two_stream_dt, two_stream_stride, two_stream_frames = 0.04, 10, 110
two_stream_upwind = 0.28

# Scene 3: Magnetized diocotron electron ring in a grounded circular Penning trap in `(x, y)`.
trap_radius, n_trap_divisions = 1.0, 36
trap_magnetic = 1.0 * mv.xy                                                   # [] Magnetic+
ring_radius, ring_width, ring_peak = 0.50, 0.075, 8.0
ring_mode_four, ring_mode_two = 0.08, 0.03
diocotron_dt, diocotron_stride, diocotron_frames = 0.015, 8, 100
diocotron_upwind = 0.22


def graded_trap_field(state: core.Point) -> tuple[core.Field, core.Magnetic]:
    """Radial harmonic electric trap and linearly graded axial magnetic field (`[...] Field+`, `[...] Magnetic+`)."""
    x_pos, y_pos = mv.x & state, mv.y & state                                 # [...] Scalar+, [...] Scalar+
    # Electric field `E = -grad(phi)` for `phi = 0.5 * well_stiffness * (x^2 + y^2)`.
    electric = -well_stiffness * (x_pos * mv.xt + y_pos * mv.yt)              # [...] ElectricXY+
    magnetic = base_magnetic * (1 + magnetic_gradient * y_pos) * mv.xy        # [...] Magnetic+
    return electric + magnetic, magnetic


def graded_vector_potential(state: core.Point) -> core.PhaseSlope:
    """Magnetic vector potential covector (`[...] PhaseSlope+`) whose exterior derivative is the graded magnetic field."""
    y_pos = mv.y & state                                                      # [...] Scalar+
    return -base_magnetic * (y_pos + 0.5 * magnetic_gradient * y_pos ** 2) * mv.x


def initial_phase_loop(n_points: int) -> tuple[Simplicial, core.Point]:
    """Closed ring of `n_points` four-dimensional phase states spanning both position and momentum."""
    loop = Simplicial.loops([n_points])
    angles = np.linspace(0.0, 2 * np.pi, n_points, endpoint=False)
    x_pts = 1.15 + 0.24 * np.cos(angles)
    y_pts = -0.35 + 0.24 * np.sin(angles)
    u_pts = -0.25 - 0.30 * np.sin(angles)
    v_pts = 0.95 + 0.30 * np.cos(angles)
    points = (
        core.time
        + mv.scalar(x_pts[:, None]) * core.east
        + mv.scalar(y_pts[:, None]) * core.north
        + mv.scalar(u_pts[:, None]) * core.u_axis
        + mv.scalar(v_pts[:, None]) * core.v_axis
    )                                                                         # [n_points] Point-
    return loop, points


def orbit_scene(
    n_points: int,
    n_frames: int,
    stride: int,
) -> tuple[Simplicial, list[core.Point], core.Scalar, core.Scalar, core.Scalar]:
    """Records the four-dimensional phase loop together with its twisted, canonical, and magnetic loop circulations."""
    loop, initial = initial_phase_loop(n_points)
    states = list(
        core.orbit_trajectory(initial, graded_trap_field, charge, orbit_dt, n_frames, stride, orbit_fixed_point)
    )
    twisted = stack([core.loop_symplectic_area(loop, s, graded_vector_potential, charge) for s in states])
    zero_potential = lambda p: 0 * mv.x + 0 * (mv.x & p) * mv.x
    canonical = stack([core.loop_symplectic_area(loop, s, zero_potential, charge) for s in states])
    magnetic_share = twisted - canonical
    return loop, states, twisted, canonical, magnetic_share


def phase_strip(
    n_along: int,
    n_across: int,
    period: float,
    u_limit: float,
) -> tuple[Simplicial, Simplicial, Sparse, Sparse, core.Point, Simplicial, Simplicial, Sparse, core.Point, Sparse, Sparse]:
    """Periodic `(x, u)` phase-space strip and matching 1D periodic spatial loop with open-seam rendering maps."""
    closed_xu = Simplicial.loops([n_along]).product(Simplicial.chains([n_across]))
    opened_xu = Simplicial.chains([n_along + 1]).product(Simplicial.chains([n_across]))
    V = closed_xu.n_elements[0]
    V_open = opened_xu.n_elements[0]
    closing_xu = opened_xu.reading(np.arange(V), 0)                           # Scalar+[V <- V_open]
    opening_xu = closed_xu.reading(np.arange(V_open) % V, 0)                  # Scalar+[V_open <- V]
    xs, us = np.meshgrid(
        np.arange(n_along + 1) / n_along * period,
        np.linspace(-u_limit, u_limit, n_across),
        indexing="ij",
    )
    vertices_xu = (
        core.time
        + mv.scalar(xs.reshape(-1, 1)) * core.east
        + mv.scalar(us.reshape(-1, 1)) * core.u_axis
    ).field()                                                                 # Point-[V_open]

    loop_x = Simplicial.loops([n_along])
    opened_x = Simplicial.chains([n_along + 1])
    opening_x = loop_x.reading(np.arange(n_along + 1) % n_along, 0)           # Scalar+[V_x_open <- V_x]
    vertices_x = (
        core.time + mv.scalar((np.arange(n_along + 1) / n_along * period)[:, None]) * core.east
    ).field()                                                                 # Point-[V_x_open]
    # Lift 1D spatial scalars onto `(x, u)` columns; its adjugate sums over `u` back to 1D `x`.
    lift_x = loop_x.reading(np.repeat(np.arange(n_along), n_across), 0)       # Scalar+[V <- V_x]
    integrate_u = lift_x.adjugate()                                           # Scalar+[V_x <- V]
    return (
        closed_xu, opened_xu, closing_xu, opening_xu, vertices_xu,
        loop_x, opened_x, opening_x, vertices_x, integrate_u, lift_x,
    )


def two_stream_initial(x_coords: core.Scalar, u_coords: core.Scalar, period: float) -> core.Scalar:
    """Two counter-streaming warm electron beams perturbed by second and first spatial harmonics (`Scalar+[V]`)."""
    norm = 1.0 / (2 * np.sqrt(2 * np.pi) * beam_spread)
    beams = norm * (
        (-((u_coords - beam_speed) ** 2) / (2 * beam_spread ** 2)).exp()
        + (-((u_coords + beam_speed) ** 2) / (2 * beam_spread ** 2)).exp()
    )                                                                         # Scalar+[V]
    k_two = 4 * np.pi / period
    k_one = 2 * np.pi / period
    ripple = 1 + mode_two_amp * (x_coords * k_two).cos() + mode_one_amp * (x_coords * k_one).cos()   # Scalar+[V]
    return beams * ripple


def two_stream_scene(
    n_along: int,
    n_across: int,
    n_frames: int,
    stride: int,
) -> tuple[Simplicial, core.Point, Sparse, core.PhaseOperators, Iterator[tuple[core.Scalar, core.Scalar, core.ElectricX]]]:
    """Setup and frame generator for the electrostatic two-stream instability and vortex merger."""
    (
        closed_xu, opened_xu, closing_xu, opening_xu, vertices_xu,
        loop_x, opened_x, opening_x, vertices_x, integrate_u, lift_x,
    ) = phase_strip(n_along, n_across, two_stream_period, u_max)
    ops = core.two_stream_operators(
        closed_xu, opened_xu, closing_xu, opening_xu, vertices_xu,
        loop_x, opened_x, opening_x, vertices_x, integrate_u, lift_x,
    )
    x_coords = closing_xu * (mv.x & vertices_xu)                              # Scalar+[V]
    initial = two_stream_initial(x_coords, ops.u_coords, two_stream_period)   # Scalar+[V]
    states = core.two_stream_evolution(ops, initial, charge, two_stream_upwind, two_stream_dt, n_frames, stride)
    return opened_xu, vertices_xu, opening_xu, ops, states


def penning_trap(n_divisions: int) -> tuple[Simplicial, core.Point]:
    """Triangulated circular conducting trap in `(x, y)` at unit `t` weight."""
    topology, coords = shapes.concentric_disk(np.array([trap_radius]), n_divisions)
    vertices = (
        core.time
        + mv.scalar(coords[:, 0:1]) * core.east
        + mv.scalar(coords[:, 1:2]) * core.north
    ).field()                                                                 # Point-[V]
    return topology, vertices


def diocotron_initial(vertices: core.Point) -> core.Scalar:
    """Hollow electron ring inside the circular trap seeded with four-fold and two-fold azimuthal ripples."""
    x_pos, y_pos = mv.x & vertices, mv.y & vertices                           # Scalar+[V], Scalar+[V]
    radii = (x_pos ** 2 + y_pos ** 2).square_root()                           # Scalar+[V]
    # Second and fourth azimuthal harmonics from scalar products of the unit spatial turn without taking an angle.
    unit_turn = (x_pos * mv.x + y_pos * mv.y) / (radii + 1e-12)               # XYSlope+[V]
    even_turn = unit_turn * mv.x                                              # Even+[V]
    turn_two = even_turn ** 2                                                 # Even+[V]
    cos_two = even_turn.scalar_product(even_turn)                             # Scalar+[V]
    cos_four = turn_two.scalar_product(turn_two)                              # Scalar+[V]
    radial = (-((radii - ring_radius) ** 2) / (2 * ring_width ** 2)).exp()    # Scalar+[V]
    return ring_peak * radial * (1 + ring_mode_four * cos_four + ring_mode_two * cos_two)


def diocotron_scene(
    n_divisions: int,
    n_frames: int,
    stride: int,
) -> tuple[Simplicial, core.Point, core.TrapOperators, Iterator[tuple[core.Scalar, core.Scalar, core.ElectricXY]]]:
    """Setup and frame generator for the magnetized diocotron electron-ring instability."""
    topology, vertices = penning_trap(n_divisions)
    ops = core.trap_operators(topology, vertices)
    initial = diocotron_initial(vertices)                                     # Scalar+[V]
    states = core.diocotron_evolution(ops, initial, trap_magnetic, charge, diocotron_upwind, diocotron_dt, n_frames, stride)
    return topology, vertices, ops, states


def main() -> None:
    from examples.electromagnetism.vlasov import render
    from examples.util.animation import save_animation, save_figure

    # 1. Full 4D twisted symplectic phase loop and area conservation.
    loop, orbit_states, twisted, canonical, magnetic_share = orbit_scene(n_loop, orbit_n_frames, orbit_stride)
    save_animation(render.animate_orbits(loop, orbit_states), "vlasov_orbits", frame_duration_ms)
    orbit_times = np.arange(orbit_n_frames) * orbit_stride * orbit_dt
    save_figure(render.draw_symplectic_area(orbit_times, twisted, canonical, magnetic_share), "vlasov_symplectic_area")

    # 2. Electrostatic two-stream instability and vortex merger in `(x, u)`.
    opened_xu, vertices_xu, opening_xu, xu_ops, xu_stream = two_stream_scene(n_x, n_u, two_stream_frames, two_stream_stride)
    xu_states = list(xu_stream)
    xu_peak = (1 + mode_two_amp + mode_one_amp) / (2 * np.sqrt(2 * np.pi) * beam_spread)
    save_animation(
        render.animate_two_stream(opened_xu, vertices_xu, opening_xu, two_stream_period, u_max, xu_peak, xu_states),
        "vlasov_two_stream",
        frame_duration_ms,
        colors=64,
    )
    xu_times = np.arange(two_stream_frames) * two_stream_stride * two_stream_dt
    masses, kinetics, electrics = map(
        stack, zip(*(core.two_stream_energies(xu_ops, d, e) for d, _, e in xu_states))
    )
    save_figure(render.draw_two_stream_energy(xu_times, kinetics, electrics), "vlasov_two_stream_energy")

    # 3. Magnetized diocotron instability in a circular conducting trap in `(x, y)`.
    trap_topo, trap_verts, trap_ops, trap_stream = diocotron_scene(n_trap_divisions, diocotron_frames, diocotron_stride)
    trap_states = list(trap_stream)
    trap_peak = ring_peak * (1 + ring_mode_four + ring_mode_two)
    save_animation(
        render.animate_diocotron(trap_topo, trap_verts, trap_radius, trap_peak, trap_states),
        "vlasov_diocotron",
        frame_duration_ms,
        colors=64,
    )
    trap_charges, trap_el_energies = map(
        stack, zip(*(core.trap_energies(trap_ops, d, e) for d, _, e in trap_states))
    )

    # checks
    # Twisted symplectic map is skew-adjoint, and Poincaré-Cartan exterior square matches `phase_velocity`.
    probe = orbit_states[0].batch()[0]
    probe_field, probe_magnetic = graded_trap_field(probe)
    symp_map = core.twisted_symplectic(probe_magnetic, charge)
    assert np.allclose((symp_map + symp_map.adjugate()).kernel, 0.0, atol=1e-12)
    pc_flow = core.poincare_cartan_flow(probe, probe_field, charge)
    expected_flow = core.time + core.phase_velocity(probe, probe_field, probe_magnetic, charge)
    assert np.allclose((pc_flow - expected_flow).kernel, 0.0, atol=1e-12)
    # Twisted symplectic loop area stays conserved while canonical and magnetic shares exchange.
    assert ((twisted - twisted[0]).abs() < 5e-3).all()
    assert (canonical.max() - canonical.min()) > 0.05
    # Two-stream conserves total particle count and grows substantial electrostatic field energy.
    assert ((masses - masses[0]).abs() / masses[0] < 1e-10).all()
    assert electrics.max() > 5.0 * electrics[0]
    # Diocotron conserves total charge in the circular trap.
    assert ((trap_charges - trap_charges[0]).abs() / trap_charges[0] < 1e-4).all()
    assert trap_el_energies.isfinite().all()


if __name__ == "__main__":
    main()
