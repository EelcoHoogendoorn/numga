"""Initial conditions, diagnostics, and entry points run three-dimensional gluon collisions,
coupled quark-gluon scattering, and three-quark colour-neutral evolution on a cubical torus.

`gluon_collision_setup` builds two separated, divergence-free gluon pulses aimed head-on along `x`,
one in `rg_plane` moving along `+x` and one in `gb_plane` moving along `-x`, with zero initial `rb`
energy. `quark_gluon_setup` builds a moving red quark and its charge-conjugated antiquark meeting a
propagating `rg` gluon pulse, solving Gauss's law at the initial time. Running this module writes
animations and a three-panel verification chart to `plots/`, and passing `--cinema` renders
higher-resolution MP4 and GIF animations.
"""

from __future__ import annotations

import sys

import jax
import jax.numpy as jnp
import numpy as np

from examples.standard_model.qcd_dynamics import core
from numga import stack
from numga.sparse import Sparse
from numga.topology import Cubical

# Shared animation cadence (40 ms / 25 fps, forward-only).
frame_duration_ms = 40
n_animation_colours = 256

# Simulation 1: Head-on 3D SU(3) gluon-gluon collision against linear Maxwell control.
collision_box_length = 12.0
collision_coupling = 2.1
collision_amplitude = 4.8
collision_offset_x = 2.25
collision_longitudinal_radius = 1.45
collision_transverse_radius = 2.75
scaling_couplings = np.array([0.15, 0.30])

n_collision_grid_local = 16
n_collision_frames_local = 36
collision_dt_local = 0.040
n_collision_substeps_local = 5

n_collision_grid_metal = 16
n_collision_frames_metal = 80
collision_dt_metal = 0.030
n_collision_substeps_metal = 3

n_collision_grid_cinema = 32
n_collision_frames_cinema = 110
collision_dt_cinema = 0.017
n_collision_substeps_cinema = 4

# Simulation 2: Coupled 3D SU(3) Yang-Mills and continuous real three-colour quark wavefield scattering.
scatter_box_length = 12.0
scatter_coupling = 2.15
scatter_quark_mass = 0.80
scatter_quark_wavenumber = 1.70
scatter_quark_amplitude = 1.40
scatter_quark_offset_x = 2.05
scatter_quark_radius = 1.40
scatter_gluon_amplitude = 10.2
scatter_gluon_offset_z = 2.15
scatter_gluon_transverse_radius = 2.70
scatter_gluon_longitudinal_radius = 1.38

n_scatter_grid_local = 16
n_scatter_frames_local = 38
scatter_dt_local = 0.032
n_scatter_substeps_local = 6
n_gauss_iterations_local = 140

n_scatter_grid_metal = 16
n_scatter_frames_metal = 80
scatter_dt_metal = 0.024
n_scatter_substeps_metal = 4
n_gauss_iterations_metal = 180

n_scatter_grid_cinema = 32
n_scatter_frames_cinema = 110
scatter_dt_cinema = 0.015
n_scatter_substeps_cinema = 4
n_gauss_iterations_cinema = 220

local_panel_size = (220, 220)
cinema_mp4_panel_size = (478, 480)
cinema_gif_panel_size = (300, 300)


# --- math -----------------------------------------------------------------------------
def central_difference(topology: Cubical, axis: int, spacing: float) -> Sparse:
    """Skew-adjoint centered-difference `Sparse` operator along `axis` averaging forward and backward
    edge differences of `topology.d[0]` at every vertex."""
    d0 = topology.d[0]                                                        # Scalar+[E <- V]
    edge_steps = np.rint(d0(topology.coordinates[:, axis])).astype(int) % topology.shape[axis]   # [E]
    select_axis = topology.reading(np.flatnonzero(edge_steps), 1)             # Scalar+[V <- E]
    return (topology.incidence[1, 0].mean(axis=0).adjugate() * select_axis.adjugate()) * (select_axis * d0) / spacing


def compact_bump(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    grid_z: np.ndarray,
    center: tuple[float, float, float],
    radii: tuple[float, float, float],
) -> np.ndarray:
    """A smooth compactly supported cubic ellipsoid bump inside unit normalized radius keeps
    separated packets strictly non-overlapping at initial time."""
    squared_radius = (
        ((grid_x - center[0]) / radii[0]) ** 2
        + ((grid_y - center[1]) / radii[1]) ** 2
        + ((grid_z - center[2]) / radii[2]) ** 2
    )
    return np.where(squared_radius < 1.0, (1.0 - squared_radius) ** 3, 0.0)


def gluon_collision_setup(
    n_grid: int,
    box_length: float,
    coupling: float,
    strength: float,
) -> tuple[core.GluonPlane, core.ColorRotor, core.GluonPlane, Cubical, float]:
    """Two separated, divergence-free three-dimensional gluon pulses aimed head-on along `x` in
    `rg_plane` (`+x`) and `gb_plane` (`-x`) form `(initial_potential, initial_links,
    initial_electric, topology, spacing)`."""
    topology = Cubical.torus((n_grid, n_grid, n_grid))
    V, E, F, C = topology.n_elements
    spacing = box_length / n_grid
    grid_x, grid_y, grid_z = ((topology.coordinates - 0.5 * n_grid + 0.5) * spacing).T   # [V], [V], [V]
    central_x = central_difference(topology, 0, spacing)                      # Scalar+[V <- V]

    # Orthogonal y/z polarizations maximize the commutator between rg and gb right at collision center.
    radii = (collision_longitudinal_radius, collision_transverse_radius, collision_transverse_radius)
    stream_rg = strength * grid_z * compact_bump(grid_x, grid_y, grid_z, (-collision_offset_x, 0.0, 0.0), radii)
    stream_gb = -strength * grid_y * compact_bump(grid_x, grid_y, grid_z, (collision_offset_x, 0.0, 0.0), radii)

    # Transverse face-boundary circulation in the yz-plane (`[2*V:3*V]`) keeps discrete divergence zero for A and E.
    potential_rg_edges = topology.d[1].adjugate()(np.concatenate((np.zeros(2 * V), stream_rg))) / spacing
    potential_gb_edges = topology.d[1].adjugate()(np.concatenate((np.zeros(2 * V), stream_gb))) / spacing
    initial_potential = (core.rg_plane * potential_rg_edges + core.gb_plane * potential_gb_edges).field()   # Bivector+[E]

    # Unidirectional electric fields launch the rg pulse along +x and the gb pulse along -x.
    electric_rg_edges = np.concatenate((
        np.zeros(V), central_x(potential_rg_edges[V:2 * V]), central_x(potential_rg_edges[2 * V:]),
    ))
    electric_gb_edges = np.concatenate((
        np.zeros(V), central_x(potential_gb_edges[V:2 * V]), central_x(potential_gb_edges[2 * V:]),
    ))
    initial_electric = (core.rg_plane * electric_rg_edges - core.gb_plane * electric_gb_edges).field()   # Bivector+[E]
    initial_links = core.link_exponential(initial_potential, jnp.float64(0.5 * coupling * spacing))   # Even+[E]
    # Every field is handed over at its full type, as a loop that steps it carries it.
    return (
        initial_potential.batch().retyped(core.GluonPlane).field(), initial_links.batch().retyped(core.ColorRotor).field(),
        initial_electric.batch().retyped(core.GluonPlane).field(), topology, spacing,
    )


def quark_packet(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    grid_z: np.ndarray,
    center_x: float,
    radius: float,
    wavenumber: float,
    mass: float,
) -> tuple[core.Quark, core.Quark]:
    """A localized red quark packet `(quark, quark_momentum)` turns in the `ru` colour-phase plane
    with group velocity `wavenumber / frequency`."""
    frequency = np.sqrt(wavenumber ** 2 + mass ** 2)
    group_velocity = wavenumber / frequency
    squared_radius = ((grid_x - center_x) ** 2 + grid_y ** 2 + grid_z ** 2) / (radius ** 2)
    envelope = np.where(squared_radius < 1.0, (1.0 - squared_radius) ** 3, 0.0)
    envelope_slope = np.where(
        squared_radius < 1.0, -6.0 * ((1.0 - squared_radius) ** 2) * (grid_x - center_x) / (radius ** 2), 0.0,
    )
    phase = wavenumber * (grid_x - center_x)
    # A rotor in ru turns real Ruby quark into its u phase partner; phase_plane supplies the quarter turn.
    phase_rotor = (core.mv.ru * (-phase / 2.0)).exp()                         # [V] Even+
    phased_quark = phase_rotor >> core.colour_directions[0]                   # [V] Antivector-
    quadrature_quark = core.phase_plane.commutator(phased_quark)              # [V] Antivector-
    quark = envelope * phased_quark                                           # [V] Antivector-
    quark_momentum = (
        (-group_velocity * envelope_slope) * phased_quark + (frequency * envelope) * quadrature_quark
    )                                                                         # [V] Antivector-
    return quark.field(), quark_momentum.field()


def quark_gluon_setup(
    n_grid: int,
    box_length: float,
    coupling: float,
    mass: float,
    wavenumber: float,
    quark_strength: float,
    gluon_strength: float,
    n_gauss_iterations: int,
) -> tuple[core.ColorRotor, core.GluonPlane, core.Quark, core.Quark, Cubical, float]:
    """A moving red quark and its charge-conjugated antiquark aimed toward an `x`-polarized `rg`
    gluon pulse give `(initial_links, initial_electric, initial_quark, initial_quark_momentum,
    topology, spacing)` satisfying Gauss's law at every vertex."""
    topology = Cubical.torus((n_grid, n_grid, n_grid))
    V, E, F, C = topology.n_elements
    spacing = box_length / n_grid
    grid_x, grid_y, grid_z = ((topology.coordinates - 0.5 * n_grid + 0.5) * spacing).T   # [V], [V], [V]
    central_z = central_difference(topology, 2, spacing)                      # Scalar+[V <- V]

    # Neutral Ruby quark (+x) and charge-conjugated Anti-Ruby antiquark (-x) ensure exact zero net colour on the box.
    forward_quark, forward_momentum = quark_packet(
        grid_x, grid_y, grid_z, -scatter_quark_offset_x, scatter_quark_radius, wavenumber, mass,
    )                                                                         # Antivector-[V], Antivector-[V]
    antiquark_seed, antiquark_seed_momentum = quark_packet(
        grid_x, grid_y, grid_z, +scatter_quark_offset_x, scatter_quark_radius, -wavenumber, mass,
    )                                                                         # Antivector-[V], Antivector-[V]
    antiquark = core.charge_conjugation >> antiquark_seed                     # Antivector-[V]
    antiquark_momentum = core.charge_conjugation >> antiquark_seed_momentum   # Antivector-[V]
    initial_quark = quark_strength * (forward_quark + antiquark)              # Antivector-[V]
    initial_quark_momentum = quark_strength * (forward_momentum + antiquark_momentum)   # Antivector-[V]

    # Unidirectional -z rg-gluon packet polarized along x (`xy`-faces `[:V]`) meeting the quarks at the origin.
    gluon_radii = (scatter_gluon_transverse_radius, scatter_gluon_transverse_radius, scatter_gluon_longitudinal_radius)
    gluon_stream = gluon_strength * grid_y * compact_bump(
        grid_x, grid_y, grid_z, (0.0, 0.0, scatter_gluon_offset_z), gluon_radii,
    )
    gluon_potential_edges = topology.d[1].adjugate()(np.concatenate((gluon_stream, np.zeros(2 * V)))) / spacing
    gluon_potential = (core.rg_plane * gluon_potential_edges).field()         # Bivector+[E]
    gluon_electric_edges = np.concatenate((
        central_z(gluon_potential_edges[:V]), central_z(gluon_potential_edges[V:2 * V]), np.zeros(V),
    ))
    gluon_electric = (-core.rg_plane * gluon_electric_edges).field()          # Bivector+[E]

    initial_links = core.link_exponential(gluon_potential, jnp.float64(0.5 * coupling * spacing))  # Even+[E]
    initial_charge = core.su3_charge_map(initial_quark_momentum & initial_quark)   # Bivector+[V]
    solve_gauss = core.compiled_covariant_gauss_solver(topology, spacing, n_gauss_iterations)
    static_electric = solve_gauss(initial_links, coupling * initial_charge)   # Bivector+[E]
    initial_electric = static_electric + gluon_electric                       # Bivector+[E]
    # Every field is handed over at its full type, as a loop that steps it carries it.
    return (
        initial_links.batch().retyped(core.ColorRotor).field(), initial_electric.batch().retyped(core.GluonPlane).field(),
        initial_quark.batch().retyped(core.Quark).field(), initial_quark_momentum.batch().retyped(core.Quark).field(),
        topology, spacing,
    )


# Three quarks at rest in one place, a red, a green and a blue one, and the gluon pulse that crosses them.
baryon_quark_radius = 2.2
baryon_quark_amplitude = 1.0
# Heavy enough that the lump has not spread by the time the pulse has crossed it.
baryon_quark_mass = 2.5
n_baryon_frames = 40
gauge_seed = 3


def three_quark_setup(
    n_grid: int, box_length: float, coupling: float, mass: float, gluon_strength: float,
) -> tuple[core.ColorRotor, core.GluonPlane, core.Quark, core.Quark, Cubical, float]:
    """Three quarks at rest in one lump at the middle of the box, one red, one green, and one blue,
    paired with an incoming `rg` gluon pulse give `(links, electric, quarks, quark_momenta,
    topology, spacing)`. The three quarks carry no net colour charge, so the initial electric field
    belongs entirely to the gluon pulse."""
    topology = Cubical.torus((n_grid, n_grid, n_grid))
    V, E, F, C = topology.n_elements
    spacing = box_length / n_grid
    grid_x, grid_y, grid_z = ((topology.coordinates - 0.5 * n_grid + 0.5) * spacing).T   # [V], [V], [V]
    central_z = central_difference(topology, 2, spacing)                      # Scalar+[V <- V]

    envelope = baryon_quark_amplitude * compact_bump(grid_x, grid_y, grid_z, (0.0, 0.0, 0.0), (baryon_quark_radius,) * 3)
    # A quark at rest turns between its colour and that colour's phase partner at the rate of its mass.
    quarks = (envelope * core.colour_directions[:, None]).field()               # [3] Antivector-[V]
    quark_momenta = (mass * envelope * core.phase_plane.commutator(core.colour_directions)[:, None]).field()   # [3] Antivector-[V]

    gluon_radii = (scatter_gluon_transverse_radius, scatter_gluon_transverse_radius, scatter_gluon_longitudinal_radius)
    gluon_stream = gluon_strength * grid_y * compact_bump(
        grid_x, grid_y, grid_z, (0.0, 0.0, scatter_gluon_offset_z), gluon_radii,
    )
    gluon_potential_edges = topology.d[1].adjugate()(np.concatenate((gluon_stream, np.zeros(2 * V)))) / spacing
    gluon_potential = (core.rg_plane * gluon_potential_edges).field()         # Bivector+[E]
    electric_edges = np.concatenate((
        central_z(gluon_potential_edges[:V]), central_z(gluon_potential_edges[V:2 * V]), np.zeros(V),
    ))
    electric = (-core.rg_plane * electric_edges).field()                      # Bivector+[E]
    links = core.link_exponential(gluon_potential, jnp.float64(0.5 * coupling * spacing))   # Even+[E]
    return (
        links.batch().retyped(core.ColorRotor).field(), electric.batch().retyped(core.GluonPlane).field(),
        quarks.batch().retyped(core.Quark).field(), quark_momenta.batch().retyped(core.Quark).field(), topology, spacing,
    )


def site_turns(topology: Cubical) -> core.ColorRotor:
    """Each vertex receives an independent random colour rotor generated in the eight gluon planes."""
    V, E, F, C = topology.n_elements
    angles = np.random.default_rng(gauge_seed).normal(size=(len(core.gluons), V))   # [8, V]
    return (core.gluons[:, None] * angles).sum(axis=0).exp(n=8).retyped(core.ColorRotor).field()


def collision_diagnostics(
    maxwell_states: list[tuple[core.GluonPlane, core.GluonPlane]],
    yang_mills_states: list[tuple[core.ColorRotor, core.GluonPlane]],
    coupling: float,
    topology: Cubical,
    spacing: float,
) -> tuple[core.Scalar, core.Scalar, core.Scalar, core.Scalar]:
    """Evaluating each recorded pair of collision states returns the radiated `rb` energy for the
    self-interacting and non-interacting fields, total gluon energy, and Gauss-law residual per
    frame."""
    read_maxwell = core.compiled_maxwell_observables(topology, spacing)
    read_yang_mills = core.compiled_yang_mills_observables(topology, spacing)
    coupling_scalar = jnp.float64(coupling)
    rows = []
    for (potential, maxwell_electric), (links, yang_mills_electric) in zip(maxwell_states, yang_mills_states):
        _, _, maxwell_rb = read_maxwell(potential, maxwell_electric)
        _, yang_mills_energy, yang_mills_rb, gauss_residual = read_yang_mills(links, yang_mills_electric, coupling_scalar)
        rows.append((yang_mills_rb, maxwell_rb, yang_mills_energy, gauss_residual))
    return tuple(stack(column) for column in zip(*rows))


def weak_coupling_scaling_peaks(
    initial_potential: core.GluonPlane,
    initial_electric: core.GluonPlane,
    couplings: np.ndarray,
    topology: Cubical,
    spacing: float,
    step_dt: float,
    n_substeps: int,
    n_frames: int,
) -> core.Scalar:
    """Peak generated `rb` gluon energy across weak `couplings` exhibits the leading quadratic
    coupling scaling of the non-abelian commutator."""
    read_yang_mills = core.compiled_yang_mills_observables(topology, spacing)
    peaks = []
    for coupling in couplings:
        coupling_float = float(coupling)
        coupling_scalar = jnp.float64(coupling_float)
        initial_links = core.link_exponential(initial_potential, jnp.float64(0.5 * coupling_float * spacing))  # Even+[E]
        _, _, rb_trace, _ = map(stack, zip(*(
            read_yang_mills(links, electric, coupling_scalar)
            for links, electric in core.yang_mills_evolution(
                initial_links, initial_electric, coupling_float, topology, spacing, step_dt, n_substeps, n_frames,
            )
        )))                                                                   # [n_frames] Scalar+
        peaks.append(rb_trace.max())
    return stack(peaks)


def coupled_diagnostics(
    states: list[tuple[core.ColorRotor, core.GluonPlane, core.Quark, core.Quark]],
    coupling: float,
    mass: float,
    topology: Cubical,
    spacing: float,
) -> tuple[core.Scalar, core.Scalar, core.Scalar, core.Scalar, core.Scalar, core.Scalar]:
    """Evaluating each recorded scattering state returns the per-frame red, green, and blue quark
    colour shares, Gauss-law residual, total energy, and quark energy."""
    read_observables = core.compiled_coupled_observables(topology, spacing, mass)
    coupling_scalar = jnp.float64(coupling)
    rows = []
    for links, electric, quark, quark_momentum in states:
        _, _, colour_shares, gauss_residual, total_energy, matter_energy = read_observables(
            links, electric, quark, quark_momentum, coupling_scalar,
        )
        rows.append((
            colour_shares[0], colour_shares[1], colour_shares[2],
            gauss_residual, total_energy, matter_energy,
        ))
    return tuple(stack(column) for column in zip(*rows))


# --- plumbing -------------------------------------------------------------------------
def run_all(cinema: bool) -> None:
    """This function runs the gluon-collision and quark-scattering simulations with weak-coupling
    scaling checks, writing animations, optional `960x480` H.264 MP4s, and a verification chart to
    `plots/`."""
    from examples.standard_model.qcd_dynamics import render
    from examples.util.animation import save_animation, save_figure

    use_jax_gpu = jax.default_backend() == "gpu"
    gif_panel = cinema_gif_panel_size if cinema else local_panel_size
    mp4_width = 2 * cinema_mp4_panel_size[0] + render.panel_gap
    mp4_height = cinema_mp4_panel_size[1]

    # 1. Simulation 1: Non-Abelian SU(3) gluon-gluon collision against Maxwell control.
    if cinema and use_jax_gpu:
        n_collision_grid, n_collision_frames, collision_dt, n_collision_substeps = (
            n_collision_grid_cinema, n_collision_frames_cinema, collision_dt_cinema, n_collision_substeps_cinema,
        )
    elif cinema:
        n_collision_grid, n_collision_frames, collision_dt, n_collision_substeps = (
            n_collision_grid_metal, n_collision_frames_metal, collision_dt_metal, n_collision_substeps_metal,
        )
    else:
        n_collision_grid, n_collision_frames, collision_dt, n_collision_substeps = (
            n_collision_grid_local, n_collision_frames_local, collision_dt_local, n_collision_substeps_local,
        )
    initial_potential, initial_collision_links, initial_collision_electric, collision_topology, collision_spacing = gluon_collision_setup(
        n_collision_grid, collision_box_length, collision_coupling, collision_amplitude,
    )
    maxwell_states = list(core.maxwell_evolution(
        initial_potential, initial_collision_electric, collision_topology, collision_spacing,
        collision_dt, n_collision_substeps, n_collision_frames,
    ))
    yang_mills_states = list(core.yang_mills_evolution(
        initial_collision_links, initial_collision_electric, collision_coupling,
        collision_topology, collision_spacing, collision_dt, n_collision_substeps, n_collision_frames,
    ))
    yang_mills_rb, maxwell_rb, collision_energy, collision_gauss = collision_diagnostics(
        maxwell_states, yang_mills_states, collision_coupling, collision_topology, collision_spacing,
    )                                                                         # [n_collision_frames] Scalar+, [n_collision_frames] Scalar+, [n_collision_frames] Scalar+, [n_collision_frames] Scalar+
    collision_times = np.arange(n_collision_frames) * (collision_dt * n_collision_substeps)
    scaling_peaks = weak_coupling_scaling_peaks(
        initial_potential, initial_collision_electric, scaling_couplings, collision_topology, collision_spacing,
        collision_dt, n_collision_substeps, n_collision_frames,
    )                                                                         # [2] Scalar+
    paired_collision = list(zip(maxwell_states, yang_mills_states))
    if cinema:
        render.save_mp4(
            render.gluon_collision_frames(
                collision_coupling, collision_topology, collision_box_length, paired_collision,
                panel_size=cinema_mp4_panel_size,
            ),
            "qcd_gluon_collision", mp4_width, mp4_height, fps=25, crf=16,
        )
    save_animation(
        render.gluon_collision_frames(
            collision_coupling, collision_topology, collision_box_length, paired_collision,
            panel_size=gif_panel,
        ),
        "qcd_gluon_collision", duration_ms=frame_duration_ms, colors=n_animation_colours,
    )
    save_figure(render.looks_figure(
        collision_coupling, collision_topology, collision_box_length, paired_collision[0],
        paired_collision[n_collision_frames // 3], gif_panel,
    ), "qcd_gluon_looks")

    # 2. Simulation 2: Coupled 3D SU(3) Yang-Mills and continuous real three-colour quark scattering.
    if cinema and use_jax_gpu:
        n_scatter_grid, n_scatter_frames, scatter_dt, n_scatter_substeps, n_gauss = (
            n_scatter_grid_cinema, n_scatter_frames_cinema, scatter_dt_cinema, n_scatter_substeps_cinema, n_gauss_iterations_cinema,
        )
    elif cinema:
        n_scatter_grid, n_scatter_frames, scatter_dt, n_scatter_substeps, n_gauss = (
            n_scatter_grid_metal, n_scatter_frames_metal, scatter_dt_metal, n_scatter_substeps_metal, n_gauss_iterations_metal,
        )
    else:
        n_scatter_grid, n_scatter_frames, scatter_dt, n_scatter_substeps, n_gauss = (
            n_scatter_grid_local, n_scatter_frames_local, scatter_dt_local, n_scatter_substeps_local, n_gauss_iterations_local,
        )
    initial_scatter_links, initial_scatter_electric, initial_quark, initial_quark_momentum, scatter_topology, scatter_spacing = quark_gluon_setup(
        n_scatter_grid, scatter_box_length, scatter_coupling, scatter_quark_mass, scatter_quark_wavenumber,
        scatter_quark_amplitude, scatter_gluon_amplitude, n_gauss,
    )
    coupled_states = list(core.coupled_qcd_evolution(
        initial_scatter_links, initial_scatter_electric, initial_quark, initial_quark_momentum,
        scatter_coupling, scatter_quark_mass, scatter_topology, scatter_spacing, scatter_dt, n_scatter_substeps, n_scatter_frames,
    ))
    ruby_share, emerald_share, sapphire_share, coupled_gauss, coupled_total_energy, coupled_matter_energy = coupled_diagnostics(
        coupled_states, scatter_coupling, scatter_quark_mass, scatter_topology, scatter_spacing,
    )                                                                         # [n_scatter_frames] Scalar+, [n_scatter_frames] Scalar+, [n_scatter_frames] Scalar+, [n_scatter_frames] Scalar+, [n_scatter_frames] Scalar+, [n_scatter_frames] Scalar+
    scatter_times = np.arange(n_scatter_frames) * (scatter_dt * n_scatter_substeps)
    if cinema:
        render.save_mp4(
            render.quark_gluon_scattering_frames(
                scatter_coupling, scatter_quark_mass, scatter_topology, scatter_box_length, coupled_states,
                panel_size=cinema_mp4_panel_size,
            ),
            "qcd_quark_gluon_scattering", mp4_width, mp4_height, fps=25, crf=16,
        )
    save_animation(
        render.quark_gluon_scattering_frames(
            scatter_coupling, scatter_quark_mass, scatter_topology, scatter_box_length, coupled_states,
            panel_size=gif_panel,
        ),
        "qcd_quark_gluon_scattering", duration_ms=frame_duration_ms, colors=n_animation_colours,
    )

    # 3. Three-panel physics verification chart and quantitative summary.
    save_figure(
        render.physics_tests_figure(
            collision_times, yang_mills_rb, maxwell_rb, collision_energy, scaling_couplings, scaling_peaks,
            scatter_times, ruby_share, emerald_share, coupled_matter_energy, collision_gauss, coupled_gauss,
            coupled_total_energy,
        ),
        "qcd_dynamics_physics_tests",
    )
    render.log_physics_summary(
        yang_mills_rb, maxwell_rb, collision_energy, scaling_couplings, scaling_peaks,
        ruby_share, emerald_share, sapphire_share, coupled_matter_energy, collision_gauss, coupled_gauss,
        coupled_total_energy,
    )

    # checks
    assert yang_mills_rb[0] < 1e-24
    assert maxwell_rb.max() < 1e-24
    assert yang_mills_rb.max() > 0.02 * collision_energy[0]
    assert (scaling_peaks[1] / scaling_peaks[0] - 4.0).abs() < 0.45
    assert collision_gauss.max() < 1e-11
    assert ((collision_energy - collision_energy[0]).abs() / collision_energy[0]).max() < 3e-3
    assert ruby_share[0] > 0.999
    assert emerald_share[0] < 1e-12
    assert emerald_share.max() > 0.18
    assert sapphire_share.max() < 1e-24
    assert coupled_gauss.max() < 1e-11
    assert ((coupled_total_energy - coupled_total_energy[0]).abs() / coupled_total_energy[0]).max() < 3e-3


def main() -> None:
    """This entry point runs the three-dimensional QCD dynamics suite locally or in `--cinema` GPU
    mode."""
    run_all(cinema="--cinema" in sys.argv[1:])


if __name__ == "__main__":
    main()
