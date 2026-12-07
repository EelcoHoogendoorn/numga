"""Scenarios for nonlinear coframe gravitational waves on the 600-cell three-sphere: a Hopf-modulated travelling
quadrupole generating nonlinear clock-rate waves, a standing quadrupole compared directly against linearized Regge
calculus and seen from inside through resonant crystals, contracting versus expanding closed-universe cosmologies,
and a local fixed-point midpoint convergence sweep.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import jax
import numpy as np

from examples.relativity.gravitational_waves import coframe, core, numerical, scenarios
from numga import stack
from numga.topology import Simplicial

mv = coframe.mv

# Continuum lowest quadrupole frequency `sqrt(8)` on the unit three-sphere.
quadrupole_frequency = float(np.sqrt(8.0))
quadrupole_period = 2 * np.pi / quadrupole_frequency
eighth = (mv.xy * (-np.pi / 8)).exp()                                           # [] Motor+
travelling_lags = np.array([0.0, np.pi / 2])                                    # [2]
standing_lags = np.zeros(1)                                                     # [1]

# Travelling modulated quadrupole parameters (2 full periods at 40 ms per frame).
n_quadrupole_frames = 75
quadrupole_swing = 0.10
quadrupole_modulation = 0.35
n_substeps_per_frame = 2
n_midpoint_passes = 8
quadrupole_duration_ms = 40
n_quadrupole_colours = 128

# Direct coframe-vs-Regge standing quadrupole comparison and interior crystal view parameters.
standing_swing = 0.12
n_comparison_periods = 3
n_inside_steps_per_period = 32
n_inside_substeps = 2
n_yoshida_passes = 6
n_settling_swings = 8
n_inside_frames = 75
crystal_step = 0.01

# Contracting vs expanding Einstein-dust closed-universe cosmology detuning around `Lambda = 1, dust = 2`.
cosmology_swing = 0.09
cosmology_detune = 0.22
n_cosmology_frames = 60
cosmology_duration_ms = 40
cosmology_span = 1.65

# Local fixed-point implicit midpoint convergence sweep pass counts and step count (one full period).
fp_pass_counts = np.array([1, 2, 3, 4, 5, 6, 8, 12])                            # [8]
fp_swing = 0.08
fp_modulation = 0.35
fp_n_steps = 60

n_circle_samples = 7


# --- math -----------------------------------------------------------------------------
def six_hundred_cell() -> coframe.SphereGeometry:
    """The 600-cell placed in `x+ y+ z+ w+ t-` by subalgebra inclusion from `scenarios.six_hundred_cell()`, with its
    tetrahedral simplex gradients and volumes."""
    cell_topology, cell_vertices_s3 = scenarios.six_hundred_cell()
    vertices = coframe.ctx.include_from_algebra(cell_vertices_s3.batch()).field()   # SpherePoint-[V]
    return coframe.sphere_geometry(cell_topology, vertices)


def fibre_samples(
    pick: Callable[[core.Point], np.ndarray],
    sphere_points_s3: core.Point,
    turn_s3: core.Motor,
) -> tuple[np.ndarray, coframe.SpherePoint, coframe.SpaceStep]:
    """Tetrahedron indices `[n_circle_samples, 1, V_sphere]`, fibre sample points `[n_circle_samples, 1] SpherePoint-[V_sphere]`,
    and base-sphere tangent steps `[1, 1, V_sphere] SpaceStep-` included from `core.ga`."""
    places_s3 = core.round_circles(sphere_points_s3, turn_s3, scenarios.n_guardrail_sides, n_circle_samples)
    tetrahedra = pick(places_s3)                                                # [n_circle_samples, 1, V_sphere]
    places = coframe.ctx.include_from_algebra(places_s3.batch()).field()        # [n_circle_samples, 1] SpherePoint-[V_sphere]
    directions = coframe.ctx.include_from_algebra(sphere_points_s3.batch())[None, None]   # [1, 1, V_sphere] SpaceStep-
    return tetrahedra, places, directions


def fibre_averages(
    geometry: coframe.SphereGeometry,
    tetrahedra: np.ndarray,
    places: coframe.SpherePoint,
    directions: coframe.SpaceStep,
    states: Iterator[coframe.CoframeState],
) -> Iterator[tuple[coframe.Scalar, coframe.Scalar]]:
    """Yields circle-averaged nonlinear fibre stretch and clock-rate shift `lapse - 1` on the base sphere."""
    for state in states:
        stretch, lapse_shift = coframe.fibre_observables(geometry, state, tetrahedra, places, directions)
        yield stretch.sum(axis=0)[0] / n_circle_samples, lapse_shift.sum(axis=0)[0] / n_circle_samples


def modulated_quadrupole_run(
    geometry: coframe.SphereGeometry,
    circling: coframe.SphereRate,
    advance: Callable,
    n_frames: int,
) -> tuple[float, Iterator[coframe.CoframeState]]:
    """Hopf-modulated travelling nonlinear quadrupole wave over two full wave periods on the stable closed sphere."""
    stretched = stack((mv.x, (eighth >> mv.x).cast(coframe.SpacePlane)))        # [2] SpacePlane+
    squeezed = stack((mv.y, (eighth >> mv.y).cast(coframe.SpacePlane)))         # [2] SpacePlane+
    initial = coframe.modulated_quadrupole_state(
        geometry, stretched, squeezed, travelling_lags, quadrupole_swing,
        quadrupole_modulation, circling, quadrupole_frequency,
    )
    dust = numerical.scalar_value(coframe.lapse_balance(
        geometry, initial, coframe.stable_cosmological, coframe.stable_wall, coframe.unit_sphere_ricci,
    ))
    frame_dt = 2 * quadrupole_period / n_frames
    step_dt = frame_dt / n_substeps_per_frame
    return dust, coframe.evolve(
        advance, initial, step_dt, n_frames,
        coframe.stable_cosmological, dust, coframe.stable_wall, coframe.unit_sphere_ricci,
    )


def standing_comparison_run(
    geometry: coframe.SphereGeometry,
    advance: Callable,
) -> tuple[np.ndarray, coframe.Scalar, core.Scalar, coframe.Scalar, coframe.Scalar, core.Scalar]:
    """Finite-amplitude standing quadrupole evolution in nonlinear coframe gravity beside linearized Regge calculus
    on the same 600-cell over `n_comparison_periods` periods."""
    stretched = stack((mv.x,))                                                  # [1] SpacePlane+
    squeezed = stack((mv.y,))                                                   # [1] SpacePlane+
    initial = coframe.quadrupole_state(
        geometry, stretched, squeezed, standing_lags, standing_swing, quadrupole_frequency,
    )
    dust = numerical.scalar_value(coframe.lapse_balance(
        geometry, initial, coframe.stable_cosmological, coframe.stable_wall, coframe.unit_sphere_ricci,
    ))
    n_steps = n_comparison_periods * n_inside_steps_per_period
    level_step = quadrupole_period / n_inside_steps_per_period
    step_dt = level_step / n_inside_substeps
    states = list(coframe.evolve(
        advance, initial, step_dt, n_steps + 1,
        coframe.stable_cosmological, dust, coframe.stable_wall, coframe.unit_sphere_ricci,
    ))
    times = np.arange(n_steps + 1) * level_step                                 # [n_steps + 1]

    # Proper quadrupole stretch `(l_x - l_y) / 2`, mean lapse shift, and proper scale-factor shift across `states`.
    x_step = mv.x.dual().cast(coframe.SpacetimeStep)                            # [] SpacetimeStep-
    y_step = mv.y.dual().cast(coframe.SpacetimeStep)                            # [] SpacetimeStep-
    stretch_list = []
    lapse_list = []
    scale_list = []
    for state in states:
        cf_v = coframe.coframe_map(state.coframe_steps.batch(), state.lapse.batch())
        metric_v = cf_v.adjugate()(cf_v.dual_inverse())
        lx = (metric_v(x_step) & x_step).square_root().mean(axis=0)             # [] Scalar+
        ly = (metric_v(y_step) & y_step).square_root().mean(axis=0)             # [] Scalar+
        stretch_list.append(0.5 * (lx - ly))
        lapse_list.append(state.lapse.batch().mean(axis=0) - 1)
        scale_list.append(((1 / 3) * coframe.state_volume(geometry, state).log()).exp() - 1)
    coframe_stretch = stack(stretch_list)                                       # [n_steps + 1] Scalar+
    lapse_shift = stack(lapse_list)                                             # [n_steps + 1] Scalar+
    scale_shift = stack(scale_list)                                             # [n_steps + 1] Scalar+

    # Linearized Regge calculus on the exact same 600-cell and initial standing squash amplitude.
    cell_topology, cell_vertices = scenarios.six_hundred_cell()
    stiffness, masses, onto_waves = core.gravitational_waves(cell_topology, cell_vertices)
    pattern = onto_waves(scenarios.squash(cell_topology, cell_vertices, stack((core.mv.x,)), stack((core.mv.y,)))[0])
    regge_sq = (pattern & stiffness(pattern)).sites.sum() / (pattern & masses(pattern)).sites.sum()   # [] Scalar+
    zero_rates = core.mv.scalar(np.zeros((cell_topology.n_elements[1], 1))).field()
    leapfrog = core.waves_stepped(stiffness, masses, onto_waves, standing_swing * pattern, zero_rates, level_step)
    regge_levels = [changes for _, (changes, _) in zip(range(n_steps + 1), leapfrog)]
    space = core.Space(cell_topology, cell_vertices)
    gradients = core.simplex_gradients(cell_topology, cell_vertices)
    tet_frames = core.frame(cell_topology.incidence[3, 0].mean(axis=0) * cell_vertices)
    rx, ry = core.mv.x.dual(), core.mv.y.dual()
    regge_list = []
    for changes in regge_levels:
        strain_v, _ = core.strain_field(cell_topology, space, gradients, tet_frames, changes)
        hx = (strain_v(rx) & rx).batch().mean(axis=0)                           # [] Scalar+
        hy = (strain_v(ry) & ry).batch().mean(axis=0)                           # [] Scalar+
        regge_list.append(0.25 * (hx - hy))
    regge_stretch = stack(regge_list)                                           # [n_steps + 1] Scalar+
    return times, coframe_stretch, regge_stretch, lapse_shift, scale_shift, regge_sq


def inside_run(
    geometry: coframe.SphereGeometry,
    advance: Callable,
) -> tuple[
    list[coframe.CoframeState],
    float,
    coframe.CoframeWaves,
    Simplicial,
    np.ndarray,
    np.ndarray,
    float,
    Iterator[tuple[coframe.SpherePoint, coframe.Scalar]],
]:
    """Radiation-balanced nonlinear standing quadrupole states, settled period, coframe wave table, and
    coframe-native resonant-crystal trajectory on the 600-cell."""
    lam, wall, ricci = coframe.stable_cosmological, coframe.stable_wall, coframe.unit_sphere_ricci
    unit_initial = coframe.quadrupole_state(
        geometry, stack((mv.x,)), stack((mv.y,)), standing_lags, standing_swing, quadrupole_frequency,
    )
    energy_density = -coframe.lapse_balance(geometry, unit_initial, lam, wall, ricci)
    initial = coframe.rescaled_state(unit_initial, coframe.equilibrium_scale(energy_density))
    dust = numerical.scalar_value(coframe.lapse_balance(geometry, initial, lam, wall, ricci))

    level_step = quadrupole_period / n_inside_steps_per_period
    step_dt = level_step / n_inside_substeps
    span = (n_settling_swings + 2) * quadrupole_period + np.pi
    n_levels = int(np.ceil(span / level_step)) + 2
    states = list(coframe.evolve(advance, initial, step_dt, n_levels, lam, dust, wall, ricci))
    waves = coframe.CoframeWaves(geometry, states, 0.0, level_step)

    # Locate the last two upward zero-crossings of quadrupole proper stretch to frame one exact settled period.
    x_step, y_step = coframe.space_steps[0], coframe.space_steps[1]             # [] SpaceStep-, [] SpaceStep-
    stretch_series = 0.5 * (
        waves.spatial_coframes(x_step).antinorm() - waves.spatial_coframes(y_step).antinorm()
    ).mean(axis=1)                                                              # [n_levels] Scalar+
    up_indices = np.flatnonzero((stretch_series[:-1] <= 0.0) & (stretch_series[1:] > 0.0))

    def crossing_time(index: int) -> float:
        low = numerical.scalar_value(stretch_series[index])
        high = numerical.scalar_value(stretch_series[index + 1])
        return index * level_step + level_step * (-low) / (high - low)

    loop_start = crossing_time(int(up_indices[-2]))
    loop_end = crossing_time(int(up_indices[-1]))
    nonlinear_period = loop_end - loop_start
    nonlinear_frequency = 2 * np.pi / nonlinear_period

    eye_times = loop_start + np.arange(n_inside_frames) * nonlinear_period / n_inside_frames
    min_lapse = numerical.scalar_value(waves.lapses.min())
    lookback = np.pi / min_lapse + level_step
    kept_step = nonlinear_period / n_inside_steps_per_period
    n_lookback_steps = int(np.ceil(lookback / kept_step))
    kept_times = loop_start + np.arange(-n_lookback_steps, n_inside_steps_per_period + 2) * kept_step

    bonds, atoms_s3 = scenarios.crystals(scenarios.crystal_places())
    atoms = coframe.ctx.include_from_algebra(atoms_s3.batch()).field()          # SpherePoint-[V_atoms]
    V_atoms, E_bonds, F_bonds, T_crystals = bonds.n_elements
    rest = coframe.round_steps(bonds, atoms).antinorm()                         # Scalar+[E_bonds]
    stiffnesses = nonlinear_frequency ** 2 / 2 * scenarios.tunings              # [3]
    dampings = scenarios.critical_share * np.sqrt(2 * stiffnesses)              # [3]
    n_bonds_each = E_bonds // len(scenarios.tunings)
    stiffness = mv.scalar(np.repeat(stiffnesses, n_bonds_each)[:, None]).field()   # Scalar+[E_bonds]
    damping = mv.scalar(np.repeat(dampings, n_bonds_each)[:, None]).field()        # Scalar+[E_bonds]
    at_rest = (coframe.space_steps[0] * mv.scalar(np.zeros((V_atoms, 1)))).field() # SpaceStep-[V_atoms]
    pick = numerical.sphere_picking(geometry.gradients)
    crystal_states = coframe.massive(
        geometry, waves, bonds, rest, stiffness, damping, atoms, at_rest, pick(atoms.batch()),
        0.0, crystal_step, kept_times,
    )
    return states, dust, waves, bonds, eye_times, kept_times, nonlinear_period, crystal_states


def cosmology_runs(
    geometry: coframe.SphereGeometry,
    tetrahedra: np.ndarray,
    places: coframe.SpherePoint,
    directions: coframe.SpaceStep,
    advance: Callable,
    n_frames: int,
) -> Iterator[tuple[coframe.Scalar, coframe.Scalar, coframe.Scalar, coframe.Scalar]]:
    """Yields paired contracting (`Lambda < 1`) and expanding (`Lambda > 1`) Einstein-dust closed-universe
    Hopf-fibre stretches and normalized spatial volumes over `cosmology_span`."""
    stretched = stack((mv.x, (eighth >> mv.x).cast(coframe.SpacePlane)))        # [2] SpacePlane+
    squeezed = stack((mv.y, (eighth >> mv.y).cast(coframe.SpacePlane)))         # [2] SpacePlane+
    initial = coframe.quadrupole_state(
        geometry, stretched, squeezed, travelling_lags, cosmology_swing, quadrupole_frequency,
    )
    frame_dt = cosmology_span / n_frames
    step_dt = frame_dt / n_substeps_per_frame
    # Detune Einstein's static dust universe (`Lambda = 1, dust = 2`) oppositely so both start on `H ~ 0` at rest.
    contracting = coframe.evolve(
        advance, initial, step_dt, n_frames,
        coframe.static_cosmological - cosmology_detune, coframe.static_dust + cosmology_detune,
        0.0, coframe.unit_sphere_ricci,
    )
    expanding = coframe.evolve(
        advance, initial, step_dt, n_frames,
        coframe.static_cosmological + cosmology_detune, coframe.static_dust - cosmology_detune,
        0.0, coframe.unit_sphere_ricci,
    )
    for left_state, right_state in zip(contracting, expanding):
        left_s, _ = coframe.fibre_observables(geometry, left_state, tetrahedra, places, directions)
        right_s, _ = coframe.fibre_observables(geometry, right_state, tetrahedra, places, directions)
        yield (
            left_s.sum(axis=0)[0] / n_circle_samples,
            coframe.state_volume(geometry, left_state),
            right_s.sum(axis=0)[0] / n_circle_samples,
            coframe.state_volume(geometry, right_state),
        )


def state_max_norm(state: coframe.CoframeState) -> coframe.Scalar:
    """Maximum pointwise magnitude `[] Scalar+` across all six canonical vertex fields of `state`."""
    norms = (
        state.coframe_steps.antinorm(),
        state.coframe_momentum.norm(),
        state.lapse.abs(),
        state.lapse_momentum.abs(),
        state.shift.antinorm(),
        state.shift_momentum.norm(),
    )
    return stack([norm.batch().max() for norm in norms]).max()


def max_state_difference(first: coframe.CoframeState, second: coframe.CoframeState) -> coframe.Scalar:
    """Maximum pointwise difference `[] Scalar+` across all six canonical vertex fields of two `CoframeState` values."""
    return state_max_norm(coframe.CoframeState(*(a - b for a, b in zip(first, second))))


def fixed_point_convergence(
    geometry: coframe.SphereGeometry,
    circling: coframe.SphereRate,
) -> tuple[np.ndarray, coframe.Scalar, coframe.Scalar, coframe.Scalar]:
    """Single-step time-reversibility errors `[8] Scalar+`, one-period Hamiltonian drifts `[8] Scalar+`, and
    characteristic wave energy `[] Scalar+` across `fp_pass_counts` on the spatially modulated quadrupole wave."""
    stretched = stack((mv.x, (eighth >> mv.x).cast(coframe.SpacePlane)))        # [2] SpacePlane+
    squeezed = stack((mv.y, (eighth >> mv.y).cast(coframe.SpacePlane)))         # [2] SpacePlane+
    initial = coframe.modulated_quadrupole_state(
        geometry, stretched, squeezed, travelling_lags, fp_swing, fp_modulation, circling, quadrupole_frequency,
    )
    lam, wall, ricci = coframe.stable_cosmological, coframe.stable_wall, coframe.unit_sphere_ricci
    dust_scalar = coframe.lapse_balance(geometry, initial, lam, wall, ricci)    # [] Scalar+
    dust = numerical.scalar_value(dust_scalar)
    # Characteristic wave energy equals the positive shift balanced by `-dust` integrated over the reference sphere.
    wave_energy = dust_scalar.abs() * geometry.tet_volumes.sum(axis=0)          # [] Scalar+
    step_dt = quadrupole_period / fp_n_steps

    reversibility_list = []
    drift_list = []
    for n_passes in fp_pass_counts:
        advance = coframe.midpoint_stepper(geometry, 1, int(n_passes))
        back = advance(advance(initial, step_dt, lam, dust, wall, ricci), -step_dt, lam, dust, wall, ricci)
        reversibility_list.append(max_state_difference(back, initial))

        states = list(coframe.evolve(advance, initial, step_dt, fp_n_steps + 1, lam, dust, wall, ricci))
        energies = stack([coframe.hamiltonian(geometry, st, lam, dust, wall, ricci) for st in states])
        drift_list.append((energies - energies[0]).abs().max())

    return fp_pass_counts, stack(reversibility_list), stack(drift_list), wave_energy


# --- runs -----------------------------------------------------------------------------
def main() -> None:
    """Runs nonlinear coframe gravitational-wave scenarios on the 600-cell, writes all animations and charts to
    shared `plots/`, and verifies key physical and symplectic invariants."""
    from examples.relativity.gravitational_waves import coframe_render, render
    from examples.util.animation import save_animation, save_figure

    geometry = six_hundred_cell()
    cell_topology, cell_vertices_s3 = scenarios.six_hundred_cell()
    pick = numerical.picking(cell_topology, cell_vertices_s3)
    turn_s3 = scenarios.circle_turn(cell_vertices_s3, scenarios.n_guardrail_sides)
    circling = coframe.ctx.include_from_algebra(turn_s3.log()).cast(coframe.SphereRate)   # [] SphereRate+
    decagon_bases_s3 = scenarios.decagon_bases(cell_vertices_s3, turn_s3.log())
    sphere_topology, sphere_points_s3 = scenarios.base_sphere()
    tetrahedra, places, directions = fibre_samples(pick, sphere_points_s3, turn_s3)

    # Compile shared midpoint and fourth-order Yoshida steppers reused across all scenes.
    step_frame = coframe.midpoint_stepper(geometry, n_substeps_per_frame, n_midpoint_passes)
    step_yoshida = coframe.yoshida_stepper(geometry, n_inside_substeps, n_yoshida_passes)

    # 1. Hopf-modulated travelling nonlinear quadrupole: fibre stretch beside nonlinear clock-rate shift.
    dust_q, quad_states = modulated_quadrupole_run(geometry, circling, step_frame, n_quadrupole_frames)
    recorded_quad = []

    def tracked_quad() -> Iterator[coframe.CoframeState]:
        for state in quad_states:
            recorded_quad.append(state)
            yield state

    save_animation(
        coframe_render.dual_sphere_views(
            sphere_topology, sphere_points_s3, decagon_bases_s3,
            fibre_averages(geometry, tetrahedra, places, directions, tracked_quad()),
        ),
        "gravitational_waves_coframe_quadrupole",
        quadrupole_duration_ms,
        colors=n_quadrupole_colours,
    )

    # 2. Standing quadrupole comparison against linearized Regge + coframe-native interior crystal view.
    times, cf_stretch, regge_stretch, lapse_shift, scale_shift, regge_sq = standing_comparison_run(
        geometry, step_yoshida,
    )
    save_figure(
        coframe_render.comparison_figure(times, cf_stretch, regge_stretch, lapse_shift, scale_shift),
        "gravitational_waves_coframe_comparison",
    )

    inside_states, dust_in, waves_in, bonds, eye_times, kept_times, nl_period, c_states = inside_run(
        geometry, step_yoshida,
    )
    recorded_crystals = []

    def tracked_crystals() -> Iterator[tuple[coframe.SpherePoint, coframe.Scalar]]:
        for pair in c_states:
            recorded_crystals.append(pair)
            yield pair

    eye_cf = coframe.ctx.include_from_algebra(scenarios.eye)                    # [] Motor+
    rails = scenarios.guardrails(cell_vertices_s3, scenarios.n_guardrail_sides)
    save_animation(
        coframe_render.coframe_waves_view(
            geometry, waves_in, eye_cf, eye_times, rails, bonds, kept_times,
            tracked_crystals(), render.wave_ghost_share,
        ),
        "gravitational_waves_coframe_inside",
        quadrupole_duration_ms,
    )
    for pair in c_states:
        recorded_crystals.append(pair)

    # 3. Dynamic Einstein-dust closed-universe cosmology: contracting (`Lambda < 1`) vs expanding (`Lambda > 1`).
    save_animation(
        coframe_render.cosmology_views(
            sphere_topology, sphere_points_s3, decagon_bases_s3,
            cosmology_runs(geometry, tetrahedra, places, directions, step_frame, n_cosmology_frames),
        ),
        "gravitational_waves_coframe_cosmology",
        cosmology_duration_ms,
        colors=n_quadrupole_colours,
    )

    # 4. Local fixed-point implicit midpoint convergence sweep on the 600-cell.
    pass_counts, reversibility, hamiltonian_drift, wave_energy = fixed_point_convergence(geometry, circling)
    save_figure(
        coframe_render.fp_convergence_figure(pass_counts, reversibility, hamiltonian_drift),
        "gravitational_waves_coframe_fp_convergence",
    )

    # Quantitative summary and checks.
    round_st = coframe.round_state(geometry)
    ricci = coframe.ricci_scalar(geometry, round_st.coframe_steps, round_st.lapse)
    dust_eq_rate = state_max_norm(coframe.rates(
        geometry, round_st, coframe.static_cosmological, coframe.static_dust, 0.0, coframe.unit_sphere_ricci,
    ))
    stable_eq_rate = state_max_norm(coframe.rates(
        geometry, round_st, coframe.stable_cosmological, 0.0, coframe.stable_wall, coframe.unit_sphere_ricci,
    ))
    diag_h = jax.jit(
        lambda state, dust: coframe.hamiltonian(
            geometry, state, coframe.stable_cosmological, dust, coframe.stable_wall, coframe.unit_sphere_ricci,
        )
    )
    quad_h = stack([diag_h(st, dust_q) for st in recorded_quad])
    quad_drift = (quad_h - quad_h[0]).abs().max()
    quad_wave_energy = abs(dust_q) * geometry.tet_volumes.sum(axis=0)
    quad_lapse_amp = stack([(st.lapse.batch() - 1).abs().max() for st in recorded_quad]).max()
    inside_h = stack([diag_h(st, dust_in) for st in inside_states])
    inside_h_drift = (inside_h - inside_h[0]).abs().max()
    inside_lapse_min = waves_in.lapses.min()
    inside_lapse_max = waves_in.lapses.max()
    loop_mask = (kept_times >= eye_times[0]) & (kept_times <= eye_times[0] + nl_period)
    loop_strains = stack([
        strains.batch() for (_, strains), in_loop in zip(recorded_crystals, loop_mask) if in_loop
    ])                                                                          # [..., E_bonds] Scalar+
    crystal_peaks = loop_strains.abs().max(axis=0).reshape(3, -1).max(axis=1)   # [3] Scalar+
    crystal_rms = loop_strains.squared().mean(axis=0).square_root().reshape(3, -1).mean(axis=1)   # [3] Scalar+
    start_idx = int(np.argmin(np.abs(kept_times - eye_times[0])))
    end_idx = int(np.argmin(np.abs(kept_times - (eye_times[0] + nl_period))))
    seam_strain = (recorded_crystals[start_idx][1] - recorded_crystals[end_idx][1]).abs().batch().max()   # [] Scalar+
    seam_pos = (recorded_crystals[start_idx][0] - recorded_crystals[end_idx][0]).antinorm().batch().max() # [] Scalar+
    relative_drift = hamiltonian_drift / wave_energy

    ricci_arr = ricci.to_array()
    print(f"Round S^3 Ricci scalar: min={ricci_arr.min():.6f}, max={ricci_arr.max():.6f}")
    print(f"Equilibrium max |rate|: Einstein dust={float(dust_eq_rate.to_array()):.3e}, "
          f"stable wall={float(stable_eq_rate.to_array()):.3e}")
    print(f"Regge squash omega^2: {float(regge_sq.to_array()):.4f} (coframe continuum exact = 8.0000)")
    print(f"Modulated quadrupole Hamiltonian drift (k={n_midpoint_passes}): "
          f"{float(quad_drift.to_array()):.3e} (rel={float((quad_drift / quad_wave_energy).to_array()):.3e})")
    print(f"Modulated quadrupole max |lapse - 1|: {float(quad_lapse_amp.to_array()):.4e}")
    print(f"Standing quadrupole max |lapse - 1|: {float(lapse_shift.abs().max().to_array()):.4e}, "
          f"max |scale - 1|: {float(scale_shift.abs().max().to_array()):.4e}")
    print(f"Inside run ({len(inside_states)} levels, T_nl={nl_period:.5f}): "
          f"lapse=[{float(inside_lapse_min.to_array()):.5f}, {float(inside_lapse_max.to_array()):.5f}], "
          f"max |dH|={float(inside_h_drift.to_array()):.3e}")
    print(f"Settled crystals (soft, tuned, stiff): peak={np.round(crystal_peaks.to_array(), 4)}, "
          f"rms={np.round(crystal_rms.to_array(), 4)}")
    print(f"Loop seam (t_0 vs t_0 + T_nl): crystal pos={float(seam_pos.to_array()):.4e}, "
          f"crystal strain={float(seam_strain.to_array()):.4e}")
    print("Fixed-point midpoint convergence (k, reversibility, dH, dH/E_wave):")
    for k, rev, dh, rdh in zip(
        pass_counts, reversibility.to_array(), hamiltonian_drift.to_array(), relative_drift.to_array(),
    ):
        print(f"  k={int(k):2d}: rev={rev:.3e}, dH={dh:.3e}, dH/E_wave={rdh:.3e}")

    # checks
    assert ((ricci - 6).abs() < 1e-12).all()
    assert dust_eq_rate < 1e-12
    assert stable_eq_rate < 1e-12
    assert reversibility[-1] < 1e-12
    assert relative_drift[-1] < 1e-3
    assert (hamiltonian_drift[-1] - hamiltonian_drift[-2]).abs() < 1e-8
    assert quad_lapse_amp > 1e-3
    assert inside_h_drift < 1e-4
    assert (inside_lapse_min > 0.95) and (inside_lapse_max < 1.05)
    assert (crystal_peaks[1] > crystal_peaks[0]) and (crystal_peaks[1] > crystal_peaks[2])


if __name__ == "__main__":
    main()
