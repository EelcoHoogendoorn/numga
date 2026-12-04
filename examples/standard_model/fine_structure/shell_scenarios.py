"""This module defines the scenario of a planar electron in a round harmonic well of its mass on a periodic cubical torus, and computes the levels of the well's lowest shells across the electron's speed.

The electron's mass rises from the middle of the torus as `mass + mass * omega ** 2 * r ** 2 / 2` up to a cap, so the well has no depth below which a second kind of state appears. Its sizes follow `fine_structure_vc_2d.py`, one of the canonical sweeps of `geometric_calculus/discrete`: the orbit of the shell `n_shells` has its classical diameter at `fill` of the torus, which fixes `mass * omega`, and the electron's speed over that of light sets `omega / mass == speed ** 2`. Changing the speed therefore changes the mass and the well's strength together and leaves the size of the orbitals alone. At low speed the shells are those of a planar oscillator, `omega` apart, and as the speed grows the coupling of spin and orbit splits each shell into its levels.

A magnetic field through the plane, raised at one speed, splits each level by the sense in which its state circles and by its spin, and as the field grows the levels gather into Landau levels. The field is that of `zeeman_2d.py` in the same repository: uniform about the middle of the torus and tapered to nothing at its edge, so that every strength closes on the torus.

In a well of potential energy, a harmonic voltage, the electron's potential turns each cell in place, and the leapfrog takes it as a rotor on each time link split into two half links, as the reference's `voltage_step` does (`examples.util.exact_modes`). The eigenvectors of the symmetric Hamiltonian are then modes of the step only to the square of the time step, and the exact modes of the step are found from them by filtering with rollouts of the step and Rayleigh–Ritz (`examples.util.exact_modes`).

Running `python -m examples.standard_model.fine_structure.shell_scenarios` carries the exact modes of the lowest shells along the speed, and along the field (`examples.util.mode_flow`, the continuation of `geometric_calculus/discrete/halide/flow.py`: each mode keeps its index and is carried by its own continuity), and draws each mode's energy above the mass in units of `omega` as a line (`plots/fine_structure_shells_against_speed.png`, `plots/fine_structure_shells_against_field.png`) and every mode along each sweep (`plots/fine_structure_shells_against_speed_modes.gif`, `plots/fine_structure_shells_against_field_modes.gif`). Running it with `exact` steps the lowest shells of the voltage well through one turn of the lowest level from three starts, the Hamiltonian's eigenvectors with both halves at one instant, the same with the moving half half a step on, and the exact modes of the step, and draws how far each state's density moves (`plots/fine_structure_voltage_density_change.png`) and, for two levels, a travelling state picked from the Hamiltonian's eigenvectors beside its nearest counterpart among the exact modes, stepped through one turn of the exact level with the step tuned so that the turn takes a whole number of steps (`plots/fine_structure_voltage_loop_level0.gif`, `plots/fine_structure_voltage_loop_level3.gif`).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import numpy as np

from examples.standard_model.compactified_mass import numerical as chain_numerical
from examples.standard_model.fine_structure import planar
from examples.util import exact_modes, mode_flow, staggered
from numga import stack
from numga.chains import ChainMap, MultiChain
from numga.topology import Cubical

smv = planar.smv

# Square periodic cubical torus of unit spacing.
n_sites, spacing = 32, 1.0
# The shells that are solved whole, the share of the torus that the top shell's orbit spans, and the cap on the rise of
# the mass in units of `omega`.
n_shells, fill = 4, 0.6
mass_cap = n_shells + 3.0
# The product `mass * omega` that places the top shell's classical turning radius at `fill / 2` of the torus.
orbital_size = (2 * (n_shells - 1) + 2) / (fill / 2 * n_sites) ** 2
# The electron's speeds over that of light, and the speed the flow along them starts from, as the reference's canonical
# sweep has them (`fine_structure_vc_2d.py`).
n_speeds = 33
speeds = np.linspace(0.1, 0.9, n_speeds)                                      # [n_speeds]
speed_start = 16
# The speed at which the field is raised, the flux through the torus's face in flux quanta, the flux the flow along it
# starts from, where the field has split the shells, as the reference's canonical sweep has them (`zeeman_2d.py`), and
# where the field's taper ends and how wide it is, in shares of the torus's length from its middle.
field_speed = 0.5
n_fluxes = 65
fluxes = np.linspace(0.0, 8.0, n_fluxes)                                      # [n_fluxes]
field_start = 4
taper_edge, taper_width = 0.45, 0.1
# A shell `k` of the planar well holds `4 * k` states, each beside its quarter turn `sa * electron`.
n_states = 2 * sum(4 * shell for shell in range(1, n_shells + 1))
# The flows along the speed and the field: the settings of the reference's canonical sweeps, and the frames of their
# animations, one for every value of the sweep, forward and back. The step is `most_courant` cells, and at most
# `stability` over the mass, at every value (`wells.vc_well`).
flow_settings = mode_flow.Settings(
    span=8.0, span_limit=32.0, margin=0.1, step_tol=2e-6, passes=8, rounds=8, progress=0.1, patience=1, rank_tol=1e-3, orth=1.0,
    heading=0.0025, fit_iterations=3000, fit_target=0.01, residual_limit=2e-5, orthogonality_limit=1e-3, coupling_floor=1e-3,
    trend=10.0, trend_floor=1e-4, start_step=0.25, level_tol=1e-4, guard_limit=1e-2,
)
flow_frame_ms = 40
# The levels of a flow at its start: modes whose energies lie within this many `omega` of each other, as the
# reference groups them (`Flow.levels`).
level_tol = 1e-4

# The well of potential energy, the reference's harmonic voltage, capped at `voltage_cap` of the mass short of the depth
# at which states of negative energy reach into the well; its lowest `n_voltage_shells` shells at `voltage_speed`.
voltage_cap = 1.8
voltage_speed = 0.5
n_voltage_shells = 3
n_voltage_states = 2 * sum(4 * shell for shell in range(1, n_voltage_shells + 1))
# The time step is at most `most_courant` cells and at most `stability` over the mass, as the reference bounds it.
most_courant, stability = 0.3, 0.5
# The rounds of filtering by a rollout and Rayleigh–Ritz that make the exact modes, and the rollout's length in steps,
# a few turns of the spacing between the shells.
n_rounds = 3
n_filter = 400
# The levels whose states are drawn turning, by their place in ascending energy (the lowest, and the lowest of the
# next shell), and the gap in energy that separates levels.
drawn_levels = (0, 3)
level_gap = 1e-3
# How far one step may leave an exact mode outside its turning: a loop of a few tens of steps then moves the mode by
# less than a part in ten thousand.
residual_bound = 1e-5


def harmonic_mass_well(cubical: Cubical, mass: float, omega: float) -> MultiChain:
    """The electron's mass in a round harmonic well, read at the unwrapped centres of the vertices, edges and faces of `cubical` (`Scalar+` on the cells of each grade): `mass` in the middle, rising with the squared distance from it by `mass * omega ** 2 / 2` and capped `mass_cap * omega` above `mass`."""
    middle = (np.array(cubical.shape) // 2) * spacing
    box = smv.vector(np.array(cubical.shape) * spacing).dual()               # SpacePoint-
    positions = smv.vector(cubical.coordinates * spacing - middle).dual().field()   # SpacePoint-[V]
    centres = planar.cell_centres(cubical, positions, box)
    return MultiChain(*(
        planar.ctx.include_from_algebra(mass + (0.5 * mass * omega ** 2 * centre.antinorm().squared()).clip(None, mass_cap * omega))
        for centre in centres
    ))


def mass_well_flow(
    cubical: Cubical,
    values: np.ndarray,
    start: int,
    masses_at: Callable[[float], MultiChain],
    angles_at: Callable[[float], np.ndarray],
    mass_at: Callable[[float], float],
    omega_at: Callable[[float], float],
    n_carried: int,
) -> tuple[mode_flow.Flowed, planar.Scalar]:
    """The exact modes of the `n_carried` lowest states of the mass well, carried along `values` from `values[start]` (`mode_flow.flow`), the electron's mass on the cells, the magnetic field's edge angles, the mass in the middle and `omega` at a value given by `masses_at`, `angles_at`, `mass_at` and `omega_at`, and the modes' energies above the mass in units of `omega` (`[n_taken, k] Scalar+`). The mass well has no potential on the time links, so the leapfrog's rotors there are none."""
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)
    split = ChainMap.parity(cubical.n_elements) * (planar.mv.t * planar.Electron * planar.mv.t.inverse())
    no_well = MultiChain(*(planar.mv.scalar(np.zeros((count, 1))).field() for count in cubical.n_elements))

    def step_at(value: float) -> float:
        return min(most_courant, stability / mass_at(value))

    def step_of(electron: MultiChain, parameter: tuple) -> MultiChain:
        # One step of the well whose masses, edge angles and step are `parameter`, compiled once for every value.
        masses, angles, step = parameter
        return planar.leapfrog_step(planar.mass_well_hamiltonian(cubical, spacing, masses, angles), no_well, split, electron, step)

    def parameter_at(value: float) -> tuple:
        xp = planar.ctx.xp
        return masses_at(value), xp.asarray(angles_at(value)), xp.asarray(step_at(value))

    first = float(values[start])
    hamiltonian = planar.mass_well_hamiltonian(cubical, spacing, masses_at(first), angles_at(first))
    # No state lies below the mass, so the states nearest it are the lowest of the well; made exact modes of the step,
    # each pair of a state and its turn in `sa` one mode.
    energies, states = chain_numerical.chain_eigsh(hamiltonian, template, n_carried, mass_at(first))
    _, block, _, _ = exact_at(hamiltonian, no_well, split, states, energies, step_at(first))
    modes = block.map(lambda chain: chain[::2])
    flowed = mode_flow.flow(step_of, parameter_at, values, start, modes, split, planar.mv.sa, step_at, omega_at, flow_settings)
    masses = np.array([mass_at(value) for value in flowed.values])           # [n_taken]
    omegas = np.array([omega_at(value) for value in flowed.values])          # [n_taken]
    return flowed, (flowed.energies - masses[:, None]) / omegas[:, None]


def bounces_above_mass(flowed: mode_flow.Flowed, mass_at: Callable[[float], float], omega_at: Callable[[float], float]) -> np.ndarray:
    """Where two modes of a flow bounce (`[n_marks, 2]`), the energy above the mass in units of `omega`, as the level tree draws it."""
    return np.stack([flowed.bounces[:, 0], [(energy - mass_at(value)) / omega_at(value) for value, energy in flowed.bounces]], axis=-1).reshape(-1, 2)


def start_levels(above: planar.Scalar, n_shells_carried: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The levels of a flow at its start, as sets of modes whose energies there (`[k] Scalar+`, above the mass in units of `omega`, ascending as the start solves them) lie within `level_tol` of each other, and the shells as sets of those levels: the shell `n` holds the next `4 * n` modes."""
    breaks = np.flatnonzero(np.asarray((above[1:] - above[:-1]).to_array()).ravel() > level_tol) + 1
    levels = np.split(np.arange(above.shape[0]), breaks)
    ends = np.cumsum(4 * np.arange(1, n_shells_carried + 1))                  # [n_shells_carried]
    shell_of_level = np.searchsorted(ends, [level[0] for level in levels], side="right")
    return levels, [np.flatnonzero(shell_of_level == shell) for shell in range(n_shells_carried)]


def harmonic_voltage_well(cubical: Cubical, mass: float, omega: float) -> MultiChain:
    """The potential energy of a round harmonic well, read at the unwrapped centres of the vertices, edges and faces of `cubical` (`Scalar+` on the cells of each grade): nothing in the middle, rising with the squared distance from it by `mass * omega ** 2 / 2` and capped at `voltage_cap * mass`."""
    middle = (np.array(cubical.shape) // 2) * spacing
    box = smv.vector(np.array(cubical.shape) * spacing).dual()               # SpacePoint-
    positions = smv.vector(cubical.coordinates * spacing - middle).dual().field()   # SpacePoint-[V]
    centres = planar.cell_centres(cubical, positions, box)
    return MultiChain(*(
        planar.ctx.include_from_algebra((0.5 * mass * omega ** 2 * centre.antinorm().squared()).clip(None, voltage_cap * mass))
        for centre in centres
    ))


def voltage_well_problem(cubical: Cubical) -> tuple[ChainMap, MultiChain, ChainMap, float, float, float]:
    """The planar electron in the harmonic voltage well at `voltage_speed`: its symmetric Hamiltonian, the potential energy on the cells, the split of the leapfrog's halves, the mass, `omega` and the time step."""
    mass, omega = np.sqrt(orbital_size) / voltage_speed, np.sqrt(orbital_size) * voltage_speed
    well = harmonic_voltage_well(cubical, mass, omega)
    hamiltonian = planar.well_hamiltonian(cubical, spacing, mass, well, np.zeros(cubical.n_elements[1]))
    split = ChainMap.parity(cubical.n_elements) * (planar.mv.t * planar.Electron * planar.mv.t.inverse())
    return hamiltonian, well, split, mass, omega, min(most_courant, stability / mass) * spacing


def exact_at(hamiltonian: ChainMap, well: MultiChain, split: ChainMap, states: MultiChain, energies: planar.Scalar, step: float) -> tuple[planar.Scalar, MultiChain, planar.Scalar, object]:
    """The exact modes of the leapfrog of size `step` nearest the Hamiltonian's eigenvectors `states` of `energies`, their energies and residuals, and the step itself as a function of a field."""
    half_turns = well.map(lambda energy: ((planar.mv.sa * (-0.5 * step)) * energy).exp())
    stepped = exact_modes.time_link_stepped(-planar.mv.sa * (hamiltonian - well), half_turns, split, step)
    found, modes, residuals = exact_modes.step_modes(states, energies, stepped, split, planar.mv.sa, step, n_filter, n_rounds)
    return found, modes, residuals, stepped


def voltage_well_runs() -> tuple:
    """The lowest shells of the voltage well stepped through one turn of the lowest level by the leapfrog with the potential on its time links, from three starts: the Hamiltonian's eigenvectors with both halves at one instant, the same with the moving half half a step on, and the exact modes of the step. Hands back the torus, the Hamiltonian's energies and states, the exact modes' energies and residuals, the mass and `omega`, and the densities of every state at every frame for each start (`[3][n_frames]` of `[n_voltage_states]` densities on the cells)."""
    cubical = Cubical.torus((n_sites, n_sites))
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)
    hamiltonian, well, split, mass, omega, step = voltage_well_problem(cubical)
    # The lowest shells lie a few `omega` above the mass, the states of negative energy below it.
    energies, states = chain_numerical.chain_eigsh(hamiltonian, template, n_voltage_states, mass + n_voltage_shells * omega)
    exact_energies, exact, residuals, stepped = exact_at(hamiltonian, well, split, states, energies, step)
    # The moving half of each eigenvector half a step on, turned by half a step of its energy.
    moving = 0.5 * (states - split(states))                                   # [n_voltage_states] MultiChain
    ahead = states + -1.0 * moving + ((planar.mv.sa * (-0.5 * step)) * energies).exp() * moving
    lowest = float(exact_energies.min().to_array())
    n_frames = int(round(2 * np.pi / (2 * np.arcsin(0.5 * step * lowest))))
    densities = [
        [field.map(lambda chain: (planar.electron_metric(chain) & chain).select[0]) for field in exact_modes.evolve(start, stepped, 1, n_frames)]
        for start in (states, ahead, exact)
    ]
    return cubical, energies, states, exact_energies, residuals, mass, omega, densities


def level_loops(cubical: Cubical, energies: planar.Scalar, states: MultiChain, exact_energies: planar.Scalar) -> tuple[list, list, list]:
    """For each of `drawn_levels`, a travelling state of the level picked for display from the Hamiltonian's eigenvectors and its nearest counterpart among the exact modes of the level, both stepped through one turn of the exact level by a leapfrog whose step is scaled from the exact energies `exact_energies` at the scenario's step, so that the turn takes a whole number of steps. The exact modes at the scaled step are found for the whole block of `states`, since a level's neighbours a little apart in energy are told apart only by the Ritz step, never by the rollout's filter. Hands back, for each drawn level, the two runs (`[2][n_frames]` of `MultiChain`), the exact level's residuals, and how far its turn over the loop misses a whole turn."""
    from examples.standard_model.fine_structure import shell_render

    hamiltonian, well, split, _, _, step = voltage_well_problem(cubical)
    groups = planar.levels(energies, level_gap)
    exact_groups = planar.levels(exact_energies, level_gap)

    def readings(fields: MultiChain) -> np.ndarray:
        return shell_render.colour_samples(fields, cubical, 1)

    loops, level_residuals, misses = [], [], []
    for level in drawn_levels:
        turn_per_step = 2 * np.arcsin(0.5 * step * float(exact_energies[exact_groups[level]].mean().to_array()))
        n_frames = int(round(2 * np.pi / turn_per_step))
        # The turn per step grows with the step nearly in proportion; scale the step to close the turn.
        scaled = step * (2 * np.pi / n_frames) / turn_per_step
        found, modes, residuals, stepped = exact_at(hamiltonian, well, split, states, energies, scaled)
        members = planar.levels(found, level_gap)[level]
        misses.append(n_frames * 2 * np.arcsin(0.5 * scaled * float(found[members].mean().to_array())) - 2 * np.pi)
        level_states = states.map(lambda chain: chain[groups[level]])
        # The state shown from the eigenvectors, and its counterpart among the exact modes of the level, look alike.
        shown = staggered.displayed_state(level_states, planar.mv.sa, readings, cubical, True)
        counterpart = exact_modes.nearest_in_span(shown, modes.map(lambda chain: chain[members]))
        loops.append([list(exact_modes.evolve(start, stepped, 1, n_frames)) for start in (shown, counterpart)])
        level_residuals.append(residuals[members])
    return loops, level_residuals, misses


def exact() -> None:
    from examples.standard_model.fine_structure import shell_render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    cubical, energies, states, exact_energies, residuals, mass, omega, densities = voltage_well_runs()
    save_figure(shell_render.density_change_figure((energies - mass) / omega, densities), "fine_structure_voltage_density_change")
    loops, level_residuals, misses = level_loops(cubical, energies, states, exact_energies)
    for level, runs in zip(drawn_levels, loops):
        save_animation(shell_render.loop_frames(cubical, runs), f"fine_structure_voltage_loop_level{level}", SMOOTH_DURATION_MS)
    with np.printoptions(precision=5, suppress=True, linewidth=160):
        print("Hamiltonian's energies above the mass / omega:", ((energies - mass) / omega).to_array().ravel())
        print("exact modes' energies above the mass / omega: ", ((exact_energies - mass) / omega).to_array().ravel())
        print("largest residual of the exact modes:", float(residuals.max().to_array()), [float(r.max().to_array()) for r in level_residuals])
        print("turn over each loop less a whole turn:", misses)

    # checks
    # The exact modes are modes of the step: one step turns each in the plane of its phase and leaves little else.
    assert (residuals < residual_bound).all()
    assert all((level < residual_bound).all() for level in level_residuals)
    # Each drawn loop closes its turn.
    assert max(abs(miss) for miss in misses) < 1e-3


def main() -> None:
    from examples.standard_model.fine_structure import planar_render, shell_render
    from examples.util.animation import save_animation, save_figure

    cubical = Cubical.torus((n_sites, n_sites))
    no_field = np.zeros(cubical.n_elements[1])                                # [E]

    def mass_at(speed: float) -> float:
        return float(np.sqrt(orbital_size) / speed)

    def omega_at(speed: float) -> float:
        return float(np.sqrt(orbital_size) * speed)

    speed_flow, levels = mass_well_flow(
        cubical, speeds, speed_start, lambda speed: harmonic_mass_well(cubical, mass_at(speed), omega_at(speed)), lambda speed: no_field,
        mass_at, omega_at, n_states,
    )
    speeds_taken = speed_flow.values
    at_start = int(np.flatnonzero(speeds_taken == speeds[speed_start])[0])
    speed_levels, speed_shells = start_levels(levels[at_start], n_shells)
    save_figure(
        planar_render.level_tree_figure(speeds_taken, levels, speed_levels, speed_shells, bounces_above_mass(speed_flow, mass_at, omega_at), "speed over the speed of light"),
        "fine_structure_shells_against_speed" + speed_flow.crash_label,
    )
    requested = np.isin(speeds_taken, speeds)
    # The state shown for each line: picked from the line's modes where the flow started, the same combination after.
    readings = lambda states: shell_render.blade_readings(states, cubical, 1)
    shown = staggered.displayed_lines(
        speed_flow.modes.map(lambda chain: chain[requested]), levels[at_start], level_tol,
        int(np.flatnonzero(speeds_taken[requested] == speeds[speed_start])[0]), planar.mv.sa,
        planar.magnetic_half_turn(cubical, np.zeros(cubical.n_elements[1])), readings, cubical, False,
    )                                                                         # [n_requested, n_lines] MultiChain
    save_animation(
        planar_render.flow_frames(cubical, shown, 1, 8),
        "fine_structure_shells_against_speed_modes" + speed_flow.crash_label, flow_frame_ms, forward_then_back=True, stepped=True,
    )

    middle = (np.array(cubical.shape) // 2) * spacing
    box = smv.vector(np.array(cubical.shape) * spacing).dual()               # SpacePoint-
    positions = smv.vector(cubical.coordinates * spacing - middle).dual().field()   # SpacePoint-[V]
    masses = harmonic_mass_well(cubical, mass_at(field_speed), omega_at(field_speed))
    field_flow, fan = mass_well_flow(
        cubical, fluxes, field_start, lambda flux: masses,
        lambda flux: planar.tapered_field_angles(cubical, positions, spacing, box, np.array([flux]), taper_edge, taper_width)[0],
        lambda flux: mass_at(field_speed), lambda flux: omega_at(field_speed), n_states,
    )
    fluxes_taken = field_flow.values
    field_levels, field_shells = start_levels(fan[int(np.flatnonzero(fluxes_taken == fluxes[field_start])[0])], n_shells)
    save_figure(
        planar_render.level_tree_figure(fluxes_taken, fan, field_levels, field_shells, bounces_above_mass(field_flow, lambda flux: mass_at(field_speed), lambda flux: omega_at(field_speed)), "flux quanta through the torus"),
        "fine_structure_shells_against_field" + field_flow.crash_label,
    )
    requested = np.isin(fluxes_taken, fluxes)
    shown = staggered.displayed_lines(
        field_flow.modes.map(lambda chain: chain[requested]), fan[int(np.flatnonzero(fluxes_taken == fluxes[field_start])[0])], level_tol,
        int(np.flatnonzero(fluxes_taken[requested] == fluxes[field_start])[0]), planar.mv.sa,
        planar.magnetic_half_turn(cubical, planar.tapered_field_angles(cubical, positions, spacing, box, np.array([fluxes[field_start]]), taper_edge, taper_width)[0]),
        readings, cubical, False,
    )                                                                         # [n_requested, n_lines] MultiChain
    save_animation(
        planar_render.flow_frames(cubical, shown, 2, 4),
        "fine_structure_shells_against_field_modes" + field_flow.crash_label, flow_frame_ms, forward_then_back=True, stepped=True,
    )
    speed_residuals, field_residuals = speed_flow.residuals, field_flow.residuals
    for note in speed_flow.notes + field_flow.notes:
        print("flow:", note)

    # checks
    # Both flows kept every mode an exact mode of the step from one end of their sweep to the other.
    assert speeds_taken[0] == speeds[0] and speeds_taken[-1] == speeds[-1]
    assert fluxes_taken[0] == fluxes[0] and fluxes_taken[-1] == fluxes[-1]
    assert (speed_residuals < flow_settings.residual_limit).all() and (field_residuals < flow_settings.residual_limit).all()
    # At the lowest speed the shell `k` lies near `k * omega` above the mass, as in a planar oscillator; which mode belongs
    # to which shell is read at the start, where the modes are in ascending order.
    shell_of_mode = np.repeat(np.arange(1, n_shells + 1), 4 * np.arange(1, n_shells + 1))   # [n_states / 2]
    assert ((levels[0] - shell_of_mode).abs() < 0.2).all()
    # Every mode falls relative to `omega` as the speed grows.
    assert (levels[-1] < levels[0]).all()
    # Without a field the modes lie on those of the speed sweep at the same speed.
    same_speed = int(np.flatnonzero(speeds_taken == speeds[speed_start])[0])
    without_field = fan[0, fan[0].argsort()]                                  # [n_states / 2] Scalar+
    at_same_speed = levels[same_speed, levels[same_speed].argsort()]
    assert ((without_field - at_same_speed).abs() < 1e-4).all()


if __name__ == "__main__":
    import sys

    exact() if sys.argv[1:] == ["exact"] else main()
