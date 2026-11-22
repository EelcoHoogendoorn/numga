"""Scenarios for magnetic skyrmions cover crystallization from smoothed random spins, side-by-side relaxation into spiral, crystal, and ferromagnetic regimes, hysteretic collapse under a field sweep, and skyrmion Hall drift under a spin-polarized current."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.quantum.skyrmions import core
from examples.util import shapes
from numga import Algebra, dim, stack
from numga.topology import Topology

mv = core.mv
Upright = core.ga.gatype.vector().derive.within(Algebra("x+y+"))              # Vector+
unit_length = mv.scalar(1.0, unit=dim.length)
unit_time = mv.scalar(1.0, unit=dim.time)
unit_energy = mv.scalar(1.0, unit=dim.energy)
unit_temperature = mv.scalar(1.0, unit=dim.temperature)
unit_speed = unit_length / unit_time
n_sites = 48
bond_length = 1.0 * unit_length
twist_angle = 0.55
damping, time_step, n_substeps = 0.5, 0.2 * unit_time, 12
frame_duration_ms = 40
n_gallery_colours = 32

# Crystallization uses geometrically growing time steps so early aggregation and late lattice relaxation advance evenly across frames.
crystal_field, n_crystal_frames, first_time_step = 0.4 * unit_energy, 140, 0.014 * unit_time
n_smoothing, seed = 1, 2
crystal_time_steps = unit_time * np.geomspace(0.014, 0.2, n_crystal_frames)

# Side-by-side regimes compare zero field, the skyrmion-crystal field, and a field above collapse from identical initial spins.
regime_fields = unit_energy * np.array([0.0, 0.4, 1.0])

# Field sweep lowers the field, raises it past skyrmion collapse, and drops to zero with weak thermal kicks that nucleate stripes.
sweep_turning_frames = np.array([0, 20, 55, 67, 99])
sweep_turning_fields = np.array([0.4, 0.15, 0.95, 0.0, 0.0])
n_sweep_frames = int(sweep_turning_frames[-1]) + 1
sweep_schedule = unit_energy * np.interp(np.arange(n_sweep_frames), sweep_turning_frames, sweep_turning_fields)
sweep_temperature = 0.02 * unit_temperature
zero_temperature = 0.0 * unit_temperature

# Current drive holds the crystal still briefly before switching on a rightward spin-polarized drift velocity.
current_direction = mv.x.dual()                                               # [] Point-
drift_speed, n_still_frames, n_driven_frames = 0.2 * unit_speed, 10, 90
n_drive_frames = n_still_frames + n_driven_frames
drive_speeds = unit_speed * np.concatenate([np.zeros(n_still_frames), np.full(n_driven_frames, 0.2)])


# --- plumbing -------------------------------------------------------------------------
def smoothed_noise(topology: Topology, n_rounds: int, noise_seed: int) -> core.Spin:
    """Gaussian random spins (`Spin-[V]`) seeded by `noise_seed` relax across bonds for `n_rounds` Laplacian averaging steps before normalization."""
    V, E, F = topology.n_elements
    rng = np.random.default_rng(noise_seed)
    spins = mv.bivector(rng.normal(size=(V, 3))).dual().field()               # Spin-[V]
    for _ in range(n_rounds):
        spins = spins - (topology.d[0].adjugate() * (topology.d[0] * spins)) / 12
    return spins.normalized()


# --- math -----------------------------------------------------------------------------
def torus_lattice(n_axis_sites: int) -> tuple[Topology, core.Point, core.Point, core.Point, core.Rotor]:
    """A flat-torus triangular lattice of `n_axis_sites` sites per period carries site positions (`Point-[V], length`), bond steps (`Point-[E], length`), periods (`[2] Point-, length`), and chiral bond rotors (`Rotor+[E]`)."""
    topology, coordinates, steps, spans = shapes.flat_torus(n_axis_sites, n_axis_sites)
    vertices = (mv(Upright, coordinates).dual() * bond_length).field()        # Point-[V], length
    bonds = (mv(Upright, steps).dual() * bond_length).field()                 # Point-[E], length
    periods = mv(Upright, spans).dual() * bond_length                         # [2] Point-, length
    twist = (twist_angle / bond_length) * mv.xyz.dual()                       # [] Scalar-, 1/length
    twists = twist * bonds                                                    # Field+[E]
    carriers = (twists * (-1 / 2)).exp()                                      # Rotor+[E]
    return topology, vertices, bonds, periods, carriers


def trajectory(
    topology: Topology,
    bonds: core.Point,
    carriers: core.Rotor,
    spins: core.Spin,
    field_strengths: core.Scalar,
    speeds: core.Scalar,
    time_steps: core.Scalar,
    temperature: core.Scalar,
) -> Iterator[core.Spin]:
    """Yields lattice spins (`Spin-[V]`) across frames for scalar schedules of perpendicular `field_strengths` (`energy`), current `speeds` (`length/time`), and `time_steps` (`time`)."""
    return core.dynamics(
        topology,
        bonds,
        carriers,
        spins,
        core.film * field_strengths,
        current_direction * speeds,
        time_steps,
        damping,
        temperature,
        n_substeps,
        seed,
    )


def crystallization(topology: Topology, bonds: core.Point, carriers: core.Rotor) -> Iterator[core.Spin]:
    """Yields lattice spins (`Spin-[V]`) as smoothed random noise relaxes into a hexagonal skyrmion crystal."""
    return trajectory(
        topology,
        bonds,
        carriers,
        smoothed_noise(topology, n_smoothing, seed),
        crystal_field * np.ones(n_crystal_frames),
        unit_speed * np.zeros(n_crystal_frames),
        crystal_time_steps,
        zero_temperature,
    )


def regime_comparison(topology: Topology, bonds: core.Point, carriers: core.Rotor) -> Iterator[tuple[core.Spin, ...]]:
    """Yields synchronized spin triples (`Spin-[V]`) relaxing from identical noise at zero, crystal, and high fields."""
    initial_spins = smoothed_noise(topology, n_smoothing, seed)               # Spin-[V]
    return zip(*(
        trajectory(
            topology,
            bonds,
            carriers,
            initial_spins,
            field_strength * np.ones(n_crystal_frames),
            unit_speed * np.zeros(n_crystal_frames),
            crystal_time_steps,
            zero_temperature,
        )
        for field_strength in regime_fields
    ))


def field_sweep(topology: Topology, bonds: core.Point, carriers: core.Rotor, crystal: core.Spin) -> Iterator[core.Spin]:
    """Yields lattice spins (`Spin-[V]`) starting from `crystal` as the perpendicular field swells, collapses, and warms the texture into stripes."""
    return trajectory(
        topology,
        bonds,
        carriers,
        crystal,
        sweep_schedule,
        unit_speed * np.zeros(n_sweep_frames),
        time_step * np.ones(n_sweep_frames),
        sweep_temperature,
    )


def current_drive(topology: Topology, bonds: core.Point, carriers: core.Rotor, crystal: core.Spin) -> Iterator[core.Spin]:
    """Yields lattice spins (`Spin-[V]`) as a spin-polarized current sets `crystal` drifting at the skyrmion Hall angle."""
    return trajectory(
        topology,
        bonds,
        carriers,
        crystal,
        crystal_field * np.ones(n_drive_frames),
        drive_speeds,
        time_step * np.ones(n_drive_frames),
        zero_temperature,
    )


def transient_preview(time_steps: core.Scalar, noise_seed: int) -> None:
    """A crystallization preview run from `noise_seed` writes its spin animation alongside a transient chart of charge, energy, and step change."""
    from examples.quantum.skyrmions import render
    from examples.util.animation import save_animation, save_figure

    topology, vertices, bonds, periods, carriers = torus_lattice(n_sites)
    V, E, F = topology.n_elements
    n_frames = len(time_steps)
    states: list[core.Spin] = []
    stream = (
        states.append(spins) or spins
        for spins in trajectory(
            topology,
            bonds,
            carriers,
            smoothed_noise(topology, n_smoothing, noise_seed),
            crystal_field * np.ones(n_frames),
            unit_speed * np.zeros(n_frames),
            time_steps,
            zero_temperature,
        )
    )
    save_animation(
        render.spin_frames(topology, vertices, bonds, periods, stream),
        f"skyrmions_transient_preview_seed_{noise_seed}",
        frame_duration_ms,
        colors=render.n_animation_colours,
    )
    times = n_substeps * time_steps.cumsum(axis=0) - n_substeps * time_steps
    frame_charges = stack([core.charges(topology, spins).sites.sum() for spins in states])   # [n_frames] Scalar+
    frame_energies = stack([core.energy(topology, carriers, crystal_field * core.film, spins) for spins in states]) / V   # [n_frames] Scalar+, energy
    frame_changes = stack([
        (after - before).scalar_norm_squared().sites.mean().square_root()
        for before, after in zip(states[:-1], states[1:])
    ])                                                                        # [n_frames - 1] Scalar+
    save_figure(render.transient_figure(times, frame_charges, frame_energies, frame_changes), "skyrmions_transient")


def main() -> None:
    """The scenario entry point writes the lattice figure and all four skyrmion animations before checking physical invariants on the streamed states."""
    from examples.quantum.skyrmions import render
    from examples.util.animation import save_animation, save_figure

    topology, vertices, bonds, periods, carriers = torus_lattice(n_sites)
    save_figure(render.lattice_figure(topology, vertices, bonds, periods), "skyrmions_lattice")

    crystal_states: list[core.Spin] = []
    crystal_stream = (crystal_states.append(spins) or spins for spins in crystallization(topology, bonds, carriers))
    save_animation(
        render.spin_frames(topology, vertices, bonds, periods, crystal_stream),
        "skyrmions_crystallizing",
        frame_duration_ms,
        colors=render.n_animation_colours,
    )
    crystal = crystal_states[-1]                                              # Spin-[V]

    save_animation(
        render.comparison_frames(topology, vertices, bonds, periods, regime_comparison(topology, bonds, carriers)),
        "skyrmions_regimes",
        frame_duration_ms,
        colors=render.n_animation_colours,
    )

    sweep_states: list[core.Spin] = []
    sweep_stream = (sweep_states.append(spins) or spins for spins in field_sweep(topology, bonds, carriers, crystal))
    save_animation(
        render.spin_frames(topology, vertices, bonds, periods, sweep_stream),
        "skyrmions_sweep",
        frame_duration_ms,
        colors=render.n_animation_colours,
    )

    drive_states: list[core.Spin] = []
    drive_stream = (drive_states.append(spins) or spins for spins in current_drive(topology, bonds, carriers, crystal))
    save_animation(
        render.spin_frames(topology, vertices, bonds, periods, drive_stream),
        "skyrmions_driven",
        frame_duration_ms,
        colors=render.n_animation_colours,
    )

    # checks
    # Cold, undriven Gilbert damping decreases the total energy monotonically across crystallization frames.
    crystal_energies = stack([
        core.energy(topology, carriers, crystal_field * core.film, spins) for spins in crystal_states
    ])                                                                        # [n_crystal_frames] Scalar+, energy
    assert bool(((crystal_energies[1:] - crystal_energies[:-1]) <= 1e-10 * crystal_energies[0].abs()).all())
    # Rotor updates preserve unit spin norm across every run.
    for final_spins in (sweep_states[-1], drive_states[-1]):
        assert bool(((final_spins.norm().batch() - 1).abs() < 1e-9).all())
    # Total topological charge equals minus the count of reversed-spin skyrmion cores.
    reversed_faces = (core.film & (topology.incidence[2, 0].mean(axis=0) * crystal)) < 0
    n_skyrmions = topology.subset(np.asarray(reversed_faces), 2).n_components
    assert bool((core.charges(topology, crystal).sites.sum() + n_skyrmions).abs() < 1e-7)
    # Above the collapse field, every skyrmion has unwound into the uniform ferromagnet with zero charge.
    plateau_states = sweep_states[sweep_turning_frames[2]:sweep_turning_frames[3]]
    plateau_charges = stack([core.charges(topology, spins).sites.sum() for spins in plateau_states])   # [...] Scalar+
    assert bool((plateau_charges.abs() < 1e-7).all())
    # Rotor-transported bond exchange equals Heisenberg exchange plus Dzyaloshinskii-Moriya twist plus second-order bond anisotropy.
    tail_spins, head_spins = topology.incidence[1, 0] * crystal               # Spin-[E], Spin-[E]
    twist_planes = (((twist_angle / bond_length) * mv.xyz.dual()) * bonds).normalized()   # Field+[E]
    heisenberg = -np.cos(twist_angle) * (core.exchange(tail_spins) & head_spins).sites.sum()   # [] Scalar+, energy
    dzyaloshinskii_moriya = core.exchange_coupling * np.sin(twist_angle) * ((head_spins ^ tail_spins) & twist_planes.dual()).sites.sum()   # [] Scalar+, energy
    anisotropy = -core.exchange_coupling * (1 - np.cos(twist_angle)) * ((twist_planes & tail_spins) * (twist_planes & head_spins)).sites.sum()   # [] Scalar+, energy
    zeeman = -(crystal_field * core.film & crystal).sites.sum()               # [] Scalar+, energy
    total_energy = core.energy(topology, carriers, crystal_field * core.film, crystal)   # [] Scalar+, energy
    decomposed_energy = heisenberg + dzyaloshinskii_moriya + anisotropy + zeeman         # [] Scalar+, energy
    assert bool((total_energy - decomposed_energy).abs() < 1e-9 * total_energy.abs())


def pinned() -> None:
    """Saves the gallery animation of a skyrmion crystal swelling, collapsing, and nucleating stripes under a field sweep."""
    from examples.quantum.skyrmions import render
    from examples.util.animation import pin_animation

    topology, vertices, bonds, periods, carriers = torus_lattice(n_sites)
    *_, crystal = crystallization(topology, bonds, carriers)
    pin_animation(
        render.spin_frames(topology, vertices, bonds, periods, field_sweep(topology, bonds, carriers, crystal),
                           render.n_panel_pixels),
        "skyrmions",
        frame_duration_ms,
        colors=n_gallery_colours,
    )


if __name__ == "__main__":
    main()
