"""This module defines scenarios, field constructors, and entry points for a fermion whose mass is a direction on a compact sphere.

Running `python -m examples.standard_model.compactified_mass.scenarios` draws the energy of a free fermion against its momentum for several directions of the mass (`plots/compactified_mass_relation.png`) and carries the exact modes of a quark's levels nearest zero along the size of a Skyrmion wound once into the mass's direction, and of a lump of the same size that does not wind (`mode_flow.flow`). Every mode keeps its index along the sizes, so the level that falls through zero as the winding grows is told apart from its partner of opposite energy rising through it, which the energies alone, the same set for both at every size, cannot do. The run draws every carried mode's energy against the size (`plots/compactified_mass_spectral_flow.png`) and the modes of each flow along it (`plots/compactified_mass_spectral_flow_winding_modes.gif`, `plots/compactified_mass_spectral_flow_lump_modes.gif`). A winding's mirror image has the same energies, so it is not carried. The quark is held on the cells of a periodic cubical torus. Running it with `film` steps an electron bound in a well of potential, its mass along `s`, beside a quark bound by a doubly wound mass direction, both held on the cells of the torus and stepped by the leapfrog with the potential on the time links of that space-time lattice (`plots/compactified_mass_electron_to_baryon.gif`). Each starts as a superposition of a state of a lower and a state of an excited level, formed from the exact modes of that step, so that each level's part turns by one angle every step and only the relative phase of the two moves the density. The step is tuned until one turn of the electron's circling takes the film's steps, so the electron's loop closes; the quark shares the electron's clock, and its circling, at its own rate, does not close. The film keeps the states it stepped where `NUMGA_STATES` names, and running it with `pictures` draws the film again from them. A run that stops before its last frame writes the frames it stepped under a name ending in `_crashed_f<k>of<n>`.
"""

from __future__ import annotations

from collections.abc import Iterator
import os
from pathlib import Path
import traceback
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from examples.standard_model.compactified_mass import core
from examples.util import exact_modes, mode_flow
from numga import concatenate, stack
from numga.chains import ChainMap, MultiChain
from numga.topology import Cubical

# Torus grid and fermion mass.
n_grid = 11
box_length = 6.6
box_half = box_length / 2
spacing = box_length / n_grid
fermion_mass = 1.6

# The mass and momenta of the free fermions whose energies are drawn, and the direction they travel in.
relation_mass = 1.0
relation_momenta = np.linspace(0.0, 2.0, 9)                                   # [n_momenta]
travel = (2 * core.mv.x - core.mv.y + 2 * core.mv.z) / 3                      # [] SpacetimeVector+
# Directions of the mass on the compact sphere: its four axes and one between them all.
mass_directions = stack((
    core.mv.s, core.mv.a, core.mv.d, core.mv.e, (core.mv.s + core.mv.a + core.mv.d + core.mv.e) / 2,
))                                                                            # [n_directions] MassVector+

# Electron U(1) well parameters (uniform compact mass axis n = s, zero baryon winding).
electron_well_depth = 1.45
electron_well_radius = 1.95
electron_magnetic_field = 0.90
electron_taper_radius = 2.50

# Baryon B = +2 deuteron torus parameters (wound compact three-sphere, zero electromagnetic potential).
baryon_torus_radius = 1.50
baryon_number_scene = 2

# States of a fermion on the cells closer in energy than this share of the mass belong to one level.
level_tolerance = 1e-3
# The residual below which a state of the eigen-solve is kept: above the floor a solve on the squared Hamiltonian reaches
# with fields in single precision, a few hundredths, and below the states it leaves unconverged. The solve only starts
# the exact modes, which are refined on the step itself.
solve_residual_bound = 4e-2

# Animation pacing: 75 frames at 40 ms/frame (3.0 s smooth 25 fps forward loop) at 604x300 px, over one turn of the
# electron's circling on the cells of this torus, which the step is tuned to close in `n_frames * n_substeps` steps.
n_frames = 75
n_substeps = 4
panel_px = 300
n_animation_colours = 240
# Each circling superposition's shares of its lower and of its excited level, for the electron and for the quark.
electron_shares, quark_shares = (0.72, 0.69), (0.76, 0.65)
# The exact modes of a level. A rollout's filter passes every state closer to the level than about
# `2 * pi / (n_filter * step)`, and only the Ritz step tells such states apart, so states joined by steps in energy below
# `cluster_width` are solved together. Each rollout spans `n_gap_turns` turns of the phase between a cluster and the
# nearest solved state outside it, over `n_rounds` rounds of filtering and Rayleigh–Ritz at each step a cluster is
# solved at. A residual below `residual_bound` moves a mode by less than a part in ten thousand over the film.
cluster_width = 0.016
n_gap_turns = 3.0
n_rounds = 2
residual_bound = 1e-5

# The spectral flow: the sizes of the Skyrmion along which a quark's modes are carried, and the size the flow starts
# from, where the level nearest zero lies well apart from zero and from the mass. Every whole level closer to zero than
# `carry_limit` of the mass is carried: the bound levels and the box's lowest, at about the mass, below the box's next at
# about 1.16 of it. They are found by a solve for `n_flow_states` states from `n_flow_seeds` seeds, enough that the
# lump, whose four lowest levels of 64 states all lie within the limit, has states beyond it. The leapfrog's step
# is `most_courant` cells and at most `stability` over the mass, the band filter's level spacing `spacing_share` of the
# mass, and the flow's settings those of the reference's canonical sweep: without a potential the step keeps its inner
# product exactly, and orthonormality keeps its full weight. The animations show one mode of each level that starts
# above zero, a frame for each size, forward and back.
n_flow_radii = 41
flow_radii = np.linspace(0.35, 1.85, n_flow_radii)                            # [n_flow_radii]
flow_start = 15
carry_limit = 1.08
n_flow_states, n_flow_seeds = 20 * core.n_copies, 22 * core.n_copies
most_courant, stability = 0.3, 0.5
flow_step = min(most_courant * spacing, stability / fermion_mass)
spacing_share = 0.25
flow_settings = mode_flow.Settings(
    span=8.0, span_limit=32.0, margin=0.1, step_tol=2e-6, passes=8, rounds=8, progress=0.1, patience=1, rank_tol=1e-3, orth=1.0,
    heading=0.0025, fit_iterations=3000, fit_target=0.01, residual_limit=2e-5, orthogonality_limit=1e-3, coupling_floor=1e-3,
    trend=10.0, trend_floor=1e-4, start_step=0.25, level_tol=level_tolerance / spacing_share, guard_limit=1e-2,
)
flow_frame_ms = 40
flow_panel_px = 200

zero_potential = 0.0 * core.mv.t                                              # [] SpacetimeVector+


class BoundFermion(NamedTuple):
    """This record stores the mass direction and the potential energy that bind a fermion, on the cells of every grade, the Hamiltonian they make, the state the fermion starts from, the exact energies of the lower and of the excited level it superposes (`[2] Scalar+`, the mean of each level's exact modes), and the residuals of those exact modes (`[n_lower + n_upper] Scalar+`)."""

    mass_direction: MultiChain
    well: MultiChain
    hamiltonian: ChainMap
    fermion: MultiChain
    levels: core.Scalar
    residuals: core.Scalar


# --- plumbing -------------------------------------------------------------------------
def skyrmion_mass_field(
    baryon: int,
    coordinates: np.ndarray,
    radius: float,
    profile_peak: float,
) -> core.MassVector:
    """The unit compact mass direction `cos(f) s + sin(f) (n_x a + n_y d + n_z e)` at the places with
    `coordinates` (`[N, 3]`) uses the real rational-map profile for topological charge `baryon` in
    `{-1, 0, 1, 2}` (`MassVector+[N]`)."""
    x, y, z = coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]         # [N], [N], [N]
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    profile = profile_peak * np.exp(-((r / radius) ** 2))
    degree = abs(baryon)

    if degree == 0:
        nx = np.zeros_like(x)
        ny = np.zeros_like(x)
        nz = np.ones_like(x)
    else:
        rho = np.hypot(x, y)
        phi = np.arctan2(y, x)
        north = z >= 0.0
        t_val = np.where(north, rho ** degree, (r - z) ** degree)
        u_val = np.where(north, (r + z) ** degree, rho ** degree)
        denom = t_val ** 2 + u_val ** 2
        safe = denom > 1e-24
        denom_safe = np.where(safe, denom, 1.0)
        sin_theta = np.where(safe, 2.0 * t_val * u_val / denom_safe, 0.0)
        nx = sin_theta * np.cos(degree * phi)
        ny = sin_theta * np.sin(degree * phi)
        nz = np.where(safe, (u_val ** 2 - t_val ** 2) / denom_safe, 1.0)
        if baryon < 0:
            # Spatial x-mirror reverses topological baryon charge B -> -B.
            nx = -nx

    sin_f, cos_f = np.sin(profile), np.cos(profile)
    components = np.stack((cos_f, sin_f * nx, sin_f * ny, sin_f * nz), axis=-1)  # [N, 4]
    return core.mass_vector(components)


def uniform_mass_field(n_sites: int) -> core.MassVector:
    """The uniform compact mass direction along `s` describes an electron at each of `n_sites` places (`MassVector+[n_sites]`)."""
    components = np.zeros((n_sites, 4), dtype=np.float64)                     # [n_sites, 4]
    components[:, 0] = 1.0
    return core.mass_vector(components)


def seed_block(coordinates: tuple[np.ndarray, ...], width: float, n_seeds: int, seed: int) -> MultiChain:
    """Random even elements on every cell under a Gaussian envelope of `width` about the torus's middle
    (`[n_seeds] MultiChain`) start an eigen-solve in every component of the field; `coordinates`
    (`[N[k], 3]` for each grade `k`) locate the middles of the cells."""
    rng = np.random.default_rng(seed)
    chains = []
    for centres in coordinates:
        envelope = np.exp(-0.5 * (centres ** 2).sum(axis=-1) / width ** 2)    # [N[grade]]
        noise = rng.normal(size=(n_seeds, len(centres)) + core.CellFermion.structural_shape)
        chains.append(core.mv(core.CellFermion, jnp.asarray(envelope[:, None] * noise, dtype=core.context.dtype)).field())
    return MultiChain(*chains)


def level_cluster(energies: core.Scalar, level: np.ndarray) -> tuple[np.ndarray, float]:
    """The states joined to the states of `level` (indices into `energies`, `[n_found] Scalar+`) by steps in energy below `cluster_width`, and how far the nearest solved state outside them lies from them."""
    cluster = next(group for group in degenerate_levels(energies, cluster_width) if np.isin(level, group).all())
    outside = np.setdiff1d(np.arange(energies.shape[0]), cluster)
    return np.sort(cluster), float((energies[outside][:, None] - energies[cluster][None, :]).abs().min().to_array())


def circling_step(lower_energy: float, upper_energy: float, turn: float) -> float:
    """The step of the leapfrog at which a mode of `upper_energy` turns by `turn` more each step than a mode of `lower_energy`, a mode of energy `E` turning by `2 * arcsin(E * step / 2)`."""
    from scipy.optimize import brentq

    return brentq(lambda step: 2.0 * np.arcsin(0.5 * upper_energy * step) - 2.0 * np.arcsin(0.5 * lower_energy * step) - turn, 0.0, 2.0 / upper_energy)


def degenerate_levels(energies: core.Scalar, tolerance: float) -> list[np.ndarray]:
    """The modes of each level are indexed in ascending order of energy, a level being a run of
    `energies` (`[...] Scalar+`) whose neighbours lie within `tolerance` of each other."""
    order = np.asarray(energies.argsort())
    ascending = energies[order]                                               # [...] Scalar+
    breaks = np.flatnonzero(np.asarray((ascending[1:] - ascending[:-1]) > tolerance)) + 1
    return np.split(order, breaks)


def electron_well_potential(
    cubical: Cubical,
    spacing: float,
    places: tuple[core.Position, ...],
) -> tuple[MultiChain, core.PhaseRotor]:
    """The returned pair holds the potential energy of a smooth electrostatic well on the cells of
    every grade, read at their middles in `places` (`Scalar+` on each grade), and the rotor in `sa`
    that each edge carries for a tapered axial magnetic potential (`PhaseRotor+[E]`), turning by
    minus that potential along the edge."""
    well = MultiChain(*(
        -electron_well_depth * (-((centres.dual() & centres) / (electron_well_radius ** 2))).exp() for centres in places
    ))
    midpoints = places[1]                                                     # Position-[E]
    r_squared = midpoints.dual() & midpoints                                  # Scalar+[E]
    taper = (-((r_squared / (electron_taper_radius ** 2)).squared())).exp()   # Scalar+[E]
    potential = 0.5 * taper * ((electron_magnetic_field * core.mv.xy) & midpoints)   # SpacetimeVector+[E]
    links = (core.mv.sa * -(potential & core.edge_steps(cubical, spacing))).exp()    # PhaseRotor+[E]
    return well, links


# --- math -----------------------------------------------------------------------------
def exact_at(
    hamiltonian: ChainMap,
    well: MultiChain,
    cubical: Cubical,
    states: MultiChain,
    energies: core.Scalar,
    step: float,
    gap: float,
    n_rounds: int,
) -> tuple[core.Scalar, MultiChain, core.Scalar]:
    """The exact modes of the leapfrog of size `step` of a fermion bound by `hamiltonian` and the potential energy `well`, nearest one level's approximate modes `states` (`[k] MultiChain`, closed under `sa * state`) of `energies` (`[k] Scalar+`): their energies, the modes and their residuals (`exact_modes.step_modes`), over `n_rounds` rounds whose rollouts span `n_gap_turns` turns of the phase between the level and its nearest solved neighbour, `gap` away in energy."""
    split = ChainMap.parity(cubical.n_elements) * (core.mv.t * core.CellFermion * core.mv.t.inverse())
    stepped = core.time_link_step(hamiltonian, cubical, well, step)
    n_filter = int(np.ceil(n_gap_turns * 2.0 * np.pi / (gap * step)))
    return exact_modes.step_modes(states, energies, stepped, split, core.mv.sa, step, n_filter, n_rounds)


def own_modes(found: core.Scalar, level_energy: float, n_level: int) -> np.ndarray:
    """The places among a cluster's exact modes of `found` energies (`[k] Scalar+`) of one level's `n_level` modes, those nearest `level_energy`."""
    return np.sort(np.asarray((found - level_energy).abs().argsort())[:n_level])


def electron_well_scene(cubical: Cubical, spacing: float, mass: float) -> tuple[BoundFermion, float]:
    """An electron of `mass`, its mass along `s`, bound in a smooth electrostatic well with an axial
    magnetic potential on the cells of `cubical`, starting as the superposition of a state of its
    lowest level and a state of an excited level whose density circles most strongly, each formed
    from the exact modes of the leapfrog, with the step at which one turn of that circling takes
    `n_frames * n_substeps` steps."""
    # The lowest level and the three above it are converged, each of two groups of `core.n_copies` states on the cells,
    # in a block with room for one more.
    n_target = 8 * core.n_copies
    n_seed = n_target + 2 * core.n_copies
    coordinates = core.cell_coordinates(cubical, spacing)
    places = tuple(core.positions(centres) for centres in coordinates)
    mass_direction = MultiChain(*(uniform_mass_field(len(centres)) for centres in coordinates))
    well, links = electron_well_potential(cubical, spacing, places)
    hamiltonian = core.fermion_hamiltonian(cubical, spacing, links, mass, mass_direction, well)
    seeds = seed_block(coordinates, electron_well_radius, n_seed, 7)          # [n_seed] MultiChain
    energies, states, residuals = core.fermion_levels(hamiltonian, cubical, spacing, mass, seeds, n_target, 80, 5e-4, solve_residual_bound)
    levels = [level for level in degenerate_levels(energies, level_tolerance * mass) if energies[level].min() > 0.0]
    print(f"electron: {energies.shape[0]} states solved, largest residual {float(residuals.max().to_array()):.1e}; levels of {[len(level) for level in levels]} states at {[round(float(energies[level].mean().to_array()), 5) for level in levels]}", flush=True)
    lowest = energies[levels[0]].mean()                                       # [] Scalar+
    lower_levels = [level for level in levels if energies[level].mean() < lowest + 0.05 * mass]
    upper_levels = [
        level for level in levels
        if energies[level].mean() >= lowest + 0.12 * mass and energies[level].mean() < 0.96 * mass
    ]
    # Of every pair of a low and an excited level and both senses, the one whose dipole circles most strongly.
    pairs = [(lower, upper, sense) for lower in lower_levels for upper in upper_levels for sense in (1, -1)]
    strengths = stack([
        core.orbiting_superposition(
            states.map(lambda chain: chain[lower]), states.map(lambda chain: chain[upper]), places, sense, *electron_shares,
        )[1]
        for lower, upper, sense in pairs
    ])                                                                        # [n_pairs] Scalar+
    lower, upper, sense = pairs[int(strengths.argmax())]
    # Each level's exact modes, solved with every state joined to it in its cluster, at the step at which the upper level
    # turns one turn more than the lower over the film's steps: the density of their superposition moves only with that
    # relative turn. The step is set at the Hamiltonian's energies, scaled once to the exact ones, and the clusters are
    # solved again there.
    levels = (lower, upper)
    clusters = [level_cluster(energies, level) for level in levels]
    level_energies = [float(energies[level].mean().to_array()) for level in levels]
    turn = 2.0 * np.pi / (n_frames * n_substeps)
    step = circling_step(*level_energies, turn)
    exact = [
        exact_at(hamiltonian, well, cubical, states.map(lambda chain: chain[cluster]), energies[cluster], step, gap, n_rounds)
        for cluster, gap in clusters
    ]
    owns = [own_modes(found, level_energy, len(level)) for (found, _, _), level_energy, level in zip(exact, level_energies, levels)]
    step = circling_step(*(float(found[own].mean().to_array()) for (found, _, _), own in zip(exact, owns)), turn)
    exact = [
        exact_at(hamiltonian, well, cubical, modes, found, step, gap, n_rounds)
        for (found, modes, _), (_, gap) in zip(exact, clusters)
    ]
    owns = [own_modes(found, level_energy, len(level)) for (found, _, _), level_energy, level in zip(exact, level_energies, levels)]
    (lower_modes, upper_modes) = (modes.map(lambda chain: chain[own]) for (_, modes, _), own in zip(exact, owns))
    exact_levels = stack([found[own].mean() for (found, _, _), own in zip(exact, owns)])   # [2] Scalar+
    residuals = concatenate([cluster_residuals for _, _, cluster_residuals in exact])
    print(f"electron: clusters of {[len(cluster) for cluster, _ in clusters]} states, {[gap for _, gap in clusters]} from the nearest states outside; step {step:.6f}, levels at {exact_levels.to_array().ravel()}, largest residual {float(residuals.max().to_array()):.2e}", flush=True)
    electron, _ = core.orbiting_superposition(lower_modes, upper_modes, places, sense, *electron_shares)
    return BoundFermion(mass_direction, well, hamiltonian, electron, exact_levels, residuals), step


def baryon_torus_scene(cubical: Cubical, spacing: float, mass: float, step: float) -> tuple[BoundFermion, core.Scalar]:
    """A quark of `mass` bound by a doubly wound toroidal mass direction on the cells of `cubical`,
    starting as a circulating superposition of a state of its lowest level above zero and a state of
    an excited level, each formed from the exact modes of the leapfrog of size `step`, with the
    winding of the mass direction through each cube (`Scalar+[C]`)."""
    # Five bound levels are converged, in a block with room for one more.
    n_target = 5 * core.n_copies
    n_seed = n_target + core.n_copies
    coordinates = core.cell_coordinates(cubical, spacing)
    places = tuple(core.positions(centres) for centres in coordinates)
    mass_direction = MultiChain(*(
        skyrmion_mass_field(baryon_number_scene, centres, baryon_torus_radius, np.pi) for centres in coordinates
    ))
    winding = core.baryon_winding(mass_direction[0], cubical)                 # Scalar+[C]
    free = MultiChain.zeros(core.context, cubical.n_elements, core.Scalar)
    links = (core.mv.sa * np.zeros(cubical.n_elements[1])).exp()              # [E] PhaseRotor+
    hamiltonian = core.fermion_hamiltonian(cubical, spacing, links, mass, mass_direction, free)
    seeds = seed_block(coordinates, box_half, n_seed, 7)                      # [n_seed] MultiChain
    energies, states, residuals = core.fermion_levels(hamiltonian, cubical, spacing, mass, seeds, n_target, 80, 5e-4, solve_residual_bound)
    # Without a potential every level has a partner of opposite energy; the quark is read on those that turn one way.
    levels = [level for level in degenerate_levels(energies, level_tolerance * mass) if energies[level].min() > 0.0]
    print(f"quark: {energies.shape[0]} states solved, largest residual {float(residuals.max().to_array()):.1e}; levels of {[len(level) for level in levels]} states at {[round(float(energies[level].mean().to_array()), 5) for level in levels]}", flush=True)
    valence = levels[0]
    excited = next(
        level for level in levels
        if energies[level].mean() > energies[valence].mean() + 0.25 * mass and energies[level].mean() < 0.85 * mass
    )
    # Without a potential each level's exact modes are its eigenvectors with their moving half half a step on, found with
    # every state joined to the level in its cluster.
    levels = (valence, excited)
    clusters = [level_cluster(energies, level) for level in levels]
    exact = [
        exact_at(hamiltonian, free, cubical, states.map(lambda chain: chain[cluster]), energies[cluster], step, gap, 2 * n_rounds)
        for cluster, gap in clusters
    ]
    owns = [own_modes(found, float(energies[level].mean().to_array()), len(level)) for (found, _, _), level in zip(exact, levels)]
    (valence_modes, excited_modes) = (modes.map(lambda chain: chain[own]) for (_, modes, _), own in zip(exact, owns))
    exact_levels = stack([found[own].mean() for (found, _, _), own in zip(exact, owns)])   # [2] Scalar+
    residuals = concatenate([cluster_residuals for _, _, cluster_residuals in exact])
    print(f"quark: clusters of {[len(cluster) for cluster, _ in clusters]} states, {[gap for _, gap in clusters]} from the nearest states outside; levels at {exact_levels.to_array().ravel()}, largest residual {float(residuals.max().to_array()):.2e}", flush=True)
    quark, _ = core.orbiting_superposition(valence_modes, excited_modes, places, 1, *quark_shares)
    return BoundFermion(mass_direction, free, hamiltonian, quark, exact_levels, residuals), winding


def spectral_flow(cubical: Cubical, baryon: int) -> mode_flow.Flowed:
    """The exact modes of a quark's whole levels within `carry_limit` of zero, for a mass direction wound `baryon` times, carried along the Skyrmion's sizes `flow_radii` from `flow_radii[flow_start]` (`mode_flow.flow`), each mode keeping its index."""
    coordinates = core.cell_coordinates(cubical, spacing)
    free = MultiChain.zeros(core.context, cubical.n_elements, core.Scalar)
    links = (core.mv.sa * np.zeros(cubical.n_elements[1])).exp()              # [E] PhaseRotor+
    split = ChainMap.parity(cubical.n_elements) * (core.mv.t * core.CellFermion * core.mv.t.inverse())
    # Without a potential the time links turn nothing.
    unturned = free.map(lambda energy: ((core.mv.sa * (-0.5 * flow_step)) * energy).exp())

    def mass_direction_at(radius: float) -> MultiChain:
        return MultiChain(*(skyrmion_mass_field(baryon, centres, radius, np.pi) for centres in coordinates))

    def step_of(quark: MultiChain, mass_direction: MultiChain) -> MultiChain:
        # One step in the mass direction `mass_direction`, compiled once for every size of the Skyrmion.
        hamiltonian = core.fermion_hamiltonian(cubical, spacing, links, fermion_mass, mass_direction, free)
        return exact_modes.time_link_stepped(-core.mv.sa * hamiltonian, unturned, split, flow_step)(quark)

    first = float(flow_radii[flow_start])
    hamiltonian = core.fermion_hamiltonian(cubical, spacing, links, fermion_mass, mass_direction_at(first), free)
    seeds = seed_block(coordinates, box_half, n_flow_seeds, 7)                # [n_flow_seeds] MultiChain
    energies, states, _ = core.fermion_levels(hamiltonian, cubical, spacing, fermion_mass, seeds, n_flow_states, 80, 5e-4, solve_residual_bound)
    levels = degenerate_levels(energies, level_tolerance * fermion_mass)
    print(f"winding {baryon} at M R {fermion_mass * first:.3f}: levels of {[len(level) for level in levels]} states at {[round(float(energies[level].mean().to_array()) / fermion_mass, 4) for level in levels]} of the mass", flush=True)
    carried = np.sort(np.concatenate([level for level in levels if (energies[level].abs() < carry_limit * fermion_mass).all()]))
    outside = np.setdiff1d(np.arange(energies.shape[0]), carried)
    gap = float((energies[outside][:, None] - energies[carried][None, :]).abs().min().to_array())
    found, block, residuals = exact_at(hamiltonian, free, cubical, states.map(lambda chain: chain[carried]), energies[carried], flow_step, gap, n_rounds)
    print(f"winding {baryon}: {len(carried)} of {energies.shape[0]} states carried, {gap:.4f} from the nearest outside; largest exact-mode residual {float(residuals.max().to_array()):.2e}", flush=True)
    return mode_flow.flow(
        step_of, mass_direction_at, flow_radii, flow_start, block, split, core.mv.sa,
        lambda radius: flow_step, lambda radius: spacing_share * fermion_mass, flow_settings,
    )


def unitary_comparison_run(
    cubical: Cubical,
    electron: BoundFermion,
    quark: BoundFermion,
    n_steps: int,
    step: float,
    n_substeps: int,
) -> Iterator[MultiChain]:
    """Yields `n_steps` states of the bound electron beside the bound quark (`[2] MultiChain`), each
    stepped on the cells of `cubical` by the leapfrog of size `step` under its own Hamiltonian, its
    potential on the time links, `n_substeps` steps apart."""
    runs = (
        exact_modes.evolve(bound.fermion, core.time_link_step(bound.hamiltonian, cubical, bound.well, step), n_substeps, n_steps)
        for bound in (electron, quark)
    )
    for pair in zip(*runs):
        yield MultiChain(*(stack(chains) for chains in zip(*pair)))


def dispersion_relation() -> core.Scalar:
    """The free fermion energy is evaluated for each momentum in `relation_momenta` along `travel`
    and each direction in `mass_directions` (`[n_directions, n_momenta] Scalar+`)."""
    momenta = relation_momenta * travel                                       # [n_momenta] SpacetimeVector+
    fermion = core.mv.scalar() * np.ones((len(mass_directions), len(relation_momenta)))  # [n_directions, n_momenta] Fermion+
    for _ in range(2):
        # A free fermion's phase turns in the charge plane from the left by its momentum per unit length.
        derivative = momenta * (core.charge_plane * fermion)                  # [n_directions, n_momenta] OddFermion+
        fermion = core.compactified_generator(mass_directions[:, None], relation_mass, fermion, derivative, zero_potential)
    return (-fermion.select[0]).square_root()


# --- plumbing -------------------------------------------------------------------------
def level_ranks(energies: core.Scalar) -> np.ndarray:
    """The rank of each mode's level among the levels ordered by the size of their energy (`[k]`, of `energies`, `[k] Scalar+`), a level and its partner of opposite energy sharing a rank, levels apart by more than `level_tolerance` of the mass."""
    sizes = np.abs(np.asarray(energies.to_array()).ravel())                    # [k]
    order = np.argsort(sizes)
    ranks = np.empty(len(sizes), dtype=int)
    ranks[order] = np.cumsum(np.concatenate(([0], np.diff(sizes[order]) > level_tolerance * fermion_mass)))
    return ranks


def zero_crossings(sizes: np.ndarray, energies: core.Scalar) -> tuple[np.ndarray, float]:
    """The modes whose energy changes sign along `sizes` (`[n_taken]`, of `energies`, `[n_taken, k] Scalar+`), and the mean of the sizes at which they pass through zero, each on a straight line between the two sizes where its sign changes."""
    values = np.asarray(energies.to_array()).reshape(len(sizes), -1)         # [n_taken, k]
    crossing = np.flatnonzero(np.sign(values[0]) != np.sign(values[-1]))
    before = np.argmax(np.sign(values[:, crossing]) != np.sign(values[:1, crossing]), axis=0) - 1   # [n_crossing]
    low, high = values[before, crossing], values[before + 1, crossing]
    return crossing, float(np.mean(sizes[before] - low * (sizes[before + 1] - sizes[before]) / (high - low)))


def recorded_frames(states: Iterator[MultiChain], n_steps: int) -> tuple[list[MultiChain], str]:
    """This helper steps `states` and keeps every frame. A run that raises, or leaves the finite
    numbers, before `n_steps` hands back the frames it stepped together with the mark
    `_crashed_f<k>of<n>` for the name of its picture."""
    frames = []
    try:
        for fermions in states:
            if not bool(core.inner_product(fermions, fermions).isfinite().all()):
                print(f"the run left the finite numbers at frame {len(frames) + 1} of {n_steps}", flush=True)
                break
            frames.append(fermions)
    except Exception:
        print(f"the run raised at frame {len(frames) + 1} of {n_steps}", flush=True)
        traceback.print_exc()
    return frames, "" if len(frames) == n_steps else f"_crashed_f{len(frames)}of{n_steps}"


def main() -> None:
    import matplotlib.pyplot as plt

    from examples.standard_model.compactified_mass import render
    from examples.util.animation import save_animation, save_figure

    energies = dispersion_relation()                                          # [n_directions, n_momenta] Scalar+
    relation_fig = render.relation_figure(relation_momenta, energies, relation_mass)
    save_figure(relation_fig, "compactified_mass_relation")
    plt.close(relation_fig)

    # The modes of a quark's levels nearest zero carried along the size of a Skyrmion that winds once, and of a lump of
    # the same size that does not wind, each drawn along the sizes it was carried over.
    cubical = Cubical.torus((n_grid, n_grid, n_grid))
    vertices = core.cell_coordinates(cubical, spacing)[0]
    flows = {}
    for name, baryon in (("winding", 1), ("lump", 0)):
        # Each flow is drawn as soon as it is carried, so that a later failure takes none of its pictures with it.
        flowed = flows[name] = spectral_flow(cubical, baryon)
        requested = flowed.at(flow_radii)
        start = flowed.index(flow_radii[flow_start])
        ranks, above = level_ranks(flowed.energies[start]), np.asarray((flowed.energies[start] > 0.0)).ravel()   # [k], [k]
        # One mode of each level that starts above zero; its partner below zero has the same density.
        shown = [int(np.flatnonzero((ranks == rank) & above)[0]) for rank in np.unique(ranks[above])]
        mass_directions = stack([skyrmion_mass_field(baryon, vertices, float(radius), np.pi) for radius in requested.values])   # [n_shown] MassVector+[V]
        save_animation(
            render.spectral_flow_frames(cubical, mass_directions, requested.modes.map(lambda chain: chain[:, shown]), box_half, flow_panel_px),
            f"compactified_mass_spectral_flow_{name}_modes" + flowed.crash_label, flow_frame_ms, forward_then_back=True, stepped=True,
        )
        for note in flowed.notes:
            print(f"{name} flow:", note)
    wound, lump = flows["winding"], flows["lump"]
    wound_start = int(np.flatnonzero(wound.values == flow_radii[flow_start])[0])
    crossing, mr_cross = zero_crossings(fermion_mass * wound.values, wound.energies)
    flow_fig = render.spectral_flow_figure(
        fermion_mass * wound.values, wound.energies / fermion_mass, level_ranks(wound.energies[wound_start]),
        np.stack([fermion_mass * wound.bounces[:, 0], wound.bounces[:, 1] / fermion_mass], axis=-1).reshape(-1, 2),
        fermion_mass * lump.values, lump.energies / fermion_mass, mr_cross,
    )
    save_figure(flow_fig, "compactified_mass_spectral_flow" + "".join(f"_{name}{flowed.crash_label}" for name, flowed in flows.items() if flowed.stopped))
    plt.close(flow_fig)

    # checks
    # Whatever the direction of the mass, a free fermion's squared energy equals its squared momentum plus squared mass.
    assert ((energies ** 2 - relation_momenta ** 2 - relation_mass ** 2).abs() < 1e-12).all()
    # Both flows carried every mode from the smallest Skyrmion to the largest, each an exact mode of the step throughout.
    for flowed in flows.values():
        assert flowed.values[0] == flow_radii[0] and flowed.values[-1] == flow_radii[-1]
        assert (flowed.residuals < flow_settings.residual_limit).all()
    # As the winding grows, the level nearest zero falls through it while its partner of opposite energy rises through it:
    # the modes that change sign are those of the two, and no others.
    nearest = np.flatnonzero(level_ranks(wound.energies[wound_start]) == 0)
    assert np.array_equal(crossing, nearest)
    assert 1.70 < mr_cross < 2.10
    # Without a winding no mode changes sign.
    assert len(zero_crossings(fermion_mass * lump.values, lump.energies)[0]) == 0


def film() -> None:
    """Steps the electron beside the quark, keeps the states it stepped where `NUMGA_STATES` names, and draws the film from them (`pictures`)."""
    # An electron in a well and a quark in a wound mass direction, each stepped on the cells by a leapfrog of the step
    # that closes the electron's circling in the film.
    cubical = Cubical.torus((n_grid, n_grid, n_grid))
    electron, step = electron_well_scene(cubical, spacing, fermion_mass)
    quark, winding = baryon_torus_scene(cubical, spacing, fermion_mass, step)
    drawn, crash_mark = recorded_frames(
        unitary_comparison_run(cubical, electron, quark, n_frames, step, n_substeps), n_frames,
    )
    np.savez(
        Path(os.environ["NUMGA_STATES"]) / "compactified_mass_electron_to_baryon.npz",
        fermions=np.stack([np.asarray(pair.pack()) for pair in drawn]), crash_mark=crash_mark,
    )
    pictures()

    # checks
    assert not crash_mark
    assert (winding.sites.sum() - baryon_number_scene).abs() < 0.15
    # The exact modes of both levels of the electron and of the quark are modes of the step: one step turns each in
    # `sa` and leaves little else.
    assert electron.residuals.max() < residual_bound and quark.residuals.max() < residual_bound
    # The upper level of the electron turns one turn more than the lower over the film's steps, so its circling density
    # closes its loop.
    lower_turn, upper_turn = 2.0 * np.arcsin(0.5 * step * np.asarray(electron.levels.to_array()).ravel())
    assert abs((upper_turn - lower_turn) * n_frames * n_substeps - 2.0 * np.pi) < 1e-3
    # Both the electron and the quark keep their probability over the run.
    drift = core.inner_product(drawn[-1], drawn[-1]) - core.inner_product(drawn[0], drawn[0])   # [2] Scalar+
    assert (drift.abs() < 1e-2).all()


def pictures() -> None:
    """Draws the film of the electron beside the quark from the states `film` kept where `NUMGA_STATES` names, with
    their mass directions at the vertices made again as the scenes make them."""
    from examples.standard_model.compactified_mass import render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation

    cubical = Cubical.torus((n_grid, n_grid, n_grid))
    stored = np.load(Path(os.environ["NUMGA_STATES"]) / "compactified_mass_electron_to_baryon.npz")
    n_kept = len(stored["fermions"])
    template = MultiChain.zeros(core.context, cubical.n_elements, core.CellFermion)
    fermions = template.unpack(core.context.xp.asarray(stored["fermions"]))  # [n_kept, 2] MultiChain
    drawn = [fermions.map(lambda chain: chain[frame]) for frame in range(n_kept)]
    vertices = core.cell_coordinates(cubical, spacing)[0]                     # [V, 3]
    vertex_directions = stack((
        uniform_mass_field(len(vertices)), skyrmion_mass_field(baryon_number_scene, vertices, baryon_torus_radius, np.pi),
    ))                                                                        # [2] MassVector+[V]
    frames = render.electron_to_baryon_frames(cubical, vertex_directions, drawn, box_half, panel_px)
    save_animation(frames, "compactified_mass_electron_to_baryon" + str(stored["crash_mark"]), SMOOTH_DURATION_MS, colors=n_animation_colours)


if __name__ == "__main__":
    import sys

    {"film": film, "pictures": pictures}.get(" ".join(sys.argv[1:]), main)()
