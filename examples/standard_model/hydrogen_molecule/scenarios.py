"""This module defines the scene parameters, initial proton and orbital trial builders, Morse potential-curve scans, and live three-channel hydrogen-molecule runs on a periodic cubical torus.

The protons are a rotor field on the torus's vertices and the electron a cochain on its vertices, edges, faces and volumes. The Morse scan solves each orbital from a positive-energy electron at rest on the vertices, and its energies are the coupled Hamiltonian's, a static property of each separation. A live run steps the electron by the leapfrog with its potential on the time links of the space-time lattice, composed with the protons' step. It starts its electron in an exact mode of the electron's part of that step, with the protons and the potential held as they are at the start: of the solved level's exact modes, the state that travels most along the lattice's links and whose edge components span the most colour. `main` scans the bare, bonding, and antibonding Morse curves, runs all three channels live in three dimensions for `n_check_frames` frames, and writes the verification chart. `film`, run as `python -m examples.standard_model.hydrogen_molecule.scenarios film`, runs all three channels for `n_cinema_frames` frames and writes the covalent-bond and bonding-versus-antibonding volumetric animations to `plots/`. Both keep the states of their channels where `NUMGA_STATES` names, and running the module with `pictures check` or `pictures film` draws the two animations again from them. A run that stops before its last frame writes the frames it stepped under a name ending in `_crashed_f<k>of<n>`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
import os
from pathlib import Path
import sys
import traceback

import jax.numpy as jnp
import numpy as np

from examples.standard_model.hydrogen_molecule import core
from examples.util import exact_modes, staggered
from numga import stack
from numga.chains import ChainMap, MultiChain
from numga.sparse import Sparse
from numga.topology import Cubical

# Three-dimensional runs: 31 vertices per axis over a box of 16 (`c4 = 0.75` compact rock-solid Skyrmion protons
# holding `B = 2` winding inside a bound covalent Morse well around `R_eq ~ 5.6`).
n_cinema_grid = 31
cinema_length = 16.0
cinema_proton_radius = 1.20
cinema_kappa_skyrme = 0.009
cinema_skyrme_c4 = 0.75
cinema_pion_mass = 1.20
cinema_electron_mass = 0.58
cinema_alpha_em = 0.96
cinema_bohr_radius = 1.0 / (cinema_electron_mass * cinema_alpha_em)
cinema_dt = 0.08
n_cinema_substeps = 6
n_cinema_frames = 75
n_check_frames = 24
n_cinema_shift_cells = 6
cinema_inward_speed = 0.020
# Whole cells from the middle to each proton at the separations of the Morse scan.
cinema_shift_cells = np.array([3, 4, 5, 6, 7])

# Compact 9-vertex torus for fast unit-test coverage.
n_local_grid = 9
local_length = 10.0
local_proton_radius = 1.65
local_kappa_skyrme = 0.009
local_skyrme_c4 = 2.20
local_pion_mass = 0.55
local_electron_mass = 0.58
local_alpha_em = 0.96
local_bohr_radius = 1.0 / (local_electron_mass * local_alpha_em)
local_dt = 0.04
n_local_substeps = 2
n_local_frames = 6
n_local_shift_cells = 2
local_inward_speed = 0.04
local_separations = np.array([3.2, 4.0, 4.8], dtype=np.float64)

# The eigen-solve for a level's copies: its margin in states, its iterations and tolerance, and how far below the level
# its shift sits, as a share of the electron's mass.
n_guard_copies, copies_max_iter, copies_tol, copies_shift_share = 8, 40, 5e-5, 0.1
# The exact modes of the starting level: the rounds of filtering by a rollout of the held step and Rayleigh–Ritz, and the
# turns of the phase between the bonding and the antibonding level that each rollout spans.
n_exact_rounds, n_gap_turns = 2, 3.0

# Smooth 25 fps animation pacing and palette budget.
frame_duration_ms = 40
n_animation_colours = 224
# The three channels a live run steps side by side, in the order `three_channels` hands them back.
channel_names = ("bare", "bonding", "antibonding")


def make_torus(n_grid: int, length: float) -> tuple[Cubical, float]:
    """A periodic three-dimensional `Cubical` torus of `n_grid` vertices per axis spans a box of side `length`, with edges of length `length / n_grid`."""
    return Cubical.torus((n_grid, n_grid, n_grid)), length / n_grid


def cinema_parameters(n_electrons: float, nuclear_charge: float) -> core.MoleculeParameters:
    """Three-dimensional run couplings are packaged as `MoleculeParameters` for `^1H` (`1`, `1`), `H_2` (`2`, `2`), or bare `p + p` (`0`, `2`)."""
    return core.MoleculeParameters(
        kappa_skyrme=cinema_kappa_skyrme,
        skyrme_c4=cinema_skyrme_c4,
        pion_mass=cinema_pion_mass,
        electron_mass=cinema_electron_mass,
        alpha_em=cinema_alpha_em,
        n_electrons=n_electrons,
        nuclear_charge=nuclear_charge,
    )


def local_parameters(n_electrons: float, nuclear_charge: float) -> core.MoleculeParameters:
    """Compact 9-vertex coverage couplings are packaged as `MoleculeParameters`."""
    return core.MoleculeParameters(
        kappa_skyrme=local_kappa_skyrme,
        skyrme_c4=local_skyrme_c4,
        pion_mass=local_pion_mass,
        electron_mass=local_electron_mass,
        alpha_em=local_alpha_em,
        n_electrons=n_electrons,
        nuclear_charge=nuclear_charge,
    )


# --- plumbing -------------------------------------------------------------------------
def shift_vertices(cubical: Cubical, shift: int, axis: int) -> Sparse:
    """A periodic vertex permutation `Sparse` operator shifts `cubical` by `shift` grid steps along `axis`."""
    coords = cubical.coordinates.copy()                                       # [V, 3]
    coords[:, axis] = (coords[:, axis] - shift) % cubical.shape[axis]
    perm = np.ravel_multi_index(coords.T, cubical.shape)                      # [V]
    return cubical.reading(perm, 0)


def hedgehog_profile(
    center: tuple[float, float, float],
    radius: float,
    cubical: Cubical,
    spacing: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Periodic wrapped vertex coordinates supply scalar and three-component pion weights (`[V]`,
    `[V, 3]`) for an Atiyah-Manton hedgehog centered at `center`."""
    coords = core.site_coordinates(cubical, spacing)                          # [V, 3]
    offset = np.asarray(center, dtype=float)                                  # [3]
    periods = spacing * np.asarray(cubical.shape)                             # [3]
    wrapped = (coords - offset) - periods * np.round((coords - offset) / periods)  # [V, 3]
    r2 = np.sum(wrapped ** 2, axis=-1)                                        # [V]
    scale = radius * np.exp(-0.28 * r2 / (radius ** 2))                       # [V]
    denom = r2 + scale ** 2                                                   # [V]
    scalar_part = (r2 - scale ** 2) / denom                                   # [V]
    pion_weights = (2.0 * scale / denom)[:, None] * wrapped                   # [V, 3]
    return scalar_part, pion_weights


def orbital_envelope(
    separation: float,
    bohr_radius: float,
    parity: int,
    cubical: Cubical,
    spacing: float,
) -> np.ndarray:
    """Superposing two periodic hydrogenic `1s` envelopes centered at `(-separation / 2, 0, 0)` and
    `(+separation / 2, 0, 0)` with sign `parity` gives a scalar vertex trial envelope (`[V]`)."""
    coords = core.site_coordinates(cubical, spacing)                          # [V, 3]
    lx = spacing * cubical.shape[0]
    xl = coords[:, 0] + 0.5 * separation
    xr = coords[:, 0] - 0.5 * separation
    xl = xl - lx * np.round(xl / lx)
    xr = xr - lx * np.round(xr / lx)
    y2_z2 = coords[:, 1] ** 2 + coords[:, 2] ** 2 + 0.04
    rl = np.sqrt(xl ** 2 + y2_z2)                                             # [V]
    rr = np.sqrt(xr ** 2 + y2_z2)                                             # [V]
    return np.exp(-rl / bohr_radius) + parity * np.exp(-rr / bohr_radius)


# --- math -----------------------------------------------------------------------------
def single_proton_field(
    center: tuple[float, float, float],
    radius: float,
    cubical: Cubical,
    spacing: float,
) -> core.Chiral:
    """A smooth localized Atiyah-Manton hedgehog rotor centered at `center` with scale `radius`
    carries unit topological baryon charge (`Chiral+[V]`)."""
    scalar_part, pion_weights = hedgehog_profile(center, radius, cubical, spacing)
    pion_part = (core.turning_axes * jnp.asarray(pion_weights, dtype=core.context.dtype)).sum(axis=-1)   # [V] Turning+
    raw = (jnp.asarray(scalar_part, dtype=core.context.dtype) * core.mv.scalar() - pion_part).normalized()
    return raw.field()


def proton_pair_field(
    separation: float,
    radius: float,
    cubical: Cubical,
    spacing: float,
) -> core.Chiral:
    """Multiplying two identically oriented `B = 1` hedgehog rotors placed at `(-separation / 2, 0, 0)`
    and `(+separation / 2, 0, 0)` forms a `B = 2` proton pair in a strictly repulsive zero-twist
    Skyrme channel (`Chiral+[V]`)."""
    left = single_proton_field((-0.5 * separation, 0.0, 0.0), radius, cubical, spacing)   # Chiral+[V]
    right = single_proton_field((0.5 * separation, 0.0, 0.0), radius, cubical, spacing)   # Chiral+[V]
    return (left * right).normalized()


def shifted_proton_pair(
    single_proton: core.Chiral,
    n_shift_cells: int,
    cubical: Cubical,
) -> core.Chiral:
    """Shifting a relaxed `B = 1` proton by `n_shift_cells` whole cells to either side along the bond
    axis and multiplying in a zero-twist repulsive channel forms a smooth `B = 2` pair (`Chiral+[V]`)."""
    left = shift_vertices(cubical, -n_shift_cells, 0) * single_proton         # Chiral+[V]
    right = shift_vertices(cubical, n_shift_cells, 0) * single_proton         # Chiral+[V]
    return (left * right).normalized()


def boosted_proton_pair(
    separation: float,
    inward_speed: float,
    radius: float,
    params: core.MoleculeParameters,
    cubical: Cubical,
    spacing: float,
) -> tuple[core.Chiral, core.Momentum]:
    """Differentiating a product trial with respect to separation yields two `B = 1` Skyrmion
    protons and their intrinsic Skyrme momentum approaching along `x` at relative speed
    `2 * inward_speed`."""
    eps = 1e-4
    initial_pair = proton_pair_field(separation, radius, cubical, spacing)    # Chiral+[V]
    closer = proton_pair_field(separation - 2.0 * inward_speed * eps, radius, cubical, spacing)
    farther = proton_pair_field(separation + 2.0 * inward_speed * eps, radius, cubical, spacing)
    time_derivative = (closer - farther) / (2.0 * eps)                        # Chiral+[V]
    initial_rate = (initial_pair.reverse() * time_derivative).restrict[2]     # Turning+[V]
    initial_momentum = core.skyrme_inertia(initial_pair, params, cubical, spacing)(initial_rate.batch()).field()
    return initial_pair, initial_momentum


def proton_pair_from_single(
    single_proton: core.Chiral,
    n_shift_cells: int,
    inward_speed: float,
    params: core.MoleculeParameters,
    cubical: Cubical,
    spacing: float,
) -> tuple[core.Chiral, core.Momentum]:
    """Shifting a relaxed `B = 1` proton by `+/- n_shift_cells` along the bond axis and multiplying
    in a zero-twist repulsive channel yields a shock-free `B = 2` pair and its boosted intrinsic
    Skyrme momentum."""
    left = shift_vertices(cubical, -n_shift_cells, 0) * single_proton         # Chiral+[V]
    right = shift_vertices(cubical, n_shift_cells, 0) * single_proton         # Chiral+[V]
    chiral = (left * right).normalized()                                      # Chiral+[V]
    along_bond = core.central_difference_operators(cubical, spacing)[0]       # Scalar+[V <- V]
    time_derivative = (-inward_speed * (along_bond * left)) * right + left * (inward_speed * (along_bond * right))   # Chiral+[V]
    initial_rate = (chiral.reverse() * time_derivative).restrict[2]           # Turning+[V]
    return chiral, core.skyrme_inertia(chiral, params, cubical, spacing)(initial_rate.batch()).field()


def trial_molecular_orbital(
    separation: float,
    bohr_radius: float,
    parity: int,
    cubical: Cubical,
    spacing: float,
) -> MultiChain:
    """A positive-energy electron at rest on the vertices under a two-center hydrogenic `1s`
    envelope, projected onto molecular parity, is a normalized trial orbital on the cells of
    `cubical` (`MultiChain`)."""
    envelope = jnp.asarray(orbital_envelope(separation, bohr_radius, parity, cubical, spacing), dtype=core.context.dtype)
    empty = MultiChain.zeros(core.context, cubical.n_elements, core.Electron)
    seeded = MultiChain((envelope * core.at_rest).field(), empty[1], empty[2], empty[3])
    projected = core.parity_symmetry_project(seeded, float(parity), cubical)
    return core.normalize_electron(projected, cubical, spacing)


def displayed_orbital(
    chiral: core.Chiral,
    standing: MultiChain,
    energy: core.Scalar,
    gap: float,
    parity: int,
    params: core.MoleculeParameters,
    cubical: Cubical,
    spacing: float,
    step_dt: float,
    readings: Callable[[MultiChain], np.ndarray],
    seed: int,
) -> MultiChain:
    """Of the level of the solved orbital `standing` of `energy`, in the potential of the protons `chiral` and of its
    partner electron held as they are, the exact modes of the electron's part of a step of `advance_coupled` of size
    `step_dt` (`core.held_potential_step`), and of those the normalized state that travels most along the lattice's
    links, and among those the one whose shown `readings` span the most colour with the steadiest brightness
    (`MultiChain`). The level's copies, of `parity` under
    inversion, are solved from random even elements on every cell under the envelope of `standing`, and each rollout
    spans `n_gap_turns` turns of the phase between the level and the nearest other level, `gap` away in energy."""
    _, _, phi_nuclear, phi_electron = core.coupled_potentials(chiral, standing, params.nuclear_charge, cubical, spacing)
    partner_weight = max(params.n_electrons - 1.0, 0.0)
    well = cubical.vertex_average(MultiChain(-params.alpha_em * (phi_nuclear + partner_weight * phi_electron)))
    hamiltonian = core.free_hamiltonian(cubical, spacing, params.electron_mass) + well

    rng = np.random.default_rng(seed)
    envelope = cubical.vertex_average(MultiChain(core.vertex_densities(cubical, standing).square_root()))
    n_seeds = core.n_copies + n_guard_copies
    noise = MultiChain(*(
        core.mv(core.Electron, rng.normal(size=(n_seeds, n_cells, *core.Electron.structural_shape))).field()
        for n_cells in cubical.n_elements
    ))                                                                        # [n_seeds] MultiChain
    copies = core.level_copies(
        hamiltonian, cubical, spacing, params.electron_mass, float(energy.to_array()) - copies_shift_share * params.electron_mass,
        float(parity), envelope * noise, core.n_copies, copies_max_iter, copies_tol,
    )
    # Each copy's energy as the Hamiltonian reads it.
    energies = (core.electron_duality(copies) & hamiltonian(copies)).select[0] / (core.electron_duality(copies) & copies).select[0]
    split = ChainMap.parity(cubical.n_elements) * (core.mv.t * core.Electron * core.mv.t.inverse())
    stepped = core.held_potential_step(params, cubical, spacing, well, step_dt)
    n_filter = int(np.ceil(n_gap_turns * 2.0 * np.pi / (gap * step_dt)))
    found, modes, residuals = exact_modes.step_modes(copies, energies, stepped, split, core.mv.sa, step_dt, n_filter, n_exact_rounds)
    print(f"exact modes of the level at {float(energy.to_array()):.5f}: rollouts of {n_filter} steps, energies {found.min().to_array()} to {found.max().to_array()}, largest residual {residuals.max().to_array()}", flush=True)
    shown = staggered.displayed_state(modes, core.mv.sa, readings, cubical, True)
    return core.normalize_electron(shown, cubical, spacing)


def relax_single_proton(
    radius: float,
    params: core.MoleculeParameters,
    cubical: Cubical,
    spacing: float,
    n_steps: int,
    step_dt: float,
    damping: float,
) -> core.Chiral:
    """Damped Skyrme-Coulomb evolution relaxes a single `B = 1` hedgehog rotor into its charged ground state without initial radial breathing shock (`Chiral+[V]`)."""
    chiral = single_proton_field((0.0, 0.0, 0.0), radius, cubical, spacing)   # Chiral+[V]
    zero_rate = (0.0 * core.turning_axes.sum(axis=0))[None].broadcast_to((cubical.n_vertices,)).field()  # Turning+[V]
    single_params = core.MoleculeParameters(
        params.kappa_skyrme, params.skyrme_c4, params.pion_mass,
        params.electron_mass, params.alpha_em, 0.0, 1.0,
    )
    momentum = core.skyrme_inertia(chiral, single_params, cubical, spacing)(zero_rate.batch()).field()  # Momentum-[V]
    electron = trial_molecular_orbital(0.0, 1.0 / (params.electron_mass * max(params.alpha_em, 0.5)), 0, cubical, spacing)
    frames = list(core.coupled_evolution(chiral, momentum, electron, single_params, cubical, spacing, step_dt, n_steps, 2, damping))
    return frames[-1][0]


def morse_curve(
    single_proton: core.Chiral,
    shift_cells: np.ndarray,
    params_h2: core.MoleculeParameters,
    cubical: Cubical,
    spacing: float,
    n_iterations_reference: int,
    n_iterations_scan: int,
) -> tuple[core.Scalar, core.Scalar, core.Scalar, core.Scalar]:
    """Scanning proton-proton separation `R` across `shift_cells` whole cells to either side of the
    middle evaluates `E_total(R) - 2 E(^1H)` for bare `p + p`, bonding `sigma_g`, and antibonding
    `sigma_u*`, alongside the isolated `^1H` energy."""
    params_1h = core.MoleculeParameters(
        params_h2.kappa_skyrme, params_h2.skyrme_c4, params_h2.pion_mass,
        params_h2.electron_mass, params_h2.alpha_em, 1.0, 1.0,
    )
    params_bare = core.MoleculeParameters(
        params_h2.kappa_skyrme, params_h2.skyrme_c4, params_h2.pion_mass,
        params_h2.electron_mass, params_h2.alpha_em, 0.0, 2.0,
    )
    params_bare_1p = core.MoleculeParameters(
        params_h2.kappa_skyrme, params_h2.skyrme_c4, params_h2.pion_mass,
        params_h2.electron_mass, params_h2.alpha_em, 0.0, 1.0,
    )
    zero_rate = (0.0 * core.turning_axes.sum(axis=0))[None].broadcast_to((cubical.n_vertices,)).field()
    zero_momentum = core.skyrme_inertia(single_proton, params_bare_1p, cubical, spacing)(zero_rate.batch()).field()
    bohr_radius = 1.0 / (params_h2.electron_mass * params_h2.alpha_em)

    atom_trial = trial_molecular_orbital(0.0, bohr_radius, 0, cubical, spacing)
    atom_orbital, _, _ = core.solve_electron_orbital(
        single_proton, atom_trial, params_1h, 0.0, n_iterations_reference, cubical, spacing,
    )
    energy_1h, _, _, _ = core.total_energy(single_proton, zero_momentum, atom_orbital, params_1h, cubical, spacing)
    energy_1p, _, _, _ = core.total_energy(single_proton, zero_momentum, atom_orbital, params_bare_1p, cubical, spacing)

    closest = 2.0 * float(shift_cells[0]) * spacing
    bonding_guess = trial_molecular_orbital(closest, bohr_radius, +1, cubical, spacing)
    antibonding_guess = trial_molecular_orbital(closest, bohr_radius, -1, cubical, spacing)
    bare_energies, bonding_energies, antibonding_energies = [], [], []
    for n_shift_cells in shift_cells:
        proton_pair = shifted_proton_pair(single_proton, int(n_shift_cells), cubical)
        bonding_orbital, _, _ = core.solve_electron_orbital(
            proton_pair, bonding_guess, params_h2, +1.0, n_iterations_scan, cubical, spacing,
        )
        antibonding_orbital, _, _ = core.solve_electron_orbital(
            proton_pair, antibonding_guess, params_h2, -1.0, n_iterations_scan, cubical, spacing,
        )
        bonding_guess, antibonding_guess = bonding_orbital, antibonding_orbital
        energy_bare, _, _, _ = core.total_energy(proton_pair, zero_momentum, bonding_orbital, params_bare, cubical, spacing)
        energy_bonding, _, _, _ = core.total_energy(proton_pair, zero_momentum, bonding_orbital, params_h2, cubical, spacing)
        energy_antibonding, _, _, _ = core.total_energy(proton_pair, zero_momentum, antibonding_orbital, params_h2, cubical, spacing)
        bare_energies.append(energy_bare - 2.0 * energy_1p)
        bonding_energies.append(energy_bonding - 2.0 * energy_1h)
        antibonding_energies.append(energy_antibonding - 2.0 * energy_1h)
    return stack(bare_energies), stack(bonding_energies), stack(antibonding_energies), energy_1h


def binding_well(
    separations: np.ndarray,
    bonding: core.Scalar,
    antibonding: core.Scalar,
) -> tuple[float, core.Scalar, bool]:
    """Return the sampled separation of least bonding energy, the energy there relative to
    two isolated atoms and whether the two curves show a well in the bonding channel alone.
    The minimum must lie below both endpoints and below the dissociation threshold. The
    antibonding channel stays above that threshold at the sampled separations.
    """
    min_index = int(bonding.argmin())
    minimum = bonding[min_index]                                              # [] Scalar+
    has_interior_minimum = (
        0 < min_index < len(separations) - 1
        and bool(minimum < bonding[0])
        and bool(minimum < bonding[-1])
    )
    is_bound = (
        has_interior_minimum and bool(minimum < 0)
        and bool((bonding < antibonding).all()) and bool((antibonding > 0).all())
    )
    return float(separations[min_index]), minimum, is_bound


def record_channel_diagnostics(
    states: list[tuple[core.Chiral, core.Momentum, MultiChain]],
    params: core.MoleculeParameters,
    cubical: Cubical,
    spacing: float,
) -> tuple[core.Scalar, core.Scalar, core.Scalar]:
    """Evaluating proton separation, topological baryon number, and total coupled energy along
    `states` produces three trajectory histories."""
    separations, baryons, energies = [], [], []
    for chiral, momentum, electron in states:
        separations.append(core.proton_separation(chiral, cubical, spacing))
        baryons.append(core.baryon_number(chiral, cubical, spacing))
        total, _, _, _ = core.total_energy(chiral, momentum, electron, params, cubical, spacing)
        energies.append(total)
    return stack(separations), stack(baryons), stack(energies)


def three_channels(
    cubical: Cubical,
    spacing: float,
    single_proton: core.Chiral,
    n_frames: int,
    readings: Callable[[MultiChain], np.ndarray],
):
    """Live evolution steps bare, bonding, and antibonding channels for `n_frames` frames from one pair of relaxed `single_proton`, returning the trajectories together with the two initial orbital residuals. Each electron starts in the exact mode of its level that `displayed_orbital` picks by its shown `readings`."""
    params_h2 = cinema_parameters(2.0, 2.0)
    params_bare = cinema_parameters(0.0, 2.0)
    initial_chiral, initial_momentum = proton_pair_from_single(
        single_proton, n_cinema_shift_cells, cinema_inward_speed, params_h2, cubical, spacing,
    )
    initial_separation = 2.0 * n_cinema_shift_cells * spacing
    bonding_trial = trial_molecular_orbital(initial_separation, cinema_bohr_radius, +1, cubical, spacing)
    antibonding_trial = trial_molecular_orbital(initial_separation, cinema_bohr_radius, -1, cubical, spacing)
    bonding_standing, bonding_energy, residual_bonding = core.solve_electron_orbital(
        initial_chiral, bonding_trial, params_h2, +1.0, 25, cubical, spacing,
    )
    antibonding_standing, antibonding_energy, residual_antibonding = core.solve_electron_orbital(
        initial_chiral, antibonding_trial, params_h2, -1.0, 25, cubical, spacing,
    )
    # The bonding and the antibonding level are each other's nearest solved level.
    gap = float((antibonding_energy - bonding_energy).abs().to_array())
    bonding_initial = displayed_orbital(
        initial_chiral, bonding_standing, bonding_energy, gap, +1, params_h2, cubical, spacing, cinema_dt, readings, 7,
    )
    antibonding_initial = displayed_orbital(
        initial_chiral, antibonding_standing, antibonding_energy, gap, -1, params_h2, cubical, spacing, cinema_dt, readings, 7,
    )

    bare_states, bonding_states, antibonding_states = (
        core.coupled_evolution(
            initial_chiral, initial_momentum, orbital, params, cubical, spacing,
            cinema_dt, n_cinema_substeps, n_frames, 0.0,
        )
        for orbital, params in (
            (bonding_initial, params_bare),
            (bonding_initial, params_h2),
            (antibonding_initial, params_h2),
        )
    )
    return (
        (bare_states, bonding_states, antibonding_states), (residual_bonding, residual_antibonding),
    )


# --- plumbing -------------------------------------------------------------------------
def recorded_frames(
    channels: tuple[Iterator[tuple[core.Chiral, core.Momentum, MultiChain]], ...],
    n_frames: int,
) -> tuple[list[tuple[tuple[core.Chiral, core.Momentum, MultiChain], ...]], str]:
    """This helper steps `channels` side by side and keeps the states of every frame. A run that
    raises, or whose protons leave the finite numbers, before `n_frames` hands back the frames it
    stepped together with the mark `_crashed_f<k>of<n>` for the names of its pictures."""
    frames = []
    try:
        for states in zip(*channels):
            if not all(bool(chiral.scalar_norm_squared().isfinite().all()) for chiral, _, _ in states):
                print(f"the protons left the finite numbers at frame {len(frames) + 1} of {n_frames}", flush=True)
                break
            frames.append(states)
            print(f"frame {len(frames)} of {n_frames}", flush=True)
    except Exception:
        print(f"the run raised at frame {len(frames) + 1} of {n_frames}", flush=True)
        traceback.print_exc()
    return frames, "" if len(frames) == n_frames else f"_crashed_f{len(frames)}of{n_frames}"


def main() -> None:
    """This entry point scans bare `p + p`, bonding `sigma_g`, and antibonding `sigma_u*` Morse curves, runs all three channels live in three dimensions for `n_check_frames` frames, writes the verification chart and preview animations to `plots/`, and checks conservation and orbital-symmetry invariants."""
    from examples.standard_model.hydrogen_molecule import render
    from examples.util.animation import save_figure

    cubical, spacing = make_torus(n_cinema_grid, cinema_length)
    params_h2 = cinema_parameters(2.0, 2.0)
    params_bare = cinema_parameters(0.0, 2.0)
    single_proton = relax_single_proton(
        cinema_proton_radius, cinema_parameters(1.0, 1.0), cubical, spacing, 24, 0.05, 1.5,
    )
    e_bare_rel, e_bonding_rel, e_antibonding_rel, _ = morse_curve(
        single_proton, cinema_shift_cells, params_h2, cubical, spacing, 20, 16,
    )
    channels, (residual_bonding, residual_antibonding) = three_channels(
        cubical, spacing, single_proton, n_check_frames, lambda electron: render.edge_readings(electron, cubical, 1),
    )
    frames, crash_mark = recorded_frames(channels, n_check_frames)
    bare_states, bonding_states, antibonding_states = (list(states) for states in zip(*frames))
    keep(frames, crash_mark, "check")
    pictures("check")
    assert not crash_mark

    r_bare, _, _ = record_channel_diagnostics(bare_states, params_bare, cubical, spacing)
    r_bonding, baryon_history, energy_history = record_channel_diagnostics(bonding_states, params_h2, cubical, spacing)
    r_antibonding, _, _ = record_channel_diagnostics(antibonding_states, params_h2, cubical, spacing)
    # The density of each electron's positive-energy part at the middle of the bond.
    bridge_bonding, bridge_antibonding = (
        np.array([render.middle_density(core.positive_energy_part(cubical, electron), cubical) for _, _, electron in states])
        for states in (bonding_states, antibonding_states)
    )                                                                           # [n_check_frames], [n_check_frames]
    rel_drift = (energy_history - energy_history[0]) / energy_history[0].abs()  # [n_check_frames] Scalar+
    times = np.arange(n_check_frames) * (cinema_dt * n_cinema_substeps)         # [n_check_frames]
    separations = 2.0 * cinema_shift_cells * spacing                            # [n_separations]

    save_figure(
        render.morse_verification_figure(
            separations, e_bare_rel, e_bonding_rel, e_antibonding_rel,
            times, r_bare, r_bonding, r_antibonding,
            rel_drift, baryon_history, bridge_bonding, bridge_antibonding,
        ),
        "hydrogen_molecule_morse_curve",
    )

    # checks
    separation, minimum, is_bound = binding_well(separations, e_bonding_rel, e_antibonding_rel)
    assert is_bound, (separation, minimum, e_bonding_rel, e_antibonding_rel)
    assert bridge_antibonding[0] < 1e-12
    assert (bridge_antibonding < 1e-2 * bridge_bonding).all()
    assert (bridge_bonding > 0).all()
    assert (rel_drift.abs() < 1e-3).all()
    assert ((baryon_history - 2).abs() < 5e-2).all()
    assert residual_bonding < 1e-2
    assert residual_antibonding < 1e-2


def film() -> None:
    """This entry point runs bare, bonding, and antibonding channels live in three dimensions for `n_cinema_frames` frames, writing both comparison animations to `plots/`."""
    from examples.standard_model.hydrogen_molecule import render

    cubical, spacing = make_torus(n_cinema_grid, cinema_length)
    single_proton = relax_single_proton(
        cinema_proton_radius, cinema_parameters(1.0, 1.0), cubical, spacing, 24, 0.05, 1.5,
    )
    channels, _ = three_channels(
        cubical, spacing, single_proton, n_cinema_frames, lambda electron: render.edge_readings(electron, cubical, 1),
    )
    frames, crash_mark = recorded_frames(channels, n_cinema_frames)
    bare_states, bonding_states, antibonding_states = (list(states) for states in zip(*frames))
    keep(frames, crash_mark, "film")
    pictures("film")
    assert not crash_mark

    # checks
    baryon_history = stack([core.baryon_number(chiral, cubical, spacing) for chiral, _, _ in bonding_states])
    assert ((baryon_history - 2).abs() < 5e-2).all()
    r_bonding = core.proton_separation(bonding_states[-1][0], cubical, spacing)
    r_antibonding = core.proton_separation(antibonding_states[-1][0], cubical, spacing)
    assert r_antibonding > r_bonding + 0.8


def keep(frames: list[tuple[tuple[core.Chiral, core.Momentum, MultiChain], ...]], crash_mark: str, run: str) -> None:
    """Keeps the states of every frame of the three channels (`recorded_frames`), the protons' rotor field and momentum
    and the electron on the cells, where `NUMGA_STATES` names, under the name of the `run`, so that `pictures` draws
    them again without a rerun."""
    kept = {}
    for channel, states in zip(channel_names, zip(*frames)):
        kept[f"{channel}_chiral"] = np.stack([np.asarray(MultiChain(chiral).pack()) for chiral, _, _ in states])
        kept[f"{channel}_momentum"] = np.stack([np.asarray(MultiChain(momentum).pack()) for _, momentum, _ in states])
        kept[f"{channel}_electron"] = np.stack([np.asarray(electron.pack()) for _, _, electron in states])
    np.savez(Path(os.environ["NUMGA_STATES"]) / f"hydrogen_molecule_{run}.npz", crash_mark=crash_mark, **kept)


def pictures(run: str) -> None:
    """Draws the covalent-bond and the bonding-versus-antibonding animations from the states of the three channels
    kept under the name of the `run` (`keep`), `check` (`main`) or `film`, with the panels at the size that entry point
    draws them."""
    from examples.standard_model.hydrogen_molecule import render
    from examples.util.animation import save_animation

    cubical, spacing = make_torus(n_cinema_grid, cinema_length)
    stored = np.load(Path(os.environ["NUMGA_STATES"]) / f"hydrogen_molecule_{run}.npz")
    xp = core.context.xp
    protons = MultiChain.zeros(core.context, (cubical.n_vertices,), core.Chiral)
    momenta = MultiChain.zeros(core.context, (cubical.n_vertices,), core.Momentum)
    electrons = MultiChain.zeros(core.context, cubical.n_elements, core.Electron)
    n_kept = len(stored["bonding_electron"])
    channels = []
    for channel in channel_names:
        chiral = protons.unpack(xp.asarray(stored[f"{channel}_chiral"]))[0]   # [n_kept] Chiral+[V]
        momentum = momenta.unpack(xp.asarray(stored[f"{channel}_momentum"]))[0]   # [n_kept] Momentum-[V]
        electron = electrons.unpack(xp.asarray(stored[f"{channel}_electron"]))   # [n_kept] MultiChain
        channels.append([(chiral[frame], momentum[frame], electron.map(lambda chain: chain[frame])) for frame in range(n_kept)])
    bare_states, bonding_states, antibonding_states = channels
    size = {
        "check": dict(panel_width=render.notebook_panel_width, panel_height=render.notebook_panel_height),
        "film": dict(panel_width=render.preview_panel_width, panel_height=render.preview_panel_height),
    }[run]
    crash_mark = str(stored["crash_mark"])
    save_animation(
        render.covalent_bond_frames(bare_states, bonding_states, cubical, spacing, **size),
        "hydrogen_molecule_covalent_bond" + crash_mark, frame_duration_ms, colors=n_animation_colours,
    )
    save_animation(
        render.bonding_vs_antibonding_frames(bonding_states, antibonding_states, cubical, spacing, **size),
        "hydrogen_molecule_bonding_vs_antibonding" + crash_mark, frame_duration_ms, colors=n_animation_colours,
    )


if __name__ == "__main__":
    {"film": film, "pictures check": lambda: pictures("check"), "pictures film": lambda: pictures("film")}.get(" ".join(sys.argv[1:]), main)()
