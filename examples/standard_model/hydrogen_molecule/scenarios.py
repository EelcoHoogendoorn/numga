"""This module defines the scene parameters, initial proton and orbital trial builders, Morse potential-curve scans, and live three-channel hydrogen-molecule runs on a periodic cubical torus.

`main` scans the bare, bonding, and antibonding Morse curves, runs all three channels live in three dimensions for `n_check_frames` frames, and writes the verification chart. `film`, run as `python -m examples.standard_model.hydrogen_molecule.scenarios film`, runs all three channels for `n_cinema_frames` frames and writes the covalent-bond and bonding-versus-antibonding volumetric animations to `plots/`.
"""

from __future__ import annotations

import sys

import jax.numpy as jnp
import numpy as np

from examples.standard_model.hydrogen_molecule import core, numerical
from numga import stack
from numga.sparse import Sparse
from numga.topology import Cubical

# Three-dimensional runs: 31 vertices per axis over a box of 16 (`c4 = 0.75` compact rock-solid Skyrmion protons
# holding exact `B = 2` winding inside a bound covalent Morse well around `R_eq ~ 5.6`).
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
cinema_separations = np.array([3.6, 4.4, 5.2, 6.0, 6.8, 7.4], dtype=np.float64)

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

# Smooth 25 fps animation pacing and palette budget.
frame_duration_ms = 40
n_animation_colours = 224


def make_torus(n_grid: int, length: float) -> tuple[Cubical, tuple[float, float, float]]:
    """A periodic three-dimensional `Cubical` torus of `n_grid` vertices per axis spans box side lengths `(length, length, length)`."""
    return Cubical.torus((n_grid, n_grid, n_grid)), (length, length, length)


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
    lengths: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Periodic wrapped vertex coordinates supply scalar and three-component pion weights (`[V]`,
    `[V, 3]`) for an Atiyah-Manton hedgehog centered at `center`."""
    coords = core.site_coordinates(cubical, lengths)                          # [V, 3]
    offset = np.asarray(center, dtype=float)                                  # [3]
    periods = np.asarray(lengths, dtype=float)                                # [3]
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
    lengths: tuple[float, float, float],
) -> np.ndarray:
    """Superposing two periodic hydrogenic `1s` envelopes centered at `(-separation / 2, 0, 0)` and
    `(+separation / 2, 0, 0)` with sign `parity` gives a scalar vertex trial envelope (`[V]`)."""
    coords = core.site_coordinates(cubical, lengths)                          # [V, 3]
    lx = lengths[0]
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
    lengths: tuple[float, float, float],
) -> core.Chiral:
    """A smooth localized Atiyah-Manton hedgehog rotor centered at `center` with scale `radius`
    carries unit topological baryon charge (`Chiral+[V]`)."""
    scalar_part, pion_weights = hedgehog_profile(center, radius, cubical, lengths)
    pion_part = (core.turning_axes * jnp.asarray(pion_weights, dtype=jnp.float64)).sum(axis=-1)   # [V] Turning+
    raw = (jnp.asarray(scalar_part, dtype=jnp.float64) * core.mv.scalar() - pion_part).normalized()
    return raw.field()


def proton_pair_field(
    separation: float,
    radius: float,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> core.Chiral:
    """Multiplying two identically oriented `B = 1` hedgehog rotors placed at `(-separation / 2, 0, 0)`
    and `(+separation / 2, 0, 0)` forms a `B = 2` proton pair in a strictly repulsive zero-twist
    Skyrme channel (`Chiral+[V]`)."""
    left = single_proton_field((-0.5 * separation, 0.0, 0.0), radius, cubical, lengths)   # Chiral+[V]
    right = single_proton_field((0.5 * separation, 0.0, 0.0), radius, cubical, lengths)   # Chiral+[V]
    return (left * right).normalized()


def pair_at_separation(
    single_proton: core.Chiral,
    separation: float,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> core.Chiral:
    """Translating a relaxed `B = 1` proton to `(-separation / 2, 0, 0)` and `(+separation / 2, 0, 0)`
    and multiplying in a zero-twist repulsive channel forms a smooth `B = 2` pair (`Chiral+[V]`)."""
    left = numerical.translate(single_proton, -0.5 * separation, 0, cubical, lengths).normalized()   # Chiral+[V]
    right = numerical.translate(single_proton, 0.5 * separation, 0, cubical, lengths).normalized()   # Chiral+[V]
    return (left * right).normalized()


def boosted_proton_pair(
    separation: float,
    inward_speed: float,
    radius: float,
    params: core.MoleculeParameters,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> tuple[core.Chiral, core.Momentum]:
    """Differentiating a product trial with respect to separation yields two `B = 1` Skyrmion
    protons and their intrinsic Skyrme momentum approaching along `x` at relative speed
    `2 * inward_speed`."""
    eps = 1e-4
    initial_pair = proton_pair_field(separation, radius, cubical, lengths)    # Chiral+[V]
    closer = proton_pair_field(separation - 2.0 * inward_speed * eps, radius, cubical, lengths)
    farther = proton_pair_field(separation + 2.0 * inward_speed * eps, radius, cubical, lengths)
    time_derivative = (closer - farther) / (2.0 * eps)                        # Chiral+[V]
    initial_rate = (initial_pair.reverse() * time_derivative).restrict[2]     # Turning+[V]
    initial_momentum = core.skyrme_inertia(initial_pair, params, cubical, lengths)(initial_rate.batch()).field()
    return initial_pair, initial_momentum


def proton_pair_from_single(
    single_proton: core.Chiral,
    n_shift_cells: int,
    inward_speed: float,
    params: core.MoleculeParameters,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> tuple[core.Chiral, core.Momentum]:
    """Shifting a relaxed `B = 1` proton by `+/- n_shift_cells` along the bond axis and multiplying
    in a zero-twist repulsive channel yields a shock-free `B = 2` pair and its boosted intrinsic
    Skyrme momentum."""
    left = shift_vertices(cubical, -n_shift_cells, 0) * single_proton         # Chiral+[V]
    right = shift_vertices(cubical, n_shift_cells, 0) * single_proton         # Chiral+[V]
    chiral = (left * right).normalized()                                      # Chiral+[V]
    dx_left = numerical.spectral_partial(left, cubical, lengths, 0)           # Chiral+[V]
    dx_right = numerical.spectral_partial(right, cubical, lengths, 0)         # Chiral+[V]
    time_derivative = (-inward_speed * dx_left) * right + left * (inward_speed * dx_right)   # Chiral+[V]
    initial_rate = (chiral.reverse() * time_derivative).restrict[2]           # Turning+[V]
    return chiral, core.skyrme_inertia(chiral, params, cubical, lengths)(initial_rate.batch()).field()


def trial_molecular_orbital(
    separation: float,
    bohr_radius: float,
    parity: int,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> core.Electron:
    """Scaling the bond-aligned positive-energy rest electron by a two-center hydrogenic `1s`
    envelope and projecting onto molecular parity yields a normalized real trial orbital
    (`Electron+[V]`)."""
    envelope = jnp.asarray(orbital_envelope(separation, bohr_radius, parity, cubical, lengths), dtype=jnp.float64)
    seeded = (envelope * core.rest_seed).field()                              # Electron+[V]
    projected = core.parity_symmetry_project(seeded, float(parity), cubical)  # Electron+[V]
    return core.normalize_electron(projected, cubical, lengths)


def relax_single_proton(
    radius: float,
    params: core.MoleculeParameters,
    cubical: Cubical,
    lengths: tuple[float, float, float],
    n_steps: int,
    step_dt: float,
    damping: float,
) -> core.Chiral:
    """Damped Skyrme-Coulomb evolution relaxes a single `B = 1` hedgehog rotor into its charged ground state without initial radial breathing shock (`Chiral+[V]`)."""
    chiral = single_proton_field((0.0, 0.0, 0.0), radius, cubical, lengths)   # Chiral+[V]
    zero_rate = (0.0 * core.turning_axes.sum(axis=0))[None].broadcast_to((cubical.n_vertices,)).field()  # Turning+[V]
    single_params = core.MoleculeParameters(
        params.kappa_skyrme, params.skyrme_c4, params.pion_mass,
        params.electron_mass, params.alpha_em, 0.0, 1.0,
    )
    momentum = core.skyrme_inertia(chiral, single_params, cubical, lengths)(zero_rate.batch()).field()  # Momentum-[V]
    electron = trial_molecular_orbital(0.0, 1.0 / (params.electron_mass * max(params.alpha_em, 0.5)), 0, cubical, lengths)
    frames = list(core.coupled_evolution(chiral, momentum, electron, single_params, cubical, lengths, step_dt, n_steps, 2, damping))
    return frames[-1][0]


def morse_curve(
    single_proton: core.Chiral,
    separations: np.ndarray,
    params_h2: core.MoleculeParameters,
    cubical: Cubical,
    lengths: tuple[float, float, float],
    n_iterations_reference: int,
    n_iterations_scan: int,
) -> tuple[core.Scalar, core.Scalar, core.Scalar, core.Scalar]:
    """Scanning proton-proton separation across `separations` evaluates `E_total(R) - 2 E(^1H)` for
    bare `p + p`, bonding `sigma_g`, and antibonding `sigma_u*`, alongside the isolated `^1H` energy."""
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
    zero_momentum = core.skyrme_inertia(single_proton, params_bare_1p, cubical, lengths)(zero_rate.batch()).field()
    bohr_radius = 1.0 / (params_h2.electron_mass * params_h2.alpha_em)

    atom_trial = trial_molecular_orbital(0.0, bohr_radius, 0, cubical, lengths)
    atom_orbital, _, _ = core.solve_electron_orbital(
        single_proton, atom_trial, params_1h, 0.0, n_iterations_reference, cubical, lengths,
    )
    energy_1h, _, _, _ = core.total_energy(single_proton, zero_momentum, atom_orbital, params_1h, cubical, lengths)
    energy_1p, _, _, _ = core.total_energy(single_proton, zero_momentum, atom_orbital, params_bare_1p, cubical, lengths)

    bonding_guess = trial_molecular_orbital(float(separations[0]), bohr_radius, +1, cubical, lengths)
    antibonding_guess = trial_molecular_orbital(float(separations[0]), bohr_radius, -1, cubical, lengths)
    bare_energies, bonding_energies, antibonding_energies = [], [], []
    for separation in separations:
        proton_pair = pair_at_separation(single_proton, float(separation), cubical, lengths)
        bonding_orbital, _, _ = core.solve_electron_orbital(
            proton_pair, bonding_guess, params_h2, +1.0, n_iterations_scan, cubical, lengths,
        )
        antibonding_orbital, _, _ = core.solve_electron_orbital(
            proton_pair, antibonding_guess, params_h2, -1.0, n_iterations_scan, cubical, lengths,
        )
        bonding_guess, antibonding_guess = bonding_orbital, antibonding_orbital
        energy_bare, _, _, _ = core.total_energy(proton_pair, zero_momentum, bonding_orbital, params_bare, cubical, lengths)
        energy_bonding, _, _, _ = core.total_energy(proton_pair, zero_momentum, bonding_orbital, params_h2, cubical, lengths)
        energy_antibonding, _, _, _ = core.total_energy(proton_pair, zero_momentum, antibonding_orbital, params_h2, cubical, lengths)
        bare_energies.append(energy_bare - 2.0 * energy_1p)
        bonding_energies.append(energy_bonding - 2.0 * energy_1h)
        antibonding_energies.append(energy_antibonding - 2.0 * energy_1h)
    return stack(bare_energies), stack(bonding_energies), stack(antibonding_energies), energy_1h


def record_channel_diagnostics(
    states: list[tuple[core.Chiral, core.Momentum, core.Electron]],
    params: core.MoleculeParameters,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> tuple[core.Scalar, core.Scalar, core.Scalar, core.Scalar]:
    """Evaluating proton separation, topological baryon number, total coupled energy, and midplane
    upper-electron bridge density along `states` produces four trajectory histories."""
    mid_vertex = cubical.n_vertices // 2
    separations, baryons, energies = [], [], []
    for chiral, momentum, electron in states:
        separations.append(core.proton_separation(chiral, cubical, lengths))
        baryons.append(core.baryon_number(chiral, cubical, lengths))
        total, _, _, _ = core.total_energy(chiral, momentum, electron, params, cubical, lengths)
        energies.append(total)
    electrons = stack([electron for _, _, electron in states])                # [n_frames] Electron+[V]
    bridges = core.upper_electron_density(electrons).batch()[:, mid_vertex]   # [n_frames] Scalar+
    return stack(separations), stack(baryons), stack(energies), bridges


def three_channels(
    cubical: Cubical,
    lengths: tuple[float, float, float],
    single_proton: core.Chiral,
    n_frames: int,
):
    """Live evolution steps bare, bonding, and antibonding channels for `n_frames` frames from one pair of relaxed `single_proton`, returning the trajectories together with the two initial orbital residuals."""
    params_h2 = cinema_parameters(2.0, 2.0)
    params_bare = cinema_parameters(0.0, 2.0)
    initial_chiral, initial_momentum = proton_pair_from_single(
        single_proton, n_cinema_shift_cells, cinema_inward_speed, params_h2, cubical, lengths,
    )
    initial_separation = 2.0 * n_cinema_shift_cells * (lengths[0] / cubical.shape[0])
    bonding_trial = trial_molecular_orbital(initial_separation, cinema_bohr_radius, +1, cubical, lengths)
    antibonding_trial = trial_molecular_orbital(initial_separation, cinema_bohr_radius, -1, cubical, lengths)
    bonding_initial, _, residual_bonding = core.solve_electron_orbital(
        initial_chiral, bonding_trial, params_h2, +1.0, 25, cubical, lengths,
    )
    antibonding_initial, _, residual_antibonding = core.solve_electron_orbital(
        initial_chiral, antibonding_trial, params_h2, -1.0, 25, cubical, lengths,
    )

    bare_states, bonding_states, antibonding_states = (
        core.coupled_evolution(
            initial_chiral, initial_momentum, orbital, params, cubical, lengths,
            cinema_dt, n_cinema_substeps, n_frames, 0.0,
        )
        for orbital, params in (
            (bonding_initial, params_bare),
            (bonding_initial, params_h2),
            (antibonding_initial, params_h2),
        )
    )
    return (bare_states, bonding_states, antibonding_states), (residual_bonding, residual_antibonding)


def main() -> None:
    """This entry point scans bare `p + p`, bonding `sigma_g`, and antibonding `sigma_u*` Morse curves, runs all three channels live in three dimensions for `n_check_frames` frames, writes the verification chart and preview animations to `plots/`, and checks conservation and orbital-symmetry invariants."""
    from examples.standard_model.hydrogen_molecule import render
    from examples.util.animation import save_animation, save_figure

    cubical, lengths = make_torus(n_cinema_grid, cinema_length)
    params_h2 = cinema_parameters(2.0, 2.0)
    params_bare = cinema_parameters(0.0, 2.0)
    single_proton = relax_single_proton(
        cinema_proton_radius, cinema_parameters(1.0, 1.0), cubical, lengths, 24, 0.05, 1.5,
    )
    e_bare_rel, e_bonding_rel, e_antibonding_rel, _ = morse_curve(
        single_proton, cinema_separations, params_h2, cubical, lengths, 20, 16,
    )
    channels, (residual_bonding, residual_antibonding) = three_channels(cubical, lengths, single_proton, n_check_frames)
    bare_states, bonding_states, antibonding_states = (list(states) for states in channels)

    save_animation(
        render.covalent_bond_frames(bare_states, bonding_states, cubical, lengths),
        "hydrogen_molecule_covalent_bond", frame_duration_ms, colors=n_animation_colours,
    )
    save_animation(
        render.bonding_vs_antibonding_frames(bonding_states, antibonding_states, cubical, lengths),
        "hydrogen_molecule_bonding_vs_antibonding", frame_duration_ms, colors=n_animation_colours,
    )

    r_bare, _, _, _ = record_channel_diagnostics(bare_states, params_bare, cubical, lengths)
    r_bonding, baryon_history, energy_history, bridge_bonding = record_channel_diagnostics(
        bonding_states, params_h2, cubical, lengths,
    )
    r_antibonding, _, _, bridge_antibonding = record_channel_diagnostics(
        antibonding_states, params_h2, cubical, lengths,
    )
    rel_drift = (energy_history - energy_history[0]) / energy_history[0].abs()  # [n_check_frames] Scalar+
    times = np.arange(n_check_frames) * (cinema_dt * n_cinema_substeps)         # [n_check_frames]

    save_figure(
        render.morse_verification_figure(
            cinema_separations, e_bare_rel, e_bonding_rel, e_antibonding_rel,
            times, r_bare, r_bonding, r_antibonding,
            rel_drift, baryon_history, bridge_bonding, bridge_antibonding,
        ),
        "hydrogen_molecule_morse_curve",
    )

    # checks
    assert (e_bonding_rel < e_antibonding_rel).all()
    assert bridge_antibonding[0].abs() < 1e-12
    assert (bridge_antibonding.abs() < 1e-2 * bridge_bonding).all()
    assert (bridge_bonding > 0).all()
    assert (rel_drift.abs() < 1e-3).all()
    assert ((baryon_history - 2).abs() < 1e-2).all()
    assert residual_bonding < 1e-2
    assert residual_antibonding < 1e-2


def film() -> None:
    """This entry point runs bare, bonding, and antibonding channels live in three dimensions for `n_cinema_frames` frames, writing both comparison animations to `plots/`."""
    from itertools import tee

    from examples.standard_model.hydrogen_molecule import render
    from examples.util.animation import save_animation

    cubical, lengths = make_torus(n_cinema_grid, cinema_length)
    single_proton = relax_single_proton(
        cinema_proton_radius, cinema_parameters(1.0, 1.0), cubical, lengths, 24, 0.05, 1.5,
    )
    (bare_states, bonding_states, antibonding_states), _ = three_channels(cubical, lengths, single_proton, n_cinema_frames)
    beside_bare, beside_antibonding, wound = tee(bonding_states, 3)
    anti_for_render, anti_for_diag = tee(antibonding_states, 2)
    size = dict(panel_width=render.preview_panel_width, panel_height=render.preview_panel_height)
    drawn = zip(
        render.covalent_bond_frames(bare_states, beside_bare, cubical, lengths, **size),
        render.bonding_vs_antibonding_frames(beside_antibonding, anti_for_render, cubical, lengths, **size),
        (
            (core.baryon_number(chiral, cubical, lengths), core.proton_separation(chiral, cubical, lengths))
            for chiral, _, _ in wound
        ),
        (core.proton_separation(chiral, cubical, lengths) for chiral, _, _ in anti_for_diag),
    )
    bond_frames, versus_frames, baryon_history, sep_bonding, sep_antibonding = [], [], [], [], []
    for index, (bond_frame, versus_frame, (baryon, r_bond), r_anti) in enumerate(drawn):
        bond_frames.append(bond_frame)
        versus_frames.append(versus_frame)
        baryon_history.append(baryon)
        sep_bonding.append(float(r_bond.to_array()))
        sep_antibonding.append(float(r_anti.to_array()))
        print(
            f"frame {index + 1} of {n_cinema_frames} | R_bond={sep_bonding[-1]:.2f} R_anti={sep_antibonding[-1]:.2f} B={float(baryon.to_array()):.4f}",
            flush=True,
        )

    # checks before writing to shared plots/ so a broken run never overwrites a good animation
    assert ((stack(baryon_history) - 2).abs() < 2e-2).all()
    assert sep_antibonding[-1] > sep_bonding[-1] + 0.8
    save_animation(iter(bond_frames), "hydrogen_molecule_covalent_bond", frame_duration_ms, colors=n_animation_colours)
    save_animation(iter(versus_frames), "hydrogen_molecule_bonding_vs_antibonding", frame_duration_ms, colors=n_animation_colours)


if __name__ == "__main__":
    {"film": film}.get(" ".join(sys.argv[1:]), main)()
