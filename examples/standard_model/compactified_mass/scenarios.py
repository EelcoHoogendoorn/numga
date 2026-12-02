"""This module defines scenarios, field constructors, and entry points for a fermion whose mass is a direction on a compact sphere.

Running `python -m examples.standard_model.compactified_mass.scenarios` draws the energy of a free fermion against its momentum for several directions of the mass (`plots/compactified_mass_relation.png`) and the levels of a quark as a Skyrmion wound into the mass's direction grows, for windings of one, minus one, and none (`plots/compactified_mass_spectral_flow.png`). The sign of those levels is read by `core.chiral_phase`, so they are solved with the whole even field on the vertices of a periodic cubical torus. Running it with `film` steps an electron bound in a well of potential, its mass along `s`, beside a quark bound by a doubly wound mass direction, both held on the cells of the torus and stepped by the staggered leapfrog (`plots/compactified_mass_electron_to_baryon.gif`). A run that stops before its last frame writes the frames it stepped under a name ending in `_crashed_f<k>of<n>`.
"""

from __future__ import annotations

from collections.abc import Iterator
import traceback
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from examples.standard_model.compactified_mass import core
from numga import stack, where
from numga.chains import ChainMap, MultiChain
from numga.topology import Cubical

# Torus grid, fermion mass, and spectral-flow sweep parameters.
n_grid = 11
box_length = 6.6
box_half = box_length / 2
box_lengths = (box_length, box_length, box_length)
spacing = box_length / n_grid
fermion_mass = 1.6
n_mr_points = 9
sweep_radii = np.linspace(0.35, 1.85, n_mr_points)                            # [n_mr_points]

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

# Animation pacing: 75 frames at 40 ms/frame (3.0 s smooth 25 fps forward loop) at 604x300 px, over one turn of the
# electron's circling on the cells of this torus.
n_frames = 75
total_time = 18.2
n_substeps = 4
panel_px = 300
n_animation_colours = 240

zero_potential = 0.0 * core.mv.t                                              # [] SpacetimeVector+


class BoundFermion(NamedTuple):
    """This record stores the mass direction and the potential energy that bind a fermion, on the cells of every grade, the Hamiltonian they make, and the state the fermion starts from."""

    mass_direction: MultiChain
    well: MultiChain
    hamiltonian: ChainMap
    fermion: MultiChain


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


def even_seed_modes(cubical: Cubical, n_modes: int, seed: int) -> core.Fermion:
    """This deterministic initial mode block (`[n_modes] Fermion+[V]`) holds independent normal
    coefficients on every blade of the even field at every vertex of `cubical`."""
    rng = np.random.default_rng(seed)
    coefficients = rng.normal(size=(n_modes, cubical.n_vertices) + core.Fermion.structural_shape)
    return core.mv(core.Fermion, jnp.asarray(coefficients, dtype=jnp.float64)).field()


def seed_block(coordinates: tuple[np.ndarray, ...], width: float, n_seeds: int, seed: int) -> MultiChain:
    """Random even elements on every cell under a Gaussian envelope of `width` about the torus's middle
    (`[n_seeds] MultiChain`) start an eigen-solve in every component of the field; `coordinates`
    (`[N[k], 3]` for each grade `k`) locate the middles of the cells."""
    rng = np.random.default_rng(seed)
    chains = []
    for centres in coordinates:
        envelope = np.exp(-0.5 * (centres ** 2).sum(axis=-1) / width ** 2)    # [N[grade]]
        noise = rng.normal(size=(n_seeds, len(centres)) + core.CellFermion.structural_shape)
        chains.append(core.mv(core.CellFermion, jnp.asarray(envelope[:, None] * noise, dtype=jnp.float64)).field())
    return MultiChain(*chains)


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
def electron_well_scene(cubical: Cubical, spacing: float, mass: float) -> BoundFermion:
    """An electron of `mass`, its mass along `s`, bound in a smooth electrostatic well with an axial
    magnetic potential on the cells of `cubical`, starting as the superposition of a state of its
    lowest level and a state of an excited level whose density circles most strongly."""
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
    energies, states, _ = core.fermion_levels(hamiltonian, cubical, spacing, mass, seeds, n_target, 80, 5e-4, 5e-3)
    levels = [level for level in degenerate_levels(energies, level_tolerance * mass) if energies[level].min() > 0.0]
    lowest = energies[levels[0]].mean()                                       # [] Scalar+
    lower_levels = [level for level in levels if energies[level].mean() < lowest + 0.05 * mass]
    upper_levels = [
        level for level in levels
        if energies[level].mean() >= lowest + 0.12 * mass and energies[level].mean() < 0.96 * mass
    ]
    # Of every pair of a low and an excited level and both senses, the superposition whose dipole circles most strongly.
    candidates = [
        core.orbiting_superposition(
            states.map(lambda chain: chain[lower]), states.map(lambda chain: chain[upper]), places, sense, 0.72, 0.69,
        )
        for lower in lower_levels for upper in upper_levels for sense in (1, -1)
    ]
    electron, _ = max(candidates, key=lambda candidate: candidate[1])
    return BoundFermion(mass_direction, well, hamiltonian, electron)


def baryon_torus_scene(cubical: Cubical, spacing: float, mass: float) -> tuple[BoundFermion, core.Scalar]:
    """A quark of `mass` bound by a doubly wound toroidal mass direction on the cells of `cubical`,
    starting as a circulating superposition of a state of its lowest level above zero and a state of
    an excited level, with the winding of the mass direction through each cube (`Scalar+[C]`)."""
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
    energies, states, _ = core.fermion_levels(hamiltonian, cubical, spacing, mass, seeds, n_target, 80, 5e-4, 5e-3)
    # Without a potential every level has a partner of opposite energy; the quark is read on those that turn one way.
    levels = [level for level in degenerate_levels(energies, level_tolerance * mass) if energies[level].min() > 0.0]
    valence = levels[0]
    excited = next(
        level for level in levels
        if energies[level].mean() > energies[valence].mean() + 0.25 * mass and energies[level].mean() < 0.85 * mass
    )
    quark, _ = core.orbiting_superposition(
        states.map(lambda chain: chain[valence]), states.map(lambda chain: chain[excited]), places, 1, 0.76, 0.65,
    )
    return BoundFermion(mass_direction, free, hamiltonian, quark), winding


def spectral_flow_sweep(
    cubical: Cubical,
    lengths: tuple[float, ...],
    mass: float,
    radii: np.ndarray,
) -> tuple[np.ndarray, core.Scalar, core.Scalar, core.Scalar, core.Scalar, core.Scalar, core.Scalar]:
    """This radius sweep evaluates bound levels across `M R` for `B = +1`, its `B = -1` spatial
    mirror, and a topologically trivial `B = 0` pion lump, with the whole even field on the vertices
    of `cubical` and the sign of each level read by `core.chiral_phase`."""
    # The valence state and the three states of the level below it, in a block with room for two more.
    n_b1_target = 4 * core.n_copies
    n_b1_modes = n_b1_target + 2 * core.n_copies
    # One level nearest zero energy, in a block of twice its states.
    n_valence_modes = 2 * core.n_copies
    mr_values = mass * radii                                                  # [n_radii]
    coordinates = core.site_coordinates(cubical, lengths)                     # [V, 3]

    # Sweep one topological branch at a time so each compiled XLA solver graph is reused across all radii.
    warm_b1 = even_seed_modes(cubical, n_b1_modes, 7)                         # [n_b1_modes] Fermion+[V]
    b1_valence, b1_excited = [], []
    for radius in radii:
        n_b1 = skyrmion_mass_field(1, coordinates, float(radius), np.pi)
        e1_raw, m1_raw, r1, mn1 = core.solve_compactified_modes(
            n_b1, mass, cubical, lengths, zero_potential, warm_b1, 0.0, n_b1_target, 5e-4, 80,
        )
        valid1 = (mn1 > 0.5) & (r1 < 5e-3)                                    # [...]
        ord1 = where(valid1, e1_raw.abs(), 1e9 * core.mv.scalar()).argsort()  # [...]
        warm_b1 = m1_raw[ord1[:n_b1_modes]]                                   # [n_b1_modes] Fermion+[V]
        e1 = e1_raw[valid1] / mass                                            # [...] Scalar+
        bound = [level for level in degenerate_levels(e1, 0.03) if e1[level].mean().abs() < 0.99]
        # A level of one state holds `core.n_copies` modes, and a level of several states more.
        singlets = [e1[level].mean() for level in bound if len(level) <= core.n_copies]
        if singlets:
            singlet_vals = stack(singlets)                                    # [...] Scalar+
            val = singlet_vals[int(singlet_vals.abs().argmin())]              # [] Scalar+
        else:
            val = e1[int(e1.abs().argmin())]                                  # [] Scalar+
        multiplets = [e1[level].mean() for level in bound if len(level) > core.n_copies]
        below = [ev for ev in multiplets if ev < val - 0.04]
        exc = below[-1] if below else -1.0 * core.mv.scalar()
        b1_valence.append(val)
        b1_excited.append(exc)

    # Spatial x-mirror B = -1 Skyrmion and topologically trivial B = 0 lump share one solver graph.
    warm_bm1 = even_seed_modes(cubical, n_valence_modes, 7)                   # [n_valence_modes] Fermion+[V]
    bm1_valence = []
    for radius in radii:
        n_bm1 = skyrmion_mass_field(-1, coordinates, float(radius), np.pi)
        em1_raw, mm1_raw, rm1, mnm1 = core.solve_compactified_modes(
            n_bm1, mass, cubical, lengths, zero_potential, warm_bm1, 0.0, core.n_copies, 5e-4, 80,
        )
        valid_m1 = (mnm1 > 0.5) & (rm1 < 5e-3)
        ord_m1 = where(valid_m1, em1_raw.abs(), 1e9 * core.mv.scalar()).argsort()
        warm_bm1 = mm1_raw[ord_m1[:n_valence_modes]]
        em1 = em1_raw[valid_m1] / mass
        bm1_valence.append(em1[int(em1.abs().argmin())])

    warm_b0 = even_seed_modes(cubical, n_valence_modes, 7)                    # [n_valence_modes] Fermion+[V]
    b0_upper, b0_lower = [], []
    for radius in radii:
        n_b0 = skyrmion_mass_field(0, coordinates, float(radius), np.pi)
        e0_raw, m0_raw, r0_res, mn0 = core.solve_compactified_modes(
            n_b0, mass, cubical, lengths, zero_potential, warm_b0, 0.0, core.n_copies, 5e-4, 80,
        )
        valid_0 = (mn0 > 0.5) & (r0_res < 5e-3)
        ord_0 = where(valid_0, e0_raw.abs(), 1e9 * core.mv.scalar()).argsort()
        warm_b0 = m0_raw[ord_0[:n_valence_modes]]
        e0 = e0_raw[valid_0] / mass
        pos0 = e0 > 0.0
        neg0 = e0 < 0.0
        b0_upper.append(e0[pos0].min() if np.any(pos0) else 1.0 * core.mv.scalar())
        b0_lower.append(e0[neg0].max() if np.any(neg0) else -1.0 * core.mv.scalar())

    b1_arr = stack(b1_valence)                                                # [n_radii] Scalar+
    cross_idx = int(np.flatnonzero((b1_arr[:-1] * b1_arr[1:]) <= 0.0)[0])
    y0, y1 = b1_arr[cross_idx], b1_arr[cross_idx + 1]                         # [] Scalar+, [] Scalar+
    mr_crossing = mr_values[cross_idx] + (-y0) * (mr_values[cross_idx + 1] - mr_values[cross_idx]) / (y1 - y0)
    return (
        mr_values,
        b1_arr,
        stack(b1_excited),
        stack(bm1_valence),
        stack(b0_upper),
        stack(b0_lower),
        mr_crossing,
    )


def unitary_comparison_run(
    cubical: Cubical,
    electron: BoundFermion,
    quark: BoundFermion,
    n_steps: int,
    duration: float,
    n_substeps: int,
) -> Iterator[MultiChain]:
    """Yields `n_steps` states of the bound electron beside the bound quark (`[2] MultiChain`), each
    stepped on the cells of `cubical` by the Strang-split staggered leapfrog under its own Hamiltonian
    through `duration`, `n_substeps` steps apart."""
    step = duration / (n_steps - 1) / n_substeps
    runs = (
        core.fermion_states(bound.hamiltonian, cubical, bound.well, bound.fermion, step, n_substeps, n_steps)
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
    from examples.util.animation import save_figure

    energies = dispersion_relation()                                          # [n_directions, n_momenta] Scalar+
    relation_fig = render.relation_figure(relation_momenta, energies, relation_mass)
    save_figure(relation_fig, "compactified_mass_relation")
    plt.close(relation_fig)

    # The levels of a quark as a Skyrmion in the mass's direction grows, their sign read by the chiral phase.
    cubical = Cubical.torus((n_grid, n_grid, n_grid))
    mr_values, b1_val, b1_exc, bm1_val, b0_up, b0_lo, mr_cross = spectral_flow_sweep(
        cubical, box_lengths, fermion_mass, sweep_radii,
    )
    flow_fig = render.spectral_flow_figure(mr_values, b1_val, b1_exc, bm1_val, b0_up, b0_lo, mr_cross)
    save_figure(flow_fig, "compactified_mass_spectral_flow")
    plt.close(flow_fig)

    # checks
    # Whatever the direction of the mass, a free fermion's squared energy equals its squared momentum plus squared mass.
    assert ((energies ** 2 - relation_momenta ** 2 - relation_mass ** 2).abs() < 1e-12).all()
    assert ((b1_val + bm1_val).abs().max()) < 1e-4
    assert (b0_up > 0.7).all() and (b0_lo < -0.7).all()
    assert 1.80 < mr_cross < 2.05


def film() -> None:
    from examples.standard_model.compactified_mass import render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation

    # An electron in a well and a quark in a wound mass direction, each stepped on the cells by the same leapfrog.
    cubical = Cubical.torus((n_grid, n_grid, n_grid))
    electron = electron_well_scene(cubical, spacing, fermion_mass)
    quark, winding = baryon_torus_scene(cubical, spacing, fermion_mass)
    drawn, crash_mark = recorded_frames(
        unitary_comparison_run(cubical, electron, quark, n_frames, total_time, n_substeps), n_frames,
    )
    vertex_directions = stack((electron.mass_direction[0], quark.mass_direction[0]))   # [2] MassVector+[V]
    frames = render.electron_to_baryon_frames(cubical, vertex_directions, drawn, box_half, panel_px)
    save_animation(frames, "compactified_mass_electron_to_baryon" + crash_mark, SMOOTH_DURATION_MS, colors=n_animation_colours)

    # checks
    assert not crash_mark
    assert (winding.sites.sum() - baryon_number_scene).abs() < 0.15
    # Both the electron and the quark keep their probability over the run.
    drift = core.inner_product(drawn[-1], drawn[-1]) - core.inner_product(drawn[0], drawn[0])   # [2] Scalar+
    assert (drift.abs() < 1e-2).all()


if __name__ == "__main__":
    import sys

    film() if sys.argv[1:] == ["film"] else main()
