"""This module solves, names and steps the bound orbitals of a relativistic electron around one and two nuclei, held on the cells of a three-dimensional periodic cubical torus.

Running this module solves the lowest bound levels around two nuclei block by block, names each level by its parity under inversion, by its angular momentum about the bond and by the shape of its density, and stores the solved states beside the pictures. Each shown level is then stepped by the leapfrog with the nuclei's potential on its time links. The Hamiltonian's eigenvectors are modes of that step only to the square of the step, so the exact modes of the level, all its copies across the symmetry blocks, are found from them at a step tuned until the level closes `n_turns` turns of its phase in the loop's steps. Each orbital has its own step and so its own clock, and every orbital of one level loops seamlessly; the cloverleaf superposes two levels on the clock of its circulating level and turns slowly about the bond. Of each level's exact modes the state drawn is the one that travels most along the lattice's links. The run writes a 2x2 gallery of four orbitals and a closeup of one as a volume beside the surface of its density to `plots/`. A chart of the closeup's run draws its distance from the same state turned in the charge plane, the change of its density and the drift of its norm over its loop. A two-panel chart draws the fine-structure differences of one nucleus against its radius and the levels of two nuclei against their separation. A fourth picture charts how far the copies of a level lie apart against the nuclear radius in cells. Passing `--stored` draws every picture from the stored states and energies without solving or picking, and `--cinema` draws three times as many frames of the same loops, one step apart, in larger panels and writes H.264 MP4 movies beside the GIF animations.
"""

from __future__ import annotations

from collections.abc import Iterator
import sys
from typing import NamedTuple

import numpy as np

from examples import PLOT_DIR
from examples.standard_model.molecular_orbitals import core, numerical
from examples.util import exact_modes, staggered
from numga import concatenate, stack
from numga.chains import ChainMap, MultiChain
from numga.topology import Cubical

mv = core.mv
smv = core.smv

# Shared animation cadence (40 ms / 25 fps, forward-only).
frame_duration_ms = 40
n_animation_colours = 256

# The electron's mass, the nuclei's charges and radius, and the two nuclei's separation in the pictures.
electron_mass = 1.6
single_nuclear_charge = 0.78
diatomic_nuclear_charge = 0.62
nuclear_radius = 0.55
render_separation = 4.2
# The step of the torus: a nucleus is 1.35 cells wide, and `1 / (mass * charge)` is 2.5 cells for two nuclei and 2 for one.
spacing = 0.406
# Vertices along the bond and across it for two nuclei, and for one nucleus: the box is 16.6 across, wide enough
# that the `2p pi_g*` levels keep clear of the levels the box itself shapes.
molecule_shape = (45, 41, 41)
atom_shape = (41, 41, 41)
# The width of the eigen-solve's seeds around each nucleus.
seed_width = 3.0
# Levels solved in the gerade and the ungerade blocks, and the states in a block's solve: two nuclei at the pictures'
# separation, where the levels just above the shown ones are solved too so that their exact modes know their
# neighbours, two nuclei in the sweep over separations, where more levels crowd in, and one nucleus.
n_molecule_gerade, n_molecule_ungerade, n_molecule_seeds = 6, 5, 16
n_sweep_gerade, n_sweep_ungerade, n_sweep_seeds = 7, 3, 20
n_atom_gerade, n_atom_ungerade, n_atom_seeds = 2, 3, 12
# The mean square of the orbital angular momentum about the bond below which a level is `sigma`, and below which `pi`.
sigma_ceiling, pi_ceiling = 0.5, 3.0

# Radii of one nucleus and separations of two for the chart; every radius is at least 1.35 cells.
nuclear_radii = np.array([0.55, 0.75, 0.95, 1.15])                            # [4]
separations = np.array([1.6, 2.4, 3.2, 4.0, 4.8, 5.6, 6.4, 7.2])              # [8]
# Tori over the same box, from coarse to fine, on which the spread of a level's copies is measured.
spread_shapes = ((23, 21, 21), (31, 29, 29), (39, 35, 35), (45, 41, 41), (53, 49, 49))

# Frames of the animations, turns of the phase they span, and leapfrog steps between frames, plain and for `--cinema`.
# The cinema draws three times as many frames one step apart, so that both loops take the same `n_loop_steps` steps.
n_local_frames, n_cinema_frames = 36, 108
n_turns = 2
n_local_substeps, n_cinema_substeps = 3, 1
n_loop_steps = n_local_frames * n_local_substeps
# Turned copies of a state from which its exposure is set.
n_exposures = 8
# Iterations and relative residual at which an eigen-solve stops: the floor of a solve on the squared Hamiltonian
# with fields in single precision. The solve only starts the exact modes, which are refined on the step itself.
max_iter, tol = 200, 5e-5
# The exact modes of a shown level. A rollout's filter passes every level closer to the shown one than about
# `2 * pi / (n_filter * step)`, and only the Ritz step tells such levels apart, so levels nearer each other than
# `cluster_width` are solved together, all their copies in one block. Each rollout spans `n_gap_turns` turns of the
# phase between a cluster and the nearest solved level outside it, over `n_rounds` rounds of filtering and Rayleigh–Ritz
# at each of the two steps a cluster is solved at. A residual below `residual_bound` moves a mode by less than a part in
# ten thousand over a loop.
cluster_width = 0.009
n_gap_turns = 3.0
n_rounds = 1
residual_bound = 1e-5

# Where solved states, drawn states and energies are kept, so that a change of picture needs no new solve.
state_dir = PLOT_DIR / "states"
spread_path, molecule_path, drawn_path, atom_path, separation_path = (
    state_dir / f"molecular_orbitals_{name}.npz" for name in ("copy_spread", "levels", "drawn", "atom", "separations")
)


class Arrangement(NamedTuple):
    """This record stores a torus, the middles of its cells, the nuclei, their well and the electron's Hamiltonian for one arrangement of nuclei."""

    cubical: Cubical
    spacing: float
    mass: float
    centres: tuple[core.Position, ...]
    nuclei: core.Position
    well: MultiChain
    hamiltonian: ChainMap


class MoleculeShells(NamedTuple):
    """This record stores where the named shells of two nuclei stand among the gerade and among the ungerade levels, each counted from the lowest of its parity."""

    sigma_1s_g: int
    sigma_2_g: int
    sigma_3_g: int
    sigma_2p_g: int
    pi_2p_g12: int
    pi_2p_g32: int
    sigma_1s_u: int
    pi_2p_u12: int
    pi_2p_u32: int


# --- plumbing -------------------------------------------------------------------------
def cell_centres(cubical: Cubical, step: float) -> tuple[core.Position, ...]:
    """The middle of every cell of `cubical`, grade by grade (`Position-[V]`, `Position-[E]`, `Position-[F]`, `Position-[C]`), measured from the torus's middle vertex, with edges of length `step`."""
    shape = np.asarray(cubical.shape)
    centres = []
    for grade in range(cubical.n_dim + 1):
        anchors = cubical.coordinates[cubical.anchors[grade]]                 # [N[grade], 3]
        # A cell reaches one step from its anchor to its far corner along each axis it spans.
        spans = (cubical.coordinates[cubical.elements[grade][:, -1]] - anchors) % shape   # [N[grade], 3]
        centres.append(smv.vector((anchors + 0.5 * spans - shape // 2) * step).dual().field())
    return tuple(centres)


def seed_block(
    centres: tuple[core.Position, ...],
    nuclei: core.Position,
    width: float,
    n_seeds: int,
    seed: int,
) -> MultiChain:
    """Random even elements on every cell under a Gaussian envelope of `width` at each of `nuclei` (`[n_seeds] MultiChain`) start the eigen-solve in every component of the field."""
    rng = np.random.default_rng(seed)
    chains = []
    for centre in centres:
        offsets = centre[None] - nuclei                                       # [n_nuclei] Position-[N[grade]]
        envelope = core.ctx.include_from_algebra((-0.5 * (offsets.dual() & offsets) / width ** 2).exp().sum(axis=0))
        noise = rng.normal(size=(n_seeds, len(centre.batch()), *core.Electron.structural_shape))
        chains.append(envelope * mv(core.Electron, noise).field())
    return MultiChain(*chains)


def two_nuclei(separation: float) -> np.ndarray:
    """The places of two nuclei `separation` apart along `x`, either side of the torus's middle (`[2, 3]`)."""
    return np.array([[-0.5 * separation, 0.0, 0.0], [0.5 * separation, 0.0, 0.0]])


def turned_copies(electrons: MultiChain) -> MultiChain:
    """Copies of `electrons` (`[...] MultiChain`) turned in the charge plane through `n_exposures` even shares of a turn (`[n_exposures, ...] MultiChain`), which stand for a bound state's whole run when its exposure is set."""
    angles = -2.0 * np.pi * np.arange(n_exposures) / n_exposures              # [n_exposures]
    turns = (mv.sa * angles.reshape((n_exposures,) + (1,) * len(electrons.shape))).exp()   # [n_exposures, ...] Rotor+
    return turns * electrons


def save_stepped(frames: Iterator[np.ndarray], name: str, n_frames: int) -> None:
    """This helper saves the frames of a stepped run as the animation `name`; a run that raises before its last frame is saved from the frames it produced, under a name ending in `_crashed_f<k>of<n>`, before the exception goes on."""
    from examples.util.animation import save_animation

    recorded = []
    try:
        for frame in frames:
            recorded.append(frame)
    finally:
        crash_mark = "" if len(recorded) == n_frames else f"_crashed_f{len(recorded)}of{n_frames}"
        # A run that raised before its first frame has nothing to draw.
        if recorded:
            save_animation(recorded, name + crash_mark, duration_ms=frame_duration_ms, colors=n_animation_colours)


def handed_back(states: Iterator[MultiChain], kept: list[MultiChain]) -> Iterator[MultiChain]:
    """Passes `states` on while keeping each in `kept`, so that readouts and a second picture come from the run that was drawn."""
    for state in states:
        kept.append(state)
        yield state


# --- math -----------------------------------------------------------------------------
def nuclear_well(
    centres: tuple[core.Position, ...],
    nuclei: core.Position,
    charges: np.ndarray,
    radius: float,
) -> MultiChain:
    """The electron's potential energy on every cell (`Scalar+` on each grade) sums smooth finite-size Coulomb wells `-charge / sqrt(|r - R|^2 + radius^2)` of `nuclei`, read at the middle of each cell."""
    chains = []
    for centre in centres:
        offsets = centre[None] - nuclei                                       # [n_nuclei] Position-[N[grade]]
        r_squared = offsets.dual() & offsets                                  # [n_nuclei] Scalar+[N[grade]]
        chains.append(core.ctx.include_from_algebra(-(charges / (r_squared + radius ** 2).square_root()).sum(axis=0)))
    return MultiChain(*chains)


def arrangement(
    nuclear_coordinates: np.ndarray,
    charges: np.ndarray,
    radius: float,
    shape: tuple[int, int, int],
    step: float,
    mass: float,
) -> Arrangement:
    """An electron of `mass` is placed around nuclei of `charges` and `radius` at `nuclear_coordinates` (`[n_nuclei, 3]`) on a torus of `shape` vertices with edges of length `step`."""
    cubical = Cubical.torus(shape)
    centres = cell_centres(cubical, step)
    nuclei = smv.vector(nuclear_coordinates).dual()                           # [n_nuclei] Position-
    well = nuclear_well(centres, nuclei, charges, radius)
    return Arrangement(cubical, step, mass, centres, nuclei, well, core.orbital_hamiltonian(cubical, step, mass, well))


def molecule(separation: float, shape: tuple[int, int, int], step: float) -> Arrangement:
    """The example's electron is placed around its two nuclei, `separation` apart, on a torus of `shape` vertices with edges of length `step`."""
    return arrangement(two_nuclei(separation), np.full(2, diatomic_nuclear_charge), nuclear_radius, shape, step, electron_mass)


def solve_levels(
    placed: Arrangement,
    parity: float,
    n_levels: int,
    n_seeds: int,
    seed: int,
) -> tuple[core.Scalar, MultiChain, core.Scalar]:
    """Each of the `n_levels` lowest levels of one `parity` under inversion (`+1` gerade, `-1` ungerade) has an energy in each of the eight symmetry blocks of that parity (`[n_levels, n_blocks] Scalar+`) and one state in each block (`[n_levels, n_blocks] MultiChain`), and the third result is the solve's relative residuals (`[n_levels, n_blocks] Scalar+`). Every block is solved on its own, in a block of `n_seeds` states."""
    blocks = core.block_signs[core.block_signs.prod(axis=1) == parity]        # [n_blocks, 4]
    seeds = seed_block(placed.centres, placed.nuclei, seed_width, n_seeds, seed)
    energies, states, residuals = core.bound_states(
        placed.hamiltonian, placed.cubical, placed.spacing, placed.mass, blocks, seeds, 2 * n_levels, max_iter, tol,
    )
    # Within a block the states come in pairs, a state and its quarter turn, and the first of each pair stands for its level.
    return energies[0::2], states.map(lambda chain: chain[0::2]), residuals[0::2]


def level_copies(block_states: MultiChain) -> MultiChain:
    """The orthonormal copies of each level (`[n_levels, n_copies] MultiChain`) are one state in each symmetry block of the level's parity (`block_states`, `[n_levels, n_blocks] MultiChain`) and the quarter turn `sa * state` of each."""
    return MultiChain(*(concatenate((chain, mv.sa * chain), axis=1) for chain in block_states))


def level_readouts(placed: Arrangement, copies: MultiChain) -> tuple[core.Scalar, core.Scalar, core.Scalar]:
    """The readouts by which levels are named, for each level of `copies` (`[n_levels, n_copies] MultiChain`), are the largest `|J_x|` in its span, the mean square of the orbital part of `J_x` over its copies, and the elongation of its density along the bond (`[n_levels] Scalar+` each)."""
    spans = [copies.map(lambda chain: chain[level]) for level in range(copies.shape[0])]
    momenta, orbitals = zip(*(core.axial_momenta(span, placed.cubical, placed.spacing, placed.centres[0]) for span in spans))
    elongations = [core.bond_elongation(span, placed.centres) for span in spans]
    return stack([values.abs().max() for values in momenta]), stack(orbitals), stack(elongations)


def name_shells(
    gerade_momenta: core.Scalar,
    gerade_orbitals: core.Scalar,
    gerade_elongations: core.Scalar,
    ungerade_momenta: core.Scalar,
    ungerade_orbitals: core.Scalar,
) -> MoleculeShells:
    """The shells of two nuclei, named from the readouts of the gerade and the ungerade levels in the order of their energies. A level whose orbital angular momentum about the bond has a mean square below `sigma_ceiling` is a `sigma` level, and one below `pi_ceiling` a `pi` level. The three lowest gerade `sigma` levels are `1s sigma_g` and the two levels above it that avoid each other, of which the more elongated is `2p sigma_g`; the `pi` levels whose largest `|J_x|` lies nearest `1/2` and nearest `3/2` are the two `2p pi` levels of each parity."""
    gerade_sigma = np.flatnonzero(np.asarray(gerade_orbitals < sigma_ceiling))
    gerade_pi = np.flatnonzero(np.asarray((gerade_orbitals > sigma_ceiling) & (gerade_orbitals < pi_ceiling)))
    ungerade_sigma = np.flatnonzero(np.asarray(ungerade_orbitals < sigma_ceiling))
    ungerade_pi = np.flatnonzero(np.asarray((ungerade_orbitals > sigma_ceiling) & (ungerade_orbitals < pi_ceiling)))
    sigma_1s_g, sigma_2_g, sigma_3_g = (int(level) for level in gerade_sigma[:3])
    sigma_2p_g = sigma_2_g if gerade_elongations[sigma_2_g] > gerade_elongations[sigma_3_g] else sigma_3_g
    pi_g12, pi_g32 = (int(gerade_pi[int((gerade_momenta[gerade_pi] - size).abs().argmin())]) for size in (0.5, 1.5))
    pi_u12, pi_u32 = (int(ungerade_pi[int((ungerade_momenta[ungerade_pi] - size).abs().argmin())]) for size in (0.5, 1.5))
    return MoleculeShells(sigma_1s_g, sigma_2_g, sigma_3_g, sigma_2p_g, pi_g12, pi_g32, int(ungerade_sigma[0]), pi_u12, pi_u32)


def separation_levels(separations: np.ndarray) -> tuple[core.Scalar, ...]:
    """The levels of two nuclei at each of `separations` come with the readouts they are named by. The gerade levels' energies in the symmetry blocks of their parity (`[n_separations, n_levels, n_blocks] Scalar+`) and their three readouts from `level_readouts` (`[n_separations, n_levels] Scalar+` each) are followed by the same four for the ungerade levels."""
    solved = []
    for separation in separations:
        placed = molecule(float(separation), molecule_shape, spacing)
        gerade_energies, gerade_states, _ = solve_levels(placed, +1.0, n_sweep_gerade, n_sweep_seeds, 7)
        ungerade_energies, ungerade_states, _ = solve_levels(placed, -1.0, n_sweep_ungerade, n_sweep_seeds, 13)
        solved.append((
            gerade_energies, *level_readouts(placed, level_copies(gerade_states)),
            ungerade_energies, *level_readouts(placed, level_copies(ungerade_states)),
        ))
        with np.printoptions(precision=5, suppress=True, linewidth=200):
            print(f"separation {separation:.1f}: gerade levels", gerade_energies.mean(axis=1).to_array(), flush=True)
            print("  ungerade levels", ungerade_energies.mean(axis=1).to_array(), flush=True)
    return tuple(stack(parts) for parts in zip(*solved))


def named_branches(
    gerade_energies: core.Scalar,
    gerade_momenta: core.Scalar,
    gerade_orbitals: core.Scalar,
    gerade_elongations: core.Scalar,
    ungerade_energies: core.Scalar,
    ungerade_momenta: core.Scalar,
    ungerade_orbitals: core.Scalar,
) -> tuple[core.Scalar, ...]:
    """The energies of two nuclei's named shells along a sweep of separations, each in the eight symmetry blocks of its parity (seven of `[n_separations, n_blocks] Scalar+`), are those of `1s sigma_g`, `1s sigma_u*`, `2p pi_u` with `|J_x|` of `1/2` and of `3/2`, the lower and the upper of the two `sigma_g` levels that avoid each other, and `2p pi_g*` with `|J_x|` of `3/2`. The shells are named at every separation from that separation's readouts."""
    branches = []
    for place in range(gerade_energies.shape[0]):
        shells = name_shells(
            gerade_momenta[place], gerade_orbitals[place], gerade_elongations[place], ungerade_momenta[place], ungerade_orbitals[place],
        )
        gerade, ungerade = gerade_energies[place], ungerade_energies[place]   # [n_levels, n_blocks] Scalar+ each
        branches.append((
            gerade[shells.sigma_1s_g], ungerade[shells.sigma_1s_u], ungerade[shells.pi_2p_u12], ungerade[shells.pi_2p_u32],
            gerade[shells.sigma_2_g], gerade[shells.sigma_3_g], gerade[shells.pi_2p_g32],
        ))
        with np.printoptions(precision=4, suppress=True, linewidth=200):
            print(shells, "\n  gerade largest |J_x|", gerade_momenta[place].to_array(), "mean square of L_x", gerade_orbitals[place].to_array())
    return tuple(stack(branch) for branch in zip(*branches))


def atom_energies(radii: np.ndarray) -> tuple[core.Scalar, core.Scalar, core.Scalar, core.Scalar]:
    """The energies of one nucleus's shells at each of `radii`, in the symmetry blocks of each shell's parity, are those of `1s_1/2`, `2s_1/2` and `2p_1/2` (`[n_radii, n_blocks] Scalar+` each) and of `2p_3/2`, which holds two states and their quarter turns in each block (`[n_radii, 2 * n_blocks] Scalar+`)."""
    shells = []
    for radius in radii:
        placed = arrangement(
            np.zeros((1, 3)), np.array([single_nuclear_charge]), float(radius), atom_shape, spacing, electron_mass,
        )
        gerade_energies, _, _ = solve_levels(placed, +1.0, n_atom_gerade, n_atom_seeds, 7)
        ungerade_energies, _, _ = solve_levels(placed, -1.0, n_atom_ungerade, n_atom_seeds, 13)
        shells.append((
            gerade_energies[0], gerade_energies[1], ungerade_energies[0], concatenate((ungerade_energies[1], ungerade_energies[2])),
        ))
        print(f"radius {radius:.2f}:", *(f"{float(shell.mean().to_array()):.5f}" for shell in shells[-1]), flush=True)
    return tuple(stack(shell) for shell in zip(*shells))


def copy_energies(shapes: tuple[tuple[int, int, int], ...]) -> tuple[np.ndarray, core.Scalar, core.Scalar]:
    """Tori of `shapes` over one box give the nuclear radius in cells (`[n_shapes]`) and the energies of the gerade and the ungerade levels of two nuclei in every symmetry block (`[n_shapes, n_levels, n_blocks] Scalar+` each), from which the spread of a level's copies is read."""
    steps = molecule_shape[0] * spacing / np.array([shape[0] for shape in shapes])   # [n_shapes]
    energies = []
    for shape, step in zip(shapes, steps):
        placed = molecule(render_separation, shape, float(step))
        gerade_energies, _, _ = solve_levels(placed, +1.0, n_molecule_gerade, n_molecule_seeds, 7)
        ungerade_energies, _, _ = solve_levels(placed, -1.0, n_molecule_ungerade, n_molecule_seeds, 13)
        energies.append((gerade_energies, ungerade_energies))
        with np.printoptions(precision=5, suppress=True, linewidth=200):
            print(f"{shape}, nuclear radius {nuclear_radius / step:.2f} cells", flush=True)
            for parity, levels in (("gerade", gerade_energies), ("ungerade", ungerade_energies)):
                print(parity, "levels", levels.mean(axis=1).to_array(), "spreads", (levels.max(axis=1) - levels.min(axis=1)).to_array(), flush=True)
    gerade, ungerade = (stack(parity) for parity in zip(*energies))
    return nuclear_radius / steps, gerade, ungerade


def level_block(energies: core.Scalar, block_states: MultiChain, level: int) -> tuple[core.Scalar, MultiChain]:
    """The energies and the copies of one `level` (`[n_copies] Scalar+`, `[n_copies] MultiChain`), from the energies of every level in each symmetry block (`[n_levels, n_blocks] Scalar+`) and its state there (`[n_levels, n_blocks] MultiChain`): each block's state, and then the quarter turn `sa * state` of each at the same energy."""
    return concatenate((energies[level], energies[level])), block_states.map(lambda chain: concatenate((chain[level], mv.sa * chain[level])))


def level_cluster(solved: core.Scalar, place: int) -> tuple[np.ndarray, float]:
    """The places among `solved` (`[n_solved] Scalar+`, the mean of each level's copies) of the levels joined to the one at `place` by steps in energy below `cluster_width`, and how far the nearest level outside them lies from them, infinitely far where none is."""
    energies = np.asarray(solved.to_array()).ravel()                          # [n_solved]
    order = np.argsort(energies)
    clusters = np.split(order, np.flatnonzero(np.diff(energies[order]) >= cluster_width) + 1)
    members = next(cluster for cluster in clusters if place in cluster)
    outside = np.delete(energies, members)                                    # [n_solved - n_members]
    return members, float(np.abs(outside[:, None] - energies[members]).min(initial=np.inf))


def exact_at(
    placed: Arrangement,
    states: MultiChain,
    energies: core.Scalar,
    step: float,
    n_filter: int,
) -> tuple[core.Scalar, MultiChain, core.Scalar]:
    """The exact modes of the leapfrog of size `step` around `placed`'s nuclei nearest the approximate modes `states` of one or more levels (`[k] MultiChain`, closed under `sa * state`) of `energies` (`[k] Scalar+`): their energies, the modes and their residuals (`exact_modes.step_modes`), each rollout `n_filter` steps long, over `n_rounds` rounds."""
    split = ChainMap.parity(placed.cubical.n_elements) * (mv.t * core.Electron * mv.t.inverse())
    stepped = core.time_link_step(placed.hamiltonian, placed.cubical, placed.well, step)
    return exact_modes.step_modes(states, energies, stepped, split, mv.sa, step, n_filter, n_rounds)


def loop_cluster(
    placed: Arrangement,
    states: MultiChain,
    energies: core.Scalar,
    level_energy: float,
    gap: float,
) -> tuple[float, core.Scalar, MultiChain, core.Scalar, np.ndarray]:
    """The exact modes of a cluster of levels at the step at which the level of `level_energy` among them closes `n_turns` of its phase in `n_loop_steps` steps, found from the cluster's Hamiltonian eigenvectors `states` (`[k] MultiChain`, closed under `sa * state`) of `energies` (`[k] Scalar+`), each rollout spanning `n_gap_turns` turns of the phase between the cluster and the nearest level outside it, `gap` away in energy. The exact modes are found at the step that closes the loop at the Hamiltonian's energy; the step is then scaled once by how far their turn per step misses, and the modes are found again there. Hands back that step, the modes' energies (`[k] Scalar+`), the modes (`[k] MultiChain`), their residuals (`[k] Scalar+`) and the places among them of the level's own `n_copies` modes, those nearest `level_energy`."""
    loop_turn = 2.0 * np.pi * n_turns / n_loop_steps
    # A mode of energy `E` turns by `2 * arcsin(E * step / 2)` per step.
    step = 2.0 * np.sin(0.5 * loop_turn) / level_energy
    n_filter = int(np.ceil(n_gap_turns * 2.0 * np.pi / (gap * step)))
    found, modes, residuals = exact_at(placed, states, energies, step, n_filter)
    members = np.sort(np.argsort(np.abs(np.asarray(found.to_array()).ravel() - level_energy))[:core.n_copies])
    turn_per_step = 2.0 * np.arcsin(0.5 * step * float(found[members].mean().to_array()))
    # The turn per step grows with the step nearly in proportion; scale the step to close the loop.
    step = step * loop_turn / turn_per_step
    found, modes, residuals = exact_at(placed, modes, found, step, n_filter)
    members = np.sort(np.argsort(np.abs(np.asarray(found.to_array()).ravel() - level_energy))[:core.n_copies])
    print(f"  cluster of {energies.shape[0]} states, {gap:.5f} from the nearest level outside: step {step:.6f}, rollouts of {n_filter} steps, largest residual {float(residuals.max().to_array()):.2e}", flush=True)
    return step, found, modes, residuals, members


# --- plumbing -------------------------------------------------------------------------
def store_spreads() -> None:
    """This runner solves the levels of two nuclei on every torus of `spread_shapes` and stores their energies in `spread_path`."""
    radii_in_cells, gerade, ungerade = copy_energies(spread_shapes)
    numerical.store(spread_path, radii_in_cells=radii_in_cells, gerade=gerade, ungerade=ungerade)


def store_molecule() -> None:
    """This runner solves the levels of two nuclei at the pictures' separation, reads the readouts they are named by, and stores energies, readouts and one state of each level in every block in `molecule_path`."""
    placed = molecule(render_separation, molecule_shape, spacing)
    gerade_energies, gerade_states, gerade_residuals = solve_levels(placed, +1.0, n_molecule_gerade, n_molecule_seeds, 7)
    ungerade_energies, ungerade_states, ungerade_residuals = solve_levels(placed, -1.0, n_molecule_ungerade, n_molecule_seeds, 13)
    gerade_momenta, gerade_orbitals, gerade_elongations = level_readouts(placed, level_copies(gerade_states))
    ungerade_momenta, ungerade_orbitals, ungerade_elongations = level_readouts(placed, level_copies(ungerade_states))
    numerical.store(
        molecule_path,
        gerade_energies=gerade_energies, gerade_residuals=gerade_residuals, gerade_momenta=gerade_momenta,
        gerade_orbitals=gerade_orbitals, gerade_elongations=gerade_elongations, gerade_states=gerade_states,
        ungerade_energies=ungerade_energies, ungerade_residuals=ungerade_residuals, ungerade_momenta=ungerade_momenta,
        ungerade_orbitals=ungerade_orbitals, ungerade_elongations=ungerade_elongations, ungerade_states=ungerade_states,
    )


def store_atom() -> None:
    """This runner solves one nucleus at every radius of `nuclear_radii` and stores the energies of its shells in `atom_path`."""
    shell_1s, shell_2s, shell_2p12, shell_2p32 = atom_energies(nuclear_radii)
    numerical.store(atom_path, shell_1s=shell_1s, shell_2s=shell_2s, shell_2p12=shell_2p12, shell_2p32=shell_2p32)


def store_separations() -> None:
    """This runner solves two nuclei at every separation of `separations` and stores the levels' energies and readouts in `separation_path`."""
    (
        gerade_energies, gerade_momenta, gerade_orbitals, gerade_elongations,
        ungerade_energies, ungerade_momenta, ungerade_orbitals, ungerade_elongations,
    ) = separation_levels(separations)
    numerical.store(
        separation_path,
        gerade_energies=gerade_energies, gerade_momenta=gerade_momenta, gerade_orbitals=gerade_orbitals,
        gerade_elongations=gerade_elongations, ungerade_energies=ungerade_energies, ungerade_momenta=ungerade_momenta,
        ungerade_orbitals=ungerade_orbitals, ungerade_elongations=ungerade_elongations,
    )


def draw_spreads() -> None:
    """This runner draws the chart of the spread of a level's copies from the energies in `spread_path`, and checks that at the example's spacing the copies of every level lie far closer together than neighbouring levels do."""
    from examples.standard_model.molecular_orbitals import render
    from examples.util.animation import save_figure

    radii_in_cells = numerical.stored_array(spread_path, "radii_in_cells")
    gerade, ungerade = (numerical.stored(spread_path, name, core.ctx, core.Scalar) for name in ("gerade", "ungerade"))
    save_figure(render.spread_figure(radii_in_cells, gerade, ungerade), "molecular_orbitals_copy_spread")

    # checks
    at_spacing = spread_shapes.index(molecule_shape)
    for energies in (gerade[at_spacing], ungerade[at_spacing]):
        levels = energies.mean(axis=1)                                        # [n_levels] Scalar+
        assert (energies.max(axis=1) - energies.min(axis=1)).max() < 0.05 * (levels[1:] - levels[:-1]).min()


def store_drawn() -> None:
    """This runner names the levels stored in `molecule_path`, finds the exact modes of each shown level at the step that closes its loop, picks the state drawn of each from them, stores the four gallery states, the closeup's and their steps in `drawn_path`, and checks the levels and the modes."""
    from examples.standard_model.molecular_orbitals import render

    placed = molecule(render_separation, molecule_shape, spacing)
    cubical = placed.cubical
    gerade_energies, gerade_residuals, gerade_momenta, gerade_orbitals, gerade_elongations = (
        numerical.stored(molecule_path, f"gerade_{name}", core.ctx, core.Scalar)
        for name in ("energies", "residuals", "momenta", "orbitals", "elongations")
    )
    ungerade_energies, ungerade_residuals, ungerade_momenta, ungerade_orbitals, ungerade_elongations = (
        numerical.stored(molecule_path, f"ungerade_{name}", core.ctx, core.Scalar)
        for name in ("energies", "residuals", "momenta", "orbitals", "elongations")
    )
    gerade_states = numerical.stored_chain(molecule_path, "gerade_states", core.ctx, core.Electron)       # [n_levels, n_blocks] MultiChain
    ungerade_states = numerical.stored_chain(molecule_path, "ungerade_states", core.ctx, core.Electron)   # [n_levels, n_blocks] MultiChain
    shells = name_shells(gerade_momenta, gerade_orbitals, gerade_elongations, ungerade_momenta, ungerade_orbitals)
    with np.printoptions(precision=5, suppress=True, linewidth=200):
        print(shells)
        for parity, energies, momenta, orbitals, elongations, residuals in (
            ("gerade", gerade_energies, gerade_momenta, gerade_orbitals, gerade_elongations, gerade_residuals),
            ("ungerade", ungerade_energies, ungerade_momenta, ungerade_orbitals, ungerade_elongations, ungerade_residuals),
        ):
            print(parity, "levels:", energies.mean(axis=1).to_array())
            print("  spread of their copies:", (energies.max(axis=1) - energies.min(axis=1)).to_array())
            print("  largest |J_x|:", momenta.to_array(), "mean square of L_x:", orbitals.to_array())
            print("  elongation:", elongations.to_array(), "largest residual:", residuals.max().to_array(), flush=True)

    def readings(electron: MultiChain) -> np.ndarray:
        return render.edge_readings(electron, cubical, 1)

    # Every solved level's energy, the mean of its copies, the gerade levels and then the ungerade ones, and where each
    # level's energies and states are kept.
    solved = concatenate((gerade_energies.mean(axis=1), ungerade_energies.mean(axis=1)))   # [n_solved] Scalar+
    n_gerade = gerade_energies.shape[0]
    places = (
        [(gerade_energies, gerade_states, level) for level in range(n_gerade)]
        + [(ungerade_energies, ungerade_states, level) for level in range(ungerade_energies.shape[0])]
    )
    shown_places = (shells.sigma_1s_g, shells.sigma_2p_g, n_gerade + shells.pi_2p_u32, shells.pi_2p_g32)
    # The exact modes of each shown level, solved with every level nearer to it than `cluster_width`, all their copies
    # across the blocks in one block, at the step that closes the shown level's loop.
    steps, clusters, residuals, misses = [], [], [], []
    for place in shown_places:
        members, gap = level_cluster(solved, place)
        blocks = [level_block(*places[member]) for member in members]
        energies = concatenate([block_energies for block_energies, _ in blocks])   # [k] Scalar+
        states = MultiChain(*(concatenate(chains) for chains in zip(*(block_states for _, block_states in blocks))))   # [k] MultiChain
        print(f"level at {float(solved[place].to_array()):.5f} with the levels at {np.asarray(solved[members].to_array()).ravel()}", flush=True)
        step, found, modes, cluster_residuals, shown = loop_cluster(placed, states, energies, float(solved[place].to_array()), gap)
        steps.append(step)
        clusters.append((found, modes, shown))
        residuals.append(cluster_residuals)
        # How far the shown level's exact modes miss closing their turns over the loop.
        misses.append(n_loop_steps * 2.0 * np.arcsin(0.5 * step * float(found[shown].mean().to_array())) - 2.0 * np.pi * n_turns)
    # Of each shown level the state that travels most along the lattice's links, with the most colour at a steady
    # brightness, picked from its exact modes.
    picks = [staggered.displayed_state(modes.map(lambda chain: chain[shown]), mv.sa, readings, cubical, True) for _, modes, shown in clusters]
    ground, axial, ring, circulating = (pick / (core.electron_duality(pick) & pick).select[0].square_root() for pick in picks)
    # The cloverleaf superposes the circulating `2p pi_g*` state with its partner among the exact modes of the level of
    # `|J_x| = 1/2`, which lies in the circulating level's cluster and so was found at its step.
    circulating_found, circulating_modes, _ = clusters[3]
    partner_energy = float(solved[shells.pi_2p_g12].to_array())
    partner_members = np.sort(np.argsort(np.abs(np.asarray(circulating_found.to_array()).ravel() - partner_energy))[:core.n_copies])
    partner = core.cloverleaf_partner(circulating, circulating_modes.map(lambda chain: chain[partner_members]), placed.centres)
    cloverleaf = (circulating + partner) / np.sqrt(2.0)
    exact_residuals = concatenate(residuals)                                  # [n_clustered] Scalar+
    with np.printoptions(precision=7, suppress=True, linewidth=200):
        print("steps of the shown levels:", np.array(steps), "their turns over the loop less whole turns:", np.array(misses))
        for found, _, shown in clusters:
            print("exact energies of a cluster:", found.to_array().ravel(), "the shown level's places:", shown)
        print("residuals:", exact_residuals.to_array().ravel(), flush=True)
    numerical.store(
        drawn_path,
        gallery=MultiChain(*(stack(chains) for chains in zip(ground, axial, ring, cloverleaf))), circulating=circulating,
        steps=np.array(steps), exact_residuals=exact_residuals, misses=np.array(misses),
    )

    # checks
    # Every solved level is bound below the mass, the circulating shells hold `|J_x| = 3/2`, and bonding lies below antibonding.
    assert gerade_residuals.max() < 1e-4 and ungerade_residuals.max() < 1e-4
    assert (gerade_energies < electron_mass).all() and (ungerade_energies < electron_mass).all()
    assert (gerade_momenta[shells.pi_2p_g32] - 1.5).abs() < 0.08 and (ungerade_momenta[shells.pi_2p_u32] - 1.5).abs() < 0.08
    assert gerade_energies[shells.sigma_1s_g].max() < ungerade_energies[shells.sigma_1s_u].min()
    # The cloverleaf's two levels were solved together.
    assert shells.pi_2p_g12 in level_cluster(solved, shells.pi_2p_g32)[0]
    # The exact modes are modes of the step: one step turns each in `sa` and leaves little else, and each shown level
    # closes its turns over the loop.
    assert exact_residuals.max() < residual_bound
    assert np.abs(misses).max() < 1e-3


def draw_orbitals(cinema: bool) -> None:
    """This runner steps the states stored in `drawn_path`, writes the 2x2 gallery and the closeup, charts the closeup run against the same state turned in `sa`, and checks what they show."""
    from examples.standard_model.molecular_orbitals import render
    from examples.util.animation import save_figure

    n_frames = n_cinema_frames if cinema else n_local_frames
    n_substeps = n_cinema_substeps if cinema else n_local_substeps
    placed = molecule(render_separation, molecule_shape, spacing)
    cubical, nuclei = placed.cubical, placed.nuclei
    gallery_states = numerical.stored_chain(drawn_path, "gallery", core.ctx, core.Electron)   # [4] MultiChain
    circulating = numerical.stored_chain(drawn_path, "circulating", core.ctx, core.Electron)
    steps = numerical.stored_array(drawn_path, "steps")                       # [4]

    # Each orbital steps by the leapfrog at its own level's step, which closes `n_turns` of that level's phase in the
    # loop's `n_loop_steps` steps; the cloverleaf steps at the step of its circulating level.
    leapfrogs = [core.time_link_step(placed.hamiltonian, cubical, placed.well, float(step)) for step in steps]
    gallery_runs = [
        exact_modes.evolve(gallery_states.map(lambda chain: chain[index]), leapfrog, n_substeps, n_frames)
        for index, leapfrog in enumerate(leapfrogs)
    ]
    gallery_run, closeup_run = [], []
    gallery_gif_panel = render.cinema_gallery_gif_panel if cinema else render.local_gallery_panel
    save_stepped(
        render.animate_gallery(
            handed_back((MultiChain(*(stack(chains) for chains in zip(*electrons))) for electrons in zip(*gallery_runs)), gallery_run),
            turned_copies(gallery_states), cubical, spacing, nuclei, panel_size=gallery_gif_panel, surface_mode=False,
        ),
        "molecular_orbitals_2p_gallery", n_frames,
    )
    # The closeup's run hands back the states it drew, from which the chart reads the leapfrog against the turned state.
    closeup_gif_panel = render.cinema_closeup_gif_panel if cinema else render.local_closeup_panel
    save_stepped(
        render.animate_closeup(
            handed_back(exact_modes.evolve(circulating, leapfrogs[3], n_substeps, n_frames), closeup_run),
            turned_copies(circulating), cubical, spacing, nuclei, render.closeup_frame, render.closeup_lift,
            panel_size=closeup_gif_panel,
        ),
        "molecular_orbitals_2p_closeup", n_frames,
    )
    if cinema:
        render.save_mp4(
            render.animate_gallery(
                gallery_run, turned_copies(gallery_states), cubical, spacing, nuclei,
                panel_size=render.cinema_gallery_mp4_panel, surface_mode=False,
            ),
            "molecular_orbitals_2p_gallery",
            2 * render.cinema_gallery_mp4_panel[0] + render.panel_gap, 2 * render.cinema_gallery_mp4_panel[1] + render.panel_gap,
            fps=25, crf=16,
        )
        render.save_mp4(
            render.animate_closeup(
                closeup_run, turned_copies(circulating), cubical, spacing, nuclei, render.closeup_frame, render.closeup_lift,
                panel_size=render.cinema_closeup_mp4_panel,
            ),
            "molecular_orbitals_2p_closeup",
            2 * render.cinema_closeup_mp4_panel[0] + render.panel_gap, render.cinema_closeup_mp4_panel[1], fps=25, crf=16,
        )

    stepped = MultiChain(*(stack(chains) for chains in zip(*closeup_run)))    # [n_frames] MultiChain
    # An exact mode turns by the same angle every step, `n_turns` turns over the loop.
    turns = n_turns * np.arange(n_frames) / n_frames                          # [n_frames]
    turned = (mv.sa * (-2.0 * np.pi * turns)).exp() * circulating             # [n_frames] MultiChain
    difference = stepped - turned
    step_errors = (core.electron_duality(difference) & difference).select[0].square_root()   # [n_frames] Scalar+
    densities = stepped.map(lambda chain: (core.electron_duality(chain) & chain).select[0])   # [n_frames] Scalar+ on each grade
    density_changes = (densities - densities.map(lambda chain: chain[:1])).abs().sites.sum()  # [n_frames] Scalar+
    norm_drifts = ((core.electron_duality(stepped) & stepped).select[0] - 1.0).abs()         # [n_frames] Scalar+
    save_figure(render.loop_figure(turns, step_errors, density_changes, norm_drifts), "molecular_orbitals_closeup_loop")
    with np.printoptions(precision=3, linewidth=200):
        print("closeup: distance from the turned state", step_errors.to_array().ravel())
        print("  change of its density", density_changes.to_array().ravel())
        print("  drift of its norm", norm_drifts.to_array().ravel(), flush=True)

    # checks
    # The Hamiltonian itself reads a positive energy on every drawn state.
    assert ((core.electron_duality(gallery_states) & placed.hamiltonian(gallery_states)).select[0] > 0.0).all()
    # The stepped orbital is the same state turned in `sa` over its turns, its density stays as it was, and it keeps
    # its norm, as far as the picture shows.
    assert step_errors.max() < 1e-3
    assert density_changes.max() < 1e-3
    assert norm_drifts.max() < 1e-3


def draw_spectrum() -> None:
    """This runner draws the two-panel chart from the shell energies in `atom_path` and the levels and readouts in `separation_path`, and checks the order of the shells."""
    from examples.standard_model.molecular_orbitals import render
    from examples.util.animation import save_figure

    shell_1s, shell_2s, shell_2p12, shell_2p32 = (
        numerical.stored(atom_path, name, core.ctx, core.Scalar) for name in ("shell_1s", "shell_2s", "shell_2p12", "shell_2p32")
    )
    sigma_1s_g, sigma_1s_u, pi_2p_u12, pi_2p_u32, sigma_2_g, sigma_3_g, pi_2p_g32 = named_branches(*(
        numerical.stored(separation_path, name, core.ctx, core.Scalar)
        for name in (
            "gerade_energies", "gerade_momenta", "gerade_orbitals", "gerade_elongations",
            "ungerade_energies", "ungerade_momenta", "ungerade_orbitals",
        )
    ))
    save_figure(
        render.spectrum_figure(
            electron_mass, nuclear_radii, shell_2s, shell_2p12, shell_2p32,
            separations, sigma_1s_g, sigma_1s_u, pi_2p_u12, pi_2p_u32, sigma_2_g, sigma_3_g, pi_2p_g32,
            render_separation,
        ),
        "molecular_orbitals_spectrum",
    )

    # checks
    # One nucleus: `1s_1/2` lies lowest, and `2p_1/2` below both `2p_3/2` and `2s_1/2`, all bound.
    assert (shell_1s.mean(axis=1) < shell_2p12.mean(axis=1)).all()
    assert (shell_2p32.mean(axis=1) > shell_2p12.mean(axis=1)).all() and (shell_2s.mean(axis=1) > shell_2p12.mean(axis=1)).all()
    assert (shell_2p32 < electron_mass).all()
    # Two nuclei: bonding lies below antibonding, spin and orbit split the `2p pi_u` shell, and the two `sigma_g` levels keep apart.
    assert (sigma_1s_g.mean(axis=1) < sigma_1s_u.mean(axis=1)).all()
    assert (pi_2p_u12.mean(axis=1) < pi_2p_u32.mean(axis=1)).all()
    assert (sigma_2_g.mean(axis=1) < sigma_3_g.mean(axis=1)).all()


def run_all(cinema: bool, stored: bool) -> None:
    """This runner solves the levels and picks the drawn states unless `stored`, and draws the spread chart, the 2x2 gallery, the closeup and the three-panel chart from the stored states and energies."""
    if not stored:
        store_spreads()
    draw_spreads()
    if not stored:
        store_molecule()
        store_drawn()
    draw_orbitals(cinema)
    if not stored:
        store_atom()
        store_separations()
    draw_spectrum()


def main() -> None:
    """This entry point runs the molecular-orbital scenarios; `--stored` draws from the stored states, `--cinema` draws the larger pictures."""
    run_all(cinema="--cinema" in sys.argv[1:], stored="--stored" in sys.argv[1:])


if __name__ == "__main__":
    main()
