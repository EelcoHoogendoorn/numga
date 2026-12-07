"""This module defines the scenes of the three-dimensional electron of `spatial`: two harmonic wells of the electric
potential pulled apart along `x`, in or out of a magnetic field along that axis, on a periodic cubical torus, and the
numbers the scenes follow from, and the settings with which the live WebGPU page (`spatial_web`) steps them, reads
their levels off a rollout and filters a level's exact modes out of rollouts.

The page finds its modes itself. A random state, gathered about the wells, is stepped by the page's leapfrog, and the
spectrum of its correlation with its start peaks at the levels; a level picked from it is filtered out of a block of
random states by a rollout weighed by the level's own turning, as `examples.util.exact_modes` filters its blocks.
What the page shows of a state is three colours, each the size of one real combination of a site's thirty-two real
components (four on each of the eight kinds of cell). The combinations are chosen here, once for the page, over the
lowest levels of every scene, turned from the sizes of the components through `xt`, `yt` and `zt`, the scalar parts
of the three kinds of edge, the three-dimensional counterpart of the planar electron's `xt`, `yt` and `sa`.

Running `python -m examples.standard_model.fine_structure.spatial_scenarios check` on a machine with a GPU checks the
page's wells and step against `numga`'s and stops; without `check` the run goes on and finds the lowest
levels of every scene the page offers, as the page does, made exact modes of the step (`exact_modes.mode_solver`),
picks the state each level shows in the colours of `xt`, `yt` and `zt`, chooses the page's three combinations over
them, keeps the combinations where `NUMGA_STATES` names, and draws every scene's levels turning under the leapfrog, in
the chosen colours, to `plots/staggered_electron/flythrough/`.
"""

from __future__ import annotations

import numpy as np

from examples.standard_model.fine_structure import planar, planar_web, spatial
from numga import concatenate, where
from numga.chains import MultiChain
from numga.topology import Cubical

mv = spatial.mv

# The box of the torus, twice as long along `x` as across, in the reference's cells, and the spacing of the cells it
# is cut into, twice the reference's, as the planar double well has it.
box_size, spacing = (64.0, 32.0, 32.0), 2.0
box_shape = tuple(int(side / spacing) for side in box_size)
most_steps = 60
# The wells as the fine-structure sweep against v/c of `geometric_calculus` lays its well (`wells.harmonic_scales` and
# `wells.vc_well`, kind 'voltage', of `discrete/numpy/examples`): a harmonic dip of the electric potential,
# `0.5 * mass * omega ** 2 * r ** 2`, capped at `voltage_cap` times the mass, short of the Klein regime; two wells the
# lower of two such dips. Its orbitals keep their size at every v/c: `mass * omega` is fixed at `mass_omega`, so that
# the top of the lowest `shells` shells reaches `fill` of the box's shortest side with its classical diameter, and
# `omega / mass == (v/c) ** 2`, so that the ground state's speed sets the relativistic effects, spin and orbit among
# them, and nothing else. The ground state's size, the oscillator length, is `ell`, and the wells' separation is
# counted in it. The leapfrog's step is at most `most_courant` cells and at most `stability` over the mass.
n_dim, shells, fill, voltage_cap = 3, 4, 0.6, 1.8
mass_omega = (2 * (shells - 1) + n_dim) / (fill / 2 * min(box_size)) ** 2
ell = float(1 / np.sqrt(mass_omega))
most_courant, stability = 0.3, 0.5
# The scenes' speed, in the middle of the page's range, and what it makes: the mass, the level spacing and the step.
velocity = 0.4
mass, omega = float(np.sqrt(mass_omega) / velocity), float(np.sqrt(mass_omega) * velocity)
step = min(most_courant * spacing, stability / mass)
# The field lies along `x`, the wells' axis, so that the magnetic quarter turns about the axis and the mirror between
# the wells hold in it and name its levels as they do without it, each level parted by its spin about the axis. On the
# periodic torus the uniform flux through the box's end across `y` and `z` is quantized in whole flux quanta in the
# half-step periodic symmetric gauge (`planar.uniform_field_coboundary`), up to `max_flux_quanta` quanta (cyclotron
# frequency about a quarter of the level spacing).
max_flux_quanta = int(round(0.25 * mass_omega * box_size[1] * box_size[2] / (2 * np.pi)))
# The separations, in `ell`, at which the bonding and antibonding levels of the wells' lowest shell lie apart by three
# quarters, a half and a quarter of one well's spacing. For now they are the planar page's, read off its lattice at the
# same speed (`planar_web_frames sweep`): the motion along the wells' axis separates from the motion across it, in
# space as in the plane; `spatial_web_frames` sweeps the page's own lattice.
three_quarters_separation = planar_web.three_quarters_separation
halfway_separation, quarter_separation = planar_web.halfway_separation, planar_web.quarter_separation
# The sliders' ranges, as the planar page's: the separation up to half the box's long side, the wells as far apart as
# the torus allows; the speed from where the slowest beat takes about ten seconds to where the top of the lowest four
# shells reaches the mass; and the quantized magnetic flux from none up to `max_flux_quanta` flux quanta.
separation_range, velocity_range, field_range = (0.0, float(box_size[0] / 2 / ell)), (0.2, 0.5), (0, max_flux_quanta)
# The scenes the page starts from, each with every symmetry broken that the diagram reads: two wells of one depth
# clearly apart, the separation of the wells along `x` in `ell`, at the speed, in a uniform field of 2 flux quanta,
# which parts every level cleanly by its spin.
scene_separations = np.array([halfway_separation, quarter_separation, three_quarters_separation])   # [n_scenes]
scene_velocities = np.full(len(scene_separations), velocity)                  # [n_scenes]
scene_fields = np.full(len(scene_separations), 2, dtype=int)                  # [n_scenes]
scene_names = tuple(f"wells {separation:.1f} ℓ apart in a field" for separation in scene_separations)
scene_slugs = tuple(f"wells_{separation:.1f}_field".replace(".", "_") for separation in scene_separations)
# The random state the spectrum is read from: noise on every component, gathered about each well within a Gaussian as
# wide as the top shell's classical reach, and the seed of the noise.
reach, noise_seed = fill / 2 * min(box_size), 1
# The spectrum: the steps of the rollout, the energies it is read at, from the mass to five level spacings above it,
# and the share of the highest peak below which a peak is not offered, above the Hann window's side lobes.
n_spectrum_steps = 4096
spectrum_energies = np.linspace(mass, mass + 5 * omega, 1601)                 # [n_energies]
least_peak = 0.05
# The filter of a level: the states of its block, the steps of each rollout and its rounds; a level's states are those
# of the filtered block whose share of it is more than `kept_share` of the largest.
n_block, n_filter, n_rounds = 24, 512, 2
kept_share = 1e-3
# The colours of a state: the four phases over half a turn at which the colours are weighed, as `staggered.n_phases`.
n_phases = 4
# The page's box is cut into the same cells, `spacing` a side, so that a level is found in a few seconds; the colours
# are chosen here over the scenes numbered in `colour_scenes`.
page_spacing = spacing
colour_scenes = (0, 1, 2)
# The levels found for each scene, the lowest bound ones, each made exact modes of the step in `n_solve_rounds` rounds
# of filtering and Rayleigh–Ritz; a found mode is kept where what one step leaves outside its turning is under
# `residual_limit` of its size and its energy lies nearer its level's peak than any other.
n_levels, n_solve_rounds, residual_limit = 3, 4, 1e-2
# The animations: the random state's rollout drawn every `rollout_stride` steps, and each scene's levels stepped once a
# frame for `n_level_frames` frames, two tiles across.
rollout_stride, n_level_frames, n_columns = 64, 64, 2
frame_ms = 40


# --- math -----------------------------------------------------------------------------
def scene_maps(cubical: Cubical, scene: int) -> tuple:
    """The middles of the cells, the wells' places (`[2] SpacePoint-`), the potential on the cells, the leapfrog's
    split and its step for the scene numbered `scene`."""
    middles = spatial.cell_middles(cubical, spacing)
    box = spatial.smv.vector(np.array(cubical.shape) * spacing).dual()
    half = 0.5 * scene_separations[scene] * ell
    centres = spatial.smv.vector([[-half, 0.0, 0.0], [half, 0.0, 0.0]]).dual()   # [2] SpacePoint-
    cap = voltage_cap * mass

    def dip(middle: spatial.SpacePoint) -> spatial.Scalar:
        # The lower of the wells' periodic harmonic dips at the cells' middles `middle`, capped.
        first = spatial.periodic_displacements(middle - centres[0], box).antinorm().squared()
        second = spatial.periodic_displacements(middle - centres[1], box).antinorm().squared()
        nearest = where(second < first, second, first)
        voltage = 0.5 * mass * omega ** 2 * nearest
        return where(voltage < cap, voltage, 0 * voltage + cap)

    potential = MultiChain(*(spatial.planar.ctx.include_from_algebra(dip(middle)) for middle in middles))
    covariant = planar.uniform_field_coboundary(cubical, (1, 2), float(scene_fields[scene]))
    split, step_of = spatial.leapfrog(cubical, spacing, covariant, mass)
    return middles, centres, potential, split, step_of


def random_states(cubical: Cubical, middles: tuple, centres: spatial.SpacePoint, n_states: int, seed: int) -> MultiChain:
    """`n_states` random states (`[n_states] MultiChain`): noise on every component of every cell, gathered about each
    well within a periodic Gaussian as wide as `reach`."""
    template = MultiChain.zeros(spatial.planar.ctx, cubical.n_elements, spatial.Electron)
    noise = np.random.default_rng(seed).standard_normal((n_states,) + template.pack().shape).astype(np.float32)
    states = template.unpack(spatial.planar.ctx.xp.asarray(noise))
    box = spatial.smv.vector(np.array(cubical.shape) * spacing).dual()
    envelope = spatial.gathered(middles, centres, np.ones(2), reach, box)
    return MultiChain(*(gather * chain for (_, gather), (_, chain) in zip(envelope.items(), states.items())))


# --- plumbing -------------------------------------------------------------------------


def spectrum_peaks(real: spatial.Scalar, imaginary: spatial.Scalar) -> np.ndarray:
    """The energies of the bound levels (`[n_peaks]`, ascending, above the rest mass) at which the spectrum of a
    rollout's correlations peaks (`[n_spectrum_steps] Scalar+` each): a mode turning by `theta` a step turns the
    correlation back by `theta` a step, so under a Hann window the spectrum peaks at each level's turn, as the page
    reads it."""
    correlation = np.asarray(real.to_array()).ravel() + 1j * np.asarray(imaginary.to_array()).ravel()   # [n_spectrum_steps]
    steps = np.arange(len(correlation))
    window = np.sin(np.pi * (steps + 0.5) / len(correlation)) ** 2
    turns = 2 * np.arcsin(0.5 * step * spectrum_energies)                     # [n_energies]
    spectrum = np.abs((window * correlation) @ np.exp(1j * np.outer(steps, turns)))   # [n_energies]
    inside = (spectrum[1:-1] > spectrum[:-2]) & (spectrum[1:-1] >= spectrum[2:]) & (spectrum[1:-1] > least_peak * spectrum.max())
    peaks, heights = spectrum_energies[1:-1][inside], spectrum[1:-1][inside]  # [n_peaks]
    # Peaks nearer one another than half the Hann window's main lobe are one level, read at the higher of them.
    lobe = 4 * np.pi / (len(correlation) * step)
    near = np.abs(peaks[:, None] - peaks[None, :]) < lobe                     # [n_peaks, n_peaks]
    return peaks[~(near & (heights[None, :] > heights[:, None])).any(axis=1)]


def level_modes(solve, seeds: MultiChain, potential: MultiChain, energy: float, peaks: np.ndarray) -> tuple[np.ndarray, MultiChain]:
    """The exact modes of the level at `energy` (`[m] MultiChain`, each beside its quarter turn) and their energies
    (`[m]`), filtered out of the random `seeds` and made exact by `solve` (`exact_modes.mode_solver`): the modes it
    finds nearer `energy` than any other of the spectrum's `peaks` whose residual is under `residual_limit`."""
    states = seeds.map(lambda chain: concatenate((chain, mv.sa * chain), axis=0))   # [2 n_block] MultiChain
    energies = mv.scalar(np.full((2 * len(np.asarray(seeds.pack())), 1), energy))   # [2 n_block] Scalar+
    found, modes, residuals = solve(states, energies, (potential, step), n_filter, n_solve_rounds)
    values, misses = np.asarray(found.to_array()).ravel(), np.asarray(residuals.to_array()).ravel()
    near = np.abs(values - energy) <= np.abs(values[:, None] - peaks[None, :]).min(axis=1)
    kept = np.flatnonzero(near & (misses < residual_limit))
    print(f"   at {energy:.4f}: {int(near.sum())} found near the level, residuals {np.round(np.sort(misses[near])[::2], 5).tolist()}", flush=True)
    return values[kept], modes.map(lambda chain: chain[kept])


def orthonormal(states: MultiChain) -> MultiChain:
    """The states (`[k] MultiChain`) made orthonormal in the plain pairing of their components, spanning the same
    space."""
    rows = np.asarray(states.pack(), dtype=np.float64)                        # [k, dof]
    basis, _ = np.linalg.qr(rows.T)
    return states.unpack(spatial.planar.ctx.xp.asarray(basis.T, dtype=np.float32))


def main() -> None:
    import os
    import sys
    import time
    from pathlib import Path

    import jax
    from functools import partial
    from examples.standard_model.fine_structure import spatial_render as render
    from examples.standard_model.fine_structure import spatial_web as web
    from examples.util import exact_modes, staggered
    from examples.util.animation import save_animation
    from numga.wgsl import Shader

    cubical = Cubical.torus(box_shape)
    n_cells = 8 * cubical.n_vertices

    # checks
    # The page's WGSL step and symmetries are those `numga` takes, from a state held in sixteen bits: the periodic
    # potential and the uniform half links the page lays on the cells, one step of its two half steps on the time
    # links, and the magnetic quarter turn and mirror in two wells in a quantized field. Checked first, so that a page
    # whose step is not numga's stops the run at once.
    scene = int(np.flatnonzero(scene_fields > 0)[0])
    flux = float(scene_fields[scene])
    quarter_flux = np.float32(2 * np.pi * flux / (4 * box_shape[1] * box_shape[2]))
    middles, centres, potential, split, step_of = scene_maps(cubical, scene)
    half = 0.5 * scene_separations[scene] * ell
    setting = Shader(web.spans_constant(cubical) + web.setting_source, web.volumes.ga, dict(Point=web.volumes.Point, Plane=web.volumes.Plane),
                     dict(planes=web.volumes.planes, directions=web.volumes.planes.dual()))
    laid = setting((n_cells,), extent=np.array(box_shape, dtype=np.uint32), n_sites=np.uint32(cubical.n_vertices),
                   spacing=np.float32(spacing), stiffness=np.float32(mass * omega ** 2), cap=np.float32(voltage_cap * mass),
                   first=web.volumes.mv.vector([-half, 0.0, 0.0]).dual(), second=web.volumes.mv.vector([half, 0.0, 0.0]).dual(),
                   reach=np.float32(reach), quarter_flux=quarter_flux, oscillator=np.float32(ell))
    numga_potential = np.concatenate([np.asarray(chain.batch().to_array()).ravel() for _, chain in potential.items()])
    assert np.abs(laid["potential"].ravel() - numga_potential).max() < 1e-5
    constants = dict(one=mv.scalar())
    types = dict(Electron=spatial.Electron, Turn=web.Turn)
    # Three half links a cell and one time link: the runner sizes what it writes by the threads it runs, three for
    # every cell.
    links = Shader(web.linking_source, spatial.planar.ga, types, constants)((3 * n_cells,), n_cells=np.uint32(n_cells), step_size=np.float32(step),
                                                                           halves=laid["halves"], potential=laid["potential"].ravel())
    state = random_states(cubical, middles, centres, 1, 7).map(lambda chain: chain[0])
    held = np.asarray(state.pack(), dtype=np.float16)                         # [dof], sixteen bits a component
    uniforms = dict(extent=np.array(box_shape, dtype=np.uint32), n_sites=np.uint32(cubical.n_vertices), n_threads=np.uint32(n_cells),
                    step_size=np.float32(step), spacing=np.float32(spacing), rest_mass=np.float32(mass), turns=links["turns"],
                    time_turns=links["time_turns"][:n_cells], potential=laid["potential"].ravel())
    page_state = held.view(np.uint32).reshape(n_cells, 2)
    for entry in (web.resting_entry, web.moving_entry):
        page_state = Shader(web.step_source(cubical) + entry, spatial.planar.ga, types, constants)((n_cells,), source=page_state, **uniforms)["onward"]
    rounded = state.unpack(spatial.planar.ctx.xp.asarray(held.astype(np.float32)))
    numga_state = np.asarray(step_of(rounded, (potential, step)).pack())
    page_values = np.ascontiguousarray(page_state).view(np.float16).astype(np.float64).ravel()
    difference = np.abs(page_values - numga_state).max() / np.abs(numga_state).max()
    print(f"the page's step against numga's: largest difference {difference:.1e} of the largest component", flush=True)
    assert difference < 2e-3
    # The magnetic quarter turn about `x` and the mirror across `x = 0` match numga and commute with the step.
    acting_base = web.acting_helpers(cubical)
    quarter_turn = planar.uniform_quarter_turn(cubical, (1, 2), flux)
    mirror_x = staggered.reflection_pullback(cubical, (0,))
    for label, entry, operator in (("quartered", web.quartered_entry, quarter_turn), ("mirrored", web.mirrored_entry, mirror_x)):
        image = Shader(acting_base + entry, spatial.planar.ga, types, constants)(
            (n_cells,), extent=np.array(box_shape, dtype=np.uint32), n_sites=np.uint32(cubical.n_vertices),
            n_threads=np.uint32(n_cells), quarter_flux=quarter_flux, source=held.view(np.uint32).reshape(n_cells, 2),
        )["onward"]
        expected = np.asarray(operator(rounded).pack())
        image_values = np.ascontiguousarray(image).view(np.float16).astype(np.float64).ravel()
        diff = np.abs(image_values - expected).max()
        print(f"the page's {label} against numga's: largest difference {diff:.1e}", flush=True)
        assert diff < 1e-2
        comm = np.abs(np.asarray(step_of(operator(rounded), (potential, step)).pack())
                      - np.asarray(operator(step_of(rounded, (potential, step))).pack())).max()
        print(f"   {label} against the step: largest difference {comm:.1e}", flush=True)
        assert comm < 1e-4 * np.abs(numga_state).max()
    if sys.argv[1:] == ["check"]:
        return

    states_folder = Path(os.environ["NUMGA_STATES"])
    states_folder.mkdir(parents=True, exist_ok=True)
    rollouts, shown, shown_energies, multiplicities = {}, {}, {}, {}
    for scene in colour_scenes:
        slug = scene_slugs[scene]
        began = time.perf_counter()
        middles, centres, potential, split, step_of = scene_maps(cubical, scene)
        parameter = (potential, step)
        start = random_states(cubical, middles, centres, 1, noise_seed).map(lambda chain: chain[0])
        real, imaginary = jax.jit(partial(spatial.correlations, step_of=step_of, n_steps=n_spectrum_steps))(start, parameter=parameter)
        peaks = spectrum_peaks(real, imaginary)
        print(f"{slug}: bound peaks {np.round(peaks, 4).tolist()} in {time.perf_counter() - began:.0f} s", flush=True)
        stepped = jax.jit(partial(step_of, parameter=parameter))
        rollouts[slug] = list(exact_modes.evolve(start, stepped, rollout_stride, n_spectrum_steps // rollout_stride + 1))
        print(f"   rollout kept in {time.perf_counter() - began:.0f} s", flush=True)
        solve = exact_modes.mode_solver(step_of, split, mv.sa, step)
        shown[slug], shown_energies[slug], multiplicities[slug] = [], [], []
        # The lowest `n_levels` levels the solve finds modes of: a peak whose modes all lie nearer another peak, one
        # the spectrum's window reads as two, is passed over.
        for number, energy in enumerate(peaks):
            if len(shown[slug]) == n_levels:
                break
            seeds = random_states(cubical, middles, centres, n_block, 1000 + number)
            values, modes = level_modes(solve, seeds, potential, float(energy), peaks)
            if not len(values):
                continue
            # The state the level shows: the combination of its modes, picked for colour in the sizes of `xt`, `yt` and
            # `zt`, that travels most along the lattice's links.
            copies = orthonormal(modes)
            readings = lambda states: render.real_components(states, cubical, 1)[:, list(web.shown_components)][:, :, None]
            chosen = staggered.displayed_combination([copies], mv.sa, readings, cubical, True)
            shown[slug].append(copies.unpack(spatial.planar.ctx.xp.asarray(chosen.astype(np.float32) @ np.asarray(copies.pack()))))
            shown_energies[slug].append(float(np.mean(values)))
            multiplicities[slug].append(len(values))
            print(f"   level {len(shown[slug])} at {energy:.4f}: {len(values)} exact modes (with their quarter turns), "
                  f"energies {np.round(values[::2], 5).tolist()}, in {time.perf_counter() - began:.0f} s", flush=True)
        np.savez(states_folder / f"electron_flythrough_{slug}.npz", energies=np.array(shown_energies[slug]),
                 shown=np.stack([np.asarray(state.pack()) for state in shown[slug]]), multiplicities=np.array(multiplicities[slug]))

    # The page's three colours: the real combinations of a site's components turned from `xt`, `yt` and `zt` for the
    # most colours side by side at a steady brightness, over the scenes' levels, each at phases across half a turn.
    angles = np.pi * np.arange(n_phases) / n_phases
    lines = [np.stack([render.real_components(np.cos(angle) * state + np.sin(angle) * state.map(lambda chain: mv.sa * chain), cubical, 1)
                       for angle in angles]) for states in shown.values() for state in states]   # [n_lines][n_phases, 32, *shape]
    components = np.moveaxis(np.stack(lines).reshape(len(lines), n_phases, 32, -1), 2, 0)      # [32, n_lines, n_phases, n_sites]
    rotation = staggered.component_rotation(components, web.first_components, np.ones((32, 32)))
    np.savez(states_folder / "electron_flythrough_colours.npz", rotation=rotation)
    print("colours chosen: first rows", np.round(rotation[:3], 3).tolist(), flush=True)

    for slug in rollouts:
        save_animation(render.evolution_frames(cubical, [rollouts[slug]], rotation, 1), f"staggered_electron/flythrough/{slug}_random_state", frame_ms)
        _, _, potential, _, step_of = scene_maps(cubical, scene_slugs.index(slug))
        stepped = jax.jit(partial(step_of, parameter=(potential, step)))
        runs = [list(exact_modes.evolve(state, stepped, 1, n_level_frames)) for state in shown[slug]]
        save_animation(render.evolution_frames(cubical, runs, rotation, n_columns), f"staggered_electron/flythrough/{slug}_levels", frame_ms)


if __name__ == "__main__":
    main()
