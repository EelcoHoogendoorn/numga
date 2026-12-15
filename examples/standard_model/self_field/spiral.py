"""A circular transition of a trapped electron sources a live planar electromagnetic field.

The bound modes fit on a small torus. Padding them into a larger one gives the outgoing radiation
room to travel for several wavelengths before the absorbing rim. The charge, potential and current
evolve throughout the same domain.
"""

from __future__ import annotations

import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from numga import stack
from numga.chains import MultiChain
from numga.topology import Cubical

from . import numerical, planar, planar_scenarios as scene, planar_stencil as stencil

mv = planar.mv


def frequency(level: int) -> float:
    """The wider well leaves the six-quantum packet below the potential cap."""
    return 0.16 if level == 7 else scene.omega_default


def ring_packet(mesh: Cubical, spacing: float, z, s, winding: int) -> MultiChain:
    """Two radial zeros of a planar harmonic packet, with one or two turns in the charge plane.

    For winding two the real part of z² vanishes on the two diagonals. The radial polynomial
    has zeros at s = 2 and 6. The odd part follows from the edge equation at the packet energy.
    """
    poly = (s - 2) * (s - 6) if winding == 2 else s.squared() - 6 * s + 6
    angular = z * z if winding == 2 else z
    vertex = (-0.5 * s).exp() * poly * angular * stencil.reference
    zero = mv.scalar(np.zeros((mesh.n_elements[1], 1), dtype=np.float32)).field()
    upper = MultiChain(vertex, zero * stencil.reference, 0 * vertex)
    mass, omega = scene.mass_default, frequency(7)
    well = planar.harmonic_well(mesh, spacing, mass, omega, scene.voltage_cap)
    h, _ = planar.hamiltonian_action(mesh, spacing, mass, well, 0.0, zero, upper)
    # Iterate the energy of the two parts together at fixed upper envelope.
    energy = mass + (5 + winding) * omega
    for _ in range(3):
        edge = (h[1].batch() / (energy + mass - well[1].batch())).field()
        state = planar.normalize(MultiChain(vertex, edge, 0 * vertex))
        image, _ = planar.hamiltonian_action(mesh, spacing, mass, well, 0.0, zero, state)
        energy = planar.inner(state, image)
    print("packet winding", winding, "energy", energy.to_array(), flush=True)
    return state


def circular_modes(mesh: Cubical, spacing: float, cache: Path, handedness: int, level: int):
    """Project a circular dipole or quadrupole onto the corresponding confined shell."""
    omega = frequency(level)
    if cache.exists():
        template = MultiChain(*(mv(planar.Electron, np.zeros((n, 4), dtype=np.float32)).field()
                                for n in mesh.n_elements))
        with np.load(cache) as data:
            energies = data["energies"]
            modes = [template.unpack(jnp.asarray(row)) for row in data["modes"]]
    else:
        well = planar.harmonic_well(mesh, spacing, scene.mass_default, omega, scene.voltage_cap)
        solver = planar.make_bound_mode_solver(mesh, spacing)
        zero = mv.scalar(np.zeros((mesh.n_elements[1], 1), dtype=np.float32)).field()
        count = 24 if level == 3 else 12
        centre = scene.mass_default + (1.8 if level == 3 else 1.2) * omega
        energies, modes = solver(scene.mass_default, well, 0.0, zero, centre, count, 224, 7, None, count + 4)
        np.savez(cache, energies=energies, modes=np.stack([m.pack() for m in modes]))
    # Each shell has four real modes per planar oscillator orbital in this lattice copy.
    ground, excited, upper = modes[:4], modes[4:12], modes[12:24]
    print("shells", energies, flush=True)
    if len(modes) != (24 if level == 3 else 12):
        raise ValueError("Incomplete bound-state basis")
    # Choose the copy peaked on vertices. A quarter turn in the charge plane puts the two
    # dipole directions in quadrature, giving a rotating transition density.
    places = planar.cell_middles(mesh, spacing)
    radius = planar.ctx.include_from_algebra(places[0].antinorm())
    s = radius.squared() * (scene.mass_default * omega)
    seed = (-0.5 * s).exp()
    orbital = scene.align_in_shell(MultiChain(seed * stencil.reference, 0 * ground[0][1], 0 * ground[0][2]), ground)
    turns = [planar.ctx.include_from_algebra(planar.smv.x & place)
             + handedness * mv.sa * planar.ctx.include_from_algebra(planar.smv.y & place) for place in places]
    target = MultiChain(*(turn * u for turn, (_, u) in zip(turns, orbital.items())))
    dipole = scene.align_in_shell(target, excited)
    # The last row fixes a common display phase. Only the preceding rows measure occupations.
    shell = tuple(stack(values) for values in zip(*(stencil.amplitudes(mesh, mode) for mode in [*modes, orbital])))
    if level == 2:
        return orbital, dipole, shell, float(energies[4] - energies[0])
    if level == 7:
        high = ring_packet(mesh, spacing, turns[0], s, 2)
        neighbour = ring_packet(mesh, spacing, turns[0], s, 1)
        lower = np.sqrt(1 / 11) * orbital + np.sqrt(10 / 11) * neighbour
        return lower, high, shell, omega
    twice = MultiChain(*(turn * u for turn, (_, u) in zip(turns, target.items())))
    quadrupole = scene.align_in_shell(twice, upper)
    # Give both adjacent dipole transitions an initial coherence.
    lower = np.sqrt(1 / 11) * orbital + np.sqrt(10 / 11) * dipole
    return lower, quadrupole, shell, float(energies[12] - energies[4])


def expand(field: MultiChain, inner: Cubical, outer: Cubical) -> MultiChain:
    """Padding each kind of cell separately preserves its anchor relative to the well."""
    margins = [(n - m) // 2 for n, m in zip(outer.shape, inner.shape)]

    def pad(value):
        sites = value.batch().reshape(-1, *inner.shape)
        larger = jax.tree.map(lambda a: jnp.pad(a, [(0, 0), *[(m, m) for m in margins], (0, 0)]), sites)
        return larger.reshape(-1).field()

    return field.map(pad)


def prepare(mesh: Cubical, spacing: float, charge: float, seed: float, directory: Path, handedness: int, level: int):
    """Gauss's law sets the initial electric field. The stationary circulating state supplies its magnetic field."""
    n_core = 2 * round((16 if level == 7 else 12) / spacing)
    core = Cubical.torus((n_core, n_core))
    name = f"orbitals_{n_core}_{spacing}_{scene.mass_default}_{frequency(level)}_{scene.voltage_cap}.npz"
    if level == 3:
        name = "three_shells_" + name
    lower, excited, shell, gap = circular_modes(core, spacing, directory / name, handedness, level)
    lower, excited = expand(lower, core, mesh), expand(excited, core, mesh)
    electron = planar.normalize(np.sqrt(seed) * lower + np.sqrt(1 - seed) * excited)
    well = planar.harmonic_well(mesh, spacing, scene.mass_default, frequency(level), scene.voltage_cap)
    electric = planar.initial_electric(mesh, spacing, charge, electron)
    _, current = planar.hamiltonian_action(mesh, spacing, scene.mass_default, well, charge, 0 * electric, excited)
    potential = numerical.edge_poisson(mesh, spacing, numerical.transverse_edges(mesh, spacing, current))
    state = stencil.on_grid(mesh, (electron, potential, electric))
    return well, state, shell, gap


def snapshots(spacing: float, charge: float, shell: stencil.Grid):
    """The density lives at the anchors, while the two edge fields and the face field meet at face centres."""
    @jax.jit
    def read(state):
        electron, potential, electric = state
        density = sum((stencil.metric(a) & a).select[0] for a in electron)
        flux = stencil.divergence(electric) / spacing
        residual = flux - (charge / spacing**2) * (density - density.sum() / density.shape[0] / density.shape[1])
        magnetic = stencil.curl(potential) / spacing
        horizontal, vertical = stencil.transverse(electric)
        horizontal = (horizontal + stencil.shift(horizontal, 1, 1)) / 2
        vertical = (vertical + stencil.shift(vertical, 0, 1)) / 2
        margin = (density.shape[0] - shell[0].shape[-1]) // 2
        section = np.s_[margin:-margin, margin:-margin]
        psi = tuple(u[section] for u in electron)
        overlap = sum((stencil.metric(mode[:-1]) & u).select[0].sum(axis=(1, 2))
                      for mode, u in zip(shell, psi))
        bounds = (0, 4, 12, 24) if overlap.shape[0] == 24 else (0, 4, 12)
        population = stack([overlap[a:b].squared().sum() for a, b in zip(bounds, bounds[1:])]) / density.sum()
        # Remove one common phase. The relative phases between cells and between orbitals remain.
        anchor = sum((~mode[-1] * u).sum() for mode, u in zip(shell, psi))
        phase = ~anchor / numerical.scalar_sqrt((stencil.metric(anchor) & anchor).select[0] + 1e-14)
        amplitudes = phase * stack(psi)
        quadratures = jnp.stack([amplitudes.select[0].to_array(),
                                 (-stencil.mv.sa * amplitudes).select[0].to_array()], axis=-1)
        fields = jnp.stack([a.to_array() for a in (density, magnetic, horizontal, vertical)])
        return fields, quadratures, residual.abs().max().to_array(), population.to_array()

    return read


def record(path: Path, n_side: int, spacing: float, charge: float, seed: float, dt: float,
           n_steps: int, n_frames: int, handedness: int = 1, level: int = 2, rephase: bool = True) -> None:
    """A compiled batch of frames keeps the integrator on the device. Only rendered quantities go to disk."""
    started = time.perf_counter()
    mesh = Cubical.torus((n_side, n_side))
    print("grid", mesh.shape, jax.devices(), flush=True)
    well, state, shell, gap = prepare(mesh, spacing, charge, seed, path.parent, handedness, level)
    sponge = planar.radial_sponge(mesh, spacing, 0.39 * n_side * spacing, 0.95)
    advance = stencil.make_step(mesh, spacing, scene.mass_default, charge, dt, 6, well, sponge)
    read = snapshots(spacing, charge, shell)
    print("transition", gap, "setup", time.perf_counter() - started, flush=True)

    def step(state, _):
        # Read in Coulomb gauge in either case. The control run accumulates the
        # longitudinal phase in temporal gauge between successive readouts.
        fixed = stencil.coulomb_gauge(state, spacing, charge)
        return advance(fixed if rephase else state, n_steps), read(fixed)

    chunk = min(24, n_frames)
    assert n_frames % chunk == 0
    compiled = jax.jit(lambda s: jax.lax.scan(step, s, None, length=chunk)).lower(state)
    if "f64" in compiled.as_text():
        raise TypeError("Double precision in the grid step")
    run = compiled.compile()
    movie = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n_frames, 4, n_side, n_side))
    n_core = shell[0].shape[-1]
    spin = np.lib.format.open_memmap(path.with_name(path.stem + "_spin.npy"), mode="w+", dtype=np.float32,
                                     shape=(n_frames, 4, n_core, n_core, 2))
    population = np.empty((n_frames, 3 if level == 3 else 2), dtype=np.float32)
    state, first = jax.block_until_ready(run(state))
    history = [first]
    print("compiled", time.perf_counter() - started, "starting steps", time.time(), flush=True)
    # Keep the readouts resident until the last step. Writing a block to disk between GPU
    # submissions otherwise stalls the next step whenever the filesystem flushes its cache.
    tick = time.perf_counter()
    for _ in range(chunk, n_frames, chunk):
        state, block = run(state)
        history.append(block)
    jax.block_until_ready((state, history))
    elapsed = time.perf_counter() - tick
    print("finished stepping", time.time(), flush=True)
    count = (n_frames - chunk) * n_steps
    peak = 0.0
    for i, (frames, quadratures, error, occupation) in enumerate(history):
        block_slice = slice(i * chunk, (i + 1) * chunk)
        population[block_slice] = np.asarray(occupation)
        peak = max(peak, float(error.max()))
        movie[block_slice] = np.asarray(frames)
        spin[block_slice] = np.asarray(quadratures)
    print("initial and final shell populations", population[[0, -1]], "Gauss", peak, flush=True)
    movie.flush()
    spin.flush()
    np.savez(path.with_suffix(".npz"), population=population, spacing=spacing, dt=dt, stride=n_steps,
             elapsed=elapsed, count=count, gauss=peak, handedness=handedness, seed=seed, level=level, rephase=rephase)
    if count:
        print(f"GPU including readouts {count/elapsed:.1f} full steps/s, {count*n_side**2/elapsed/1e6:.2f} M cells/s")
    print("wall seconds", time.perf_counter() - started, flush=True)
