"""This module sets up the staggered leapfrog's scenes on cubical tori: an electron in a well of mass under a magnetic
field on tori of one, two and three dimensions, an electric potential, a change of gauge, a packet stepped just below
and just above the longest stable step, and rings with a compact direction of two cells, whose length can vary from
place to place. Its entry point draws the diagrams of space and time of the rings and checks the facts the notebook
checks; run with `compact`, it draws only the diagrams (`compact_diagrams`).
"""

from __future__ import annotations

import numpy as np

from examples.standard_model.staggered_leapfrog import core
from examples.util import staggered
from numga import Algebra, NumpyContext, stack, where
from numga.chains import ChainMap, MultiChain
from numga.topology import Cubical

# The space the tori lie in; a torus of fewer dimensions lies along its first axes.
space = Algebra("x+y+z+")
smv = NumpyContext(space).multivector
Position = space.gatype.antivector()                                          # Antivector-
space_axes = stack((smv.x, smv.y, smv.z))                                     # [3] Vector+

# Sites along each axis of every torus, and the length of an edge.
n_sites, spacing = 24, 1.0
shapes = ((n_sites,), (n_sites, n_sites), (n_sites, n_sites, n_sites))
plane = shapes[1]
# The electron's mass in the middle of the well and towards the torus's edge, and the radius over which it rises.
inner_mass, wall_mass, well_radius = 0.5, 2.0, 8.0
# The largest turn of the rotors on the edges along the first axis, as it varies along the last axis.
link_turn = 0.4
# The width of the packet the electron starts as, and where it starts, off the middle of the well.
packet_width = 2.0
start = np.array([6.0, 2.0, 1.0])
# The depth and width of the electric potential's well.
potential_depth, potential_width = 0.8, 5.0
# The time step, and the steps between the states a run keeps.
step, stride = 0.4, 2
# The random fields that probe the rate.
n_probes = 24
seed = 3
# The largest angle of the change of gauge, which rises and falls once across the torus along each axis.
gauge_turn = np.pi
# The electron's mass where it is the same on every cell, the applications of the rate that find the fastest turning,
# the shares of the longest stable step tried, the steps of those runs, and how many times its density the run past
# the limit grows before it is taken to have crashed.
uniform_mass = 1.0
n_iterations = 200
step_shares = np.array([0.995, 1.005])
n_stability_steps = 200
n_stability_frames = n_stability_steps // stride + 1
crash_growth = 1e3
# A torus with a compact direction of two cells along its last axis.
n_compact_sites, n_compact_cells = 32, 2
compact_shape = (n_compact_sites, n_compact_sites, n_compact_cells)
# The ring on which the waves' frequencies are read, the wavenumbers read in turns around it, and the windings
# around the compact direction.
n_ring_sites = 32
ring_wavenumbers = np.arange(n_ring_sites // 2 + 1)
windings = np.array([0, 1])
# The compact lengths in cells and the cell sizes for which the mass is read, and the sites of the ring they extend.
compact_cells = np.arange(2, 9)
cell_sizes = np.array([1.0, 0.5])
n_mass_sites = 4
# A plane wave of the lattice on the torus with a compact direction: its turns around each axis, the last once around
# the two cells, and the seed of its random amplitude on every blade.
wave_turns = np.array([1, 3, 1])
wave_seed = 5
# A ring with a compact direction of two cells, drawn as a square diagram of space across and time up: its sites, the
# width of the packets, the step, a third of the time an edge takes light to cross so that the diagram reads its sites
# three times as finely and light runs at 45 degrees, and the steps of a run, until light from the middle has run once
# around the ring, one row of the diagram at each step.
n_line_sites = 100
line_shape = (n_line_sites, n_compact_cells)
line_width = 3.0
line_factor = 3
line_step = spacing / line_factor
n_line_steps = n_line_sites * line_factor - 1
# Where the packets start along the ring in the run through a well of compact length and the wavenumbers of their
# carriers, the packet the same around the compact direction at rest and the one that turns around it in two halves
# running apart, and the well: how far its differences across the compact direction are scaled down in its middle, and
# its radius.
trap_starts = np.array([-35.0, 0.0])
trap_carriers = np.array([0.0, 1.2])
trap_dip, trap_radius = 0.5, 8.0


def cell_centres(cubical: Cubical, cell_spacing: float) -> tuple[Position, ...]:
    """The middle of every cell of `cubical`, grade by grade (`Position-[N[k]]`), measured from the torus's middle
    vertex, with edges of length `cell_spacing`."""
    shape = np.asarray(cubical.shape)
    padding = ((0, 0), (0, 3 - cubical.n_dim))
    centres = []
    for grade in range(cubical.n_dim + 1):
        anchors = cubical.coordinates[cubical.anchors[grade]]                 # [N[grade], n_dim]
        # A cell reaches one step from its anchor to its far corner along each axis it spans.
        spans = (cubical.coordinates[cubical.elements[grade][:, -1]] - anchors) % shape
        coordinates = np.pad((anchors + 0.5 * spans - shape // 2) * cell_spacing, padding)
        centres.append(smv.vector(coordinates).dual().field())
    return tuple(centres)


def well_masses(cubical: Cubical) -> MultiChain:
    """The electron's mass on every cell (`MultiChain(Scalar+)`), `inner_mass` in the middle of the torus and rising
    towards `wall_mass` over `well_radius`."""
    return MultiChain(*(
        core.ctx.include_from_algebra(
            wall_mass - (wall_mass - inner_mass) * (-0.5 * (centre.antinorm() / well_radius).squared()).exp()
        )
        for centre in cell_centres(cubical, spacing)
    ))


def uniform_masses(cubical: Cubical, mass: float) -> MultiChain:
    """The mass `mass` on every cell (`MultiChain(Scalar+)`)."""
    return MultiChain(*(core.mv.scalar(np.full((count, 1), mass)).field() for count in cubical.n_elements))


def link_angles(cubical: Cubical) -> np.ndarray:
    """The angle of the rotor on every edge (`[E]`): `link_turn` times a sine of the place along the last axis on the
    edges along the first axis, and nothing on the others."""
    along_first = np.repeat(staggered.cell_kinds(cubical, 1)[:, 0], cubical.n_vertices)   # [E]
    across = (space_axes[cubical.n_dim - 1] & cell_centres(cubical, spacing)[1]).to_array().ravel()   # [E]
    return link_turn * along_first * np.sin(2 * np.pi * across / (n_sites * spacing))


def envelope(cubical: Cubical, middle: np.ndarray) -> core.Scalar:
    """A round packet of width `packet_width` about `middle` (`[3]`), read at the vertices (`Scalar+[V]`)."""
    places = cell_centres(cubical, spacing)[0] - smv.vector(middle).dual()    # Position-[V]
    return core.ctx.include_from_algebra((-0.5 * (places.antinorm() / packet_width).squared()).exp())


def potential(cubical: Cubical) -> MultiChain:
    """The electron's potential energy on every cell (`MultiChain(Scalar+)`), a well `potential_depth` deep and
    `potential_width` wide in the middle of the torus."""
    return MultiChain(*(
        core.ctx.include_from_algebra(
            -potential_depth * (-0.5 * (centre.antinorm() / potential_width).squared()).exp()
        )
        for centre in cell_centres(cubical, spacing)
    ))


def probes(cubical: Cubical) -> MultiChain:
    """`n_probes` electrons of random values on every cell (`[n_probes] MultiChain(Electron+)`), which hold some of
    every way the electron turns."""
    rng = np.random.default_rng(seed)
    return MultiChain(*(core.mv.even(rng.normal(size=(n_probes, cells, 4))).field() for cells in cubical.n_elements))


def gauge_angles(cubical: Cubical) -> core.Scalar:
    """The angle of a smooth change of gauge at every vertex (`Scalar+[V]`), a sine along each of the first two axes,
    `gauge_turn` at the most."""
    wavenumber = 2 * np.pi / (n_sites * spacing)
    vertices = cell_centres(cubical, spacing)[0]                              # Position-[V]
    return core.ctx.include_from_algebra(
        0.5 * gauge_turn * ((wavenumber * (smv.x & vertices)).sin() + (wavenumber * (smv.y & vertices)).sin())
    )


def trial_steps(largest_rate: core.Scalar) -> np.ndarray:
    """The steps tried (`[2]`), each a share `step_shares` of the longest stable step, two over `largest_rate`
    (`[] Scalar+`)."""
    return step_shares * 2.0 / float(largest_rate.to_array())


def spanning(cubical: Cubical, axis: int) -> MultiChain:
    """One on the cells of `cubical` that span `axis`, and nothing on the others (`MultiChain(Scalar+)`)."""
    return MultiChain(*(
        core.mv.scalar(np.repeat(staggered.cell_kinds(cubical, grade)[:, axis], cubical.n_vertices)[:, None].astype(float))
        .field()
        for grade in range(cubical.n_dim + 1)
    ))


def plane_waves(cubical: Cubical, cell_size: float) -> core.Scalar:
    """Waves along the first axis of a ring with a compact last axis, one for each winding around the compact
    direction and each wavenumber in turns around the ring (`[n_windings, n_wavenumbers] Scalar+[V]`), read at the
    vertices with edges of length `cell_size`."""
    vertices = cell_centres(cubical, cell_size)[0]                            # Position-[V]
    along = ((2 * np.pi / (cubical.shape[0] * cell_size)) * (smv.x & vertices)).to_array().ravel()   # [V]
    around = ((2 * np.pi / (cubical.shape[-1] * cell_size)) * (space_axes[cubical.n_dim - 1] & vertices)).to_array().ravel()   # [V]
    waves = np.cos(ring_wavenumbers[None, :, None] * along) * np.cos(windings[:, None, None] * around)
    return core.mv.scalar(waves[..., None]).field()


def lattice_wave(cubical: Cubical, wavenumbers: np.ndarray, amplitude: core.Placed) -> tuple[core.Placed, ...]:
    """A plane wave of the lattice of `wavenumbers` along the axes of `cubical` (`[n_dim]`) at the middle of every cell,
    grade by grade (`Placed+[N[k]]`): `amplitude` (`[] Placed+`) turned in `sa` by the wave's phase there."""
    phases = [
        (wavenumbers * (space_axes[:cubical.n_dim] & centre)).sum(axis=0) for centre in cell_centres(cubical, spacing)
    ]                                                                         # Scalar+[N[k]] each
    return tuple((core.jmv.sa * core.jctx.include_from_algebra(phase)).exp() * amplitude for phase in phases)


def wave_amplitude() -> core.Placed:
    """A random even element of space joined with the internal algebra (`[] Placed+`), some of every blade."""
    return core.jmv.even(np.random.default_rng(wave_seed).normal(size=2 ** (core.joined.n_dimensions - 1)))


def line_packet(cubical: Cubical, middle: float, winding: int, carrier: float) -> core.Scalar:
    """A packet of width `line_width` about `middle` along the first axis of a ring with a compact last axis, on a
    carrier of wavenumber `carrier` along the ring, the same around the compact direction for `winding` nothing and
    turning `winding` times around it otherwise, read at the vertices (`Scalar+[V]`)."""
    vertices = cell_centres(cubical, spacing)[0]                              # Position-[V]
    along = (smv.x & vertices) - middle                                       # Scalar+[V]
    around = (2 * np.pi * winding / (cubical.shape[-1] * spacing)) * (space_axes[cubical.n_dim - 1] & vertices)
    return core.ctx.include_from_algebra((-0.5 * (along / line_width).squared()).exp() * (carrier * along).cos() * around.cos())


def line_shrink(cubical: Cubical) -> MultiChain:
    """The factor on the differences across the compact last axis on every cell of a ring (`MultiChain(Scalar+)`): one
    far from the middle of the ring and `1 - trap_dip` in it, over `trap_radius`."""
    return MultiChain(*(
        core.ctx.include_from_algebra(1 - trap_dip * (-0.5 * (smv.x & centre).squared() / trap_radius ** 2).exp())
        for centre in cell_centres(cubical, spacing)
    ))


def winding_wave(cubical: Cubical, cell_size: float) -> core.Scalar:
    """A wave the same along the first axis that turns once around the compact last axis, read at the vertices with
    edges of length `cell_size` (`Scalar+[V]`)."""
    vertices = cell_centres(cubical, cell_size)[0]                            # Position-[V]
    around = (2 * np.pi / (cubical.shape[-1] * cell_size)) * (space_axes[cubical.n_dim - 1] & vertices)
    return core.ctx.include_from_algebra(around.cos())


def stability_run(start_field: MultiChain, split: ChainMap, rate: ChainMap, steps: np.ndarray) -> list[tuple[MultiChain, MultiChain]]:
    """The field `start_field` stepped under `rate` at each of `steps` (`[2]`, just below and just above the longest
    stable step) side by side, every `stride` steps, until the run past the limit has grown to `crash_growth` times its
    start's density, where the run crashes, or for `n_stability_steps` (`[n_taken]` pairs of `MultiChain(Electron+)`)."""
    duality = core.electron_duality
    first = (duality(start_field) & start_field).select[0]                    # [] Scalar+
    taken = []
    for below, above in zip(*(core.field_states(start_field, split, rate, run_step, n_stability_steps, stride) for run_step in steps)):
        taken.append((below, above))
        if (duality(above) & above).select[0] > crash_growth * first:
            break
    return taken


# --- entry point ----------------------------------------------------------------------
def packet(cubical: Cubical, value: core.Electron, Field) -> MultiChain:
    """A field of `Field` that holds `value` times the packet about `start` on the vertices and nothing on the other
    cells (`MultiChain(Field+)`)."""
    return MultiChain.zeros(core.ctx, cubical.n_elements, Field) + MultiChain(envelope(cubical, start) * value)


def main() -> None:
    mv, Electron = core.mv, core.Electron
    duality = core.electron_duality
    compact_diagrams()

    # The packet on the planar torus with the same mass on every cell and no magnetic field, stepped just below and
    # just above the longest stable step until the run past it crashes.
    plane_torus = Cubical.torus(plane)
    uniform_split, uniform_dirac, uniform_mass_term = core.leapfrog(
        plane_torus, plane_torus.coboundary * Electron, Electron, uniform_masses(plane_torus, uniform_mass), spacing,
    )
    uniform_rate = uniform_dirac - uniform_mass_term
    largest = core.largest_rate(uniform_rate, probes(plane_torus).map(lambda chain: chain[0]), n_iterations)
    stability = stability_run(packet(plane_torus, mv.scalar(), Electron), uniform_split, uniform_rate, trial_steps(largest))

    # The rates of the electron in the well of mass under the magnetic field on tori of one, two and three dimensions,
    # of odd fields and fields of every grade on the planar torus, and of the electron in a changed gauge.
    tori = [Cubical.torus(shape) for shape in shapes]
    links = [(link_angles(cubical) * mv.sa).exp() for cubical in tori]
    cases = [core.leapfrog(cubical, ChainMap.coboundary(cubical, rotors * Electron), Electron, well_masses(cubical), spacing)
             for cubical, rotors in zip(tori, links)]
    grade_cases = [core.leapfrog(tori[1], ChainMap.coboundary(tori[1], links[1] * Field), Field, well_masses(tori[1]), spacing)
                   for Field in (core.OddField, core.FullField)]
    vertex_turns = (mv.sa * gauge_angles(tori[1])).exp()                      # PhaseRotor+[V]
    gauge = tori[1].anchor(MultiChain(vertex_turns))                          # MultiChain(Rotor+)
    tails, heads = (tori[1].incidence[1, 0] * vertex_turns).batch()           # [2, E] Rotor+
    turned_links = tails * links[1] * heads.reverse()                         # [E] Rotor+
    turned = core.leapfrog(tori[1], ChainMap.coboundary(tori[1], turned_links * Electron), Electron, well_masses(tori[1]), spacing)
    # Random fields on every torus, odd and of every grade on the planar one.
    torus_probes = [probes(cubical).map(lambda chain: chain[:2]) for cubical in tori]   # [2] MultiChain(Electron+) each
    grade_probes = [torus_probes[1] * mv.s, torus_probes[1] + torus_probes[1] * mv.s]
    grade_dualities = [(mv.t >> Field).dual_inverse() for Field in (core.OddField, core.FullField)]
    well = potential(tori[1])
    half_turns = well.map(lambda energy: (mv.sa * (-0.5 * step) * energy).exp())

    # The frequencies of waves on a ring with a compact direction, and the masses of compact directions.
    ring = Cubical.torus((n_ring_sites, n_compact_cells))
    ring_split, ring_dirac, ring_mass_term = core.leapfrog(ring, ring.coboundary * Electron, Electron, uniform_masses(ring, 0.0), spacing)
    waves = MultiChain.zeros(core.ctx, ring.n_elements, Electron) + MultiChain(plane_waves(ring, spacing) * mv.scalar())
    ring_frequencies = core.squared_frequencies(ring_split, ring_dirac - ring_mass_term, step, waves)
    wavenumbers = mv.scalar(((2 / spacing) * np.sin(np.pi * ring_wavenumbers / n_ring_sites))[:, None])

    def winding_mass(n_cells: int, size: float) -> core.Scalar:
        torus = Cubical.torus((n_mass_sites, n_cells))
        split, dirac, mass_term = core.leapfrog(torus, torus.coboundary * Electron, Electron, uniform_masses(torus, 0.0), size)
        wave = MultiChain.zeros(core.ctx, torus.n_elements, Electron) + MultiChain(winding_wave(torus, size) * mv.scalar())
        return core.squared_frequencies(split, dirac - mass_term, step * size, wave).square_root()

    compact_masses = stack([stack([winding_mass(n_cells, size) for n_cells in compact_cells]) for size in cell_sizes])

    # checks
    def kept_form(field: MultiChain, split: ChainMap, rate: ChainMap, field_duality) -> core.Scalar:
        return (field_duality(field) & (field + step * 0.5 * (rate(field) - split(rate(field))))).select[0]

    # Every rate maps each half of its split into the other, and is skew in the form of its duality map.
    for (split, dirac, mass_term), field_duality, fields in zip(
        cases + grade_cases + [turned, (uniform_split, uniform_dirac, uniform_mass_term)],
        [duality] * 3 + grade_dualities + [duality, duality],
        torus_probes + grade_probes + [torus_probes[1], torus_probes[1]],
    ):
        rate = dirac - mass_term
        assert not (split * rate + rate * split)
        first, second = fields.map(lambda chain: chain[0]), fields.map(lambda chain: chain[1])
        skewness = (field_duality(first) & rate(second)).select[0] + (field_duality(rate(first)) & second).select[0]
        assert skewness.abs() < 1e-12 * (field_duality(first) & first).select[0]
        # One step keeps the form while it changes the density.
        stepped = list(core.field_states(first, split, rate, step, 1, 1))[-1]
        assert (kept_form(stepped, split, rate, field_duality) / kept_form(first, split, rate, field_duality) - 1).abs() < 1e-12
        assert ((field_duality(stepped) & stepped).select[0] / (field_duality(first) & first).select[0] - 1).abs() > 1e-6
    # With the potential on the edges along time, one step keeps the form with the half turns in it, and not the free one.
    potential_rate = cases[1][1] - cases[1][2]
    start_probe, after_probe = core.time_link_states(torus_probes[1].map(lambda chain: chain[0]), cases[1][0], potential_rate, half_turns, step, 1, 1)
    potential_forms = stack([
        (duality(field) & (turns * field + step * 0.5 * (potential_rate(field) + cases[1][0](potential_rate(field))))).select[0]
        for field in (start_probe, after_probe) for turns in (half_turns, 1)
    ])                                                                        # [4] Scalar+
    assert (potential_forms[2] / potential_forms[0] - 1).abs() < 1e-12
    assert (potential_forms[3] / potential_forms[1] - 1).abs() > 1e-6
    # The rate in the turned gauge on the turned field is the turned rate, and around every face the rotors turn by
    # the flux through it, the same in either gauge.
    gauged = gauge * (cases[1][1] - cases[1][2])(torus_probes[1]) - (turned[1] - turned[2])(gauge * torus_probes[1])
    assert ((duality(gauged) & gauged).select[0] < 1e-20 * (duality(torus_probes[1]) & torus_probes[1]).select[0]).all()

    def face_products(link_rotors: core.PhaseRotor) -> core.PhaseRotor:
        # The ordered product of the rotors on the four edges around every face of the planar torus.
        face_links = where(tori[1].orientation[1] > 0, link_rotors[..., tori[1].boundary_indices[1]],
                           link_rotors[..., tori[1].boundary_indices[1]].reverse())   # [F, 4] Rotor+
        return face_links[..., 0] * face_links[..., 1] * face_links[..., 2] * face_links[..., 3]

    fluxes = tori[1].d[1] * (mv.sa * link_angles(tori[1])).field()           # Bivector+[F]
    face_turns = face_products(links[1])                                      # [F] Rotor+
    assert ((face_turns - fluxes.exp().batch()).scalar_norm_squared() < 1e-24).all()
    assert ((face_products(turned_links) - face_turns).scalar_norm_squared() < 1e-24).all()
    # The largest rate is that of the field alternating from cell to cell: just below the limit it sets the packet stays
    # bounded, and just above it the run crashes.
    assert (largest - (4 * plane_torus.n_dim / spacing ** 2 + uniform_mass ** 2) ** 0.5).abs() < 1e-2
    below_densities = stack([(duality(below) & below).select[0] for below, _ in stability])
    assert (below_densities / below_densities[0]).max() < 2
    assert len(stability) < n_stability_frames
    # On a compact direction the squared frequencies read from the step are the squared wavenumbers plus the squared
    # mass of each winding, and the masses are `2 * sin(pi * h / length) / h`.
    masses_of_windings = (2 / spacing) * np.sin(np.pi * windings / n_compact_cells)
    assert ((ring_frequencies - (wavenumbers.squared() + masses_of_windings[:, None] ** 2)).abs() < 1e-9).all()
    assert ((compact_masses - 2 * np.sin(np.pi / compact_cells[None, :]) / cell_sizes[:, None]).abs() < 1e-9).all()


def compact_diagrams() -> None:
    """Steps a packet the same around a compact direction of two cells beside one that turns around it, and the two
    together through a well of compact length, on a ring, saving each run whole as a diagram of space and time, and
    checks the coboundary and the derivative on a plane wave of the lattice on the compact torus."""
    from examples.standard_model.staggered_leapfrog import render
    from examples.util.animation import save_figure
    from examples.util.panels import image_figure

    mv, Electron = core.mv, core.Electron
    duality = core.electron_duality

    # Placed on the blades of its cells, a plane wave of the lattice on the compact torus, and the coboundary and the
    # derivative applied to it, placed the same way.
    compact_torus = Cubical.torus(compact_shape)
    coboundary = compact_torus.coboundary * Electron
    _, free_dirac, _ = core.leapfrog(compact_torus, coboundary, Electron, uniform_masses(compact_torus, 0.0), spacing)
    lattice_wavenumbers = 2 * np.pi * wave_turns / (np.asarray(compact_torus.shape) * spacing)   # [3]
    lattice_waves = lattice_wave(compact_torus, lattice_wavenumbers, wave_amplitude())   # Placed+[N[k]] each
    placed_wave = staggered.on_cells(lattice_waves, compact_torus, core.joined_axes, core.jmv.t, core.Held).map(core.ctx.include_from_algebra)
    wave_coboundary, wave_derivative = coboundary(placed_wave), free_dirac(placed_wave)

    # A ring with a compact direction of two cells: a packet the same around the compact direction beside one that turns
    # around it, from the middle of the ring, and the two together through a well of compact length.
    line = Cubical.torus(line_shape)
    massless = uniform_masses(line, 0.0)
    line_split, line_dirac, line_mass_term = core.leapfrog(line, line.coboundary * Electron, Electron, massless, spacing)
    line_rate = line_dirac - line_mass_term
    shrink = line_shrink(line)
    trap_split, trap_dirac, trap_mass_term = core.leapfrog(
        line, core.scaled_coboundary(line, Electron, spanning(line, line.n_dim - 1), shrink), Electron, massless, spacing,
    )
    trap_rate = trap_dirac - trap_mass_term
    empty = MultiChain.zeros(core.ctx, line.n_elements, Electron)
    line_packets = [empty + MultiChain(line_packet(line, 0.0, winding, 0.0) * mv.scalar()) for winding in windings]
    trapped_packet = empty + MultiChain(sum(
        line_packet(line, middle, winding, carrier) for middle, winding, carrier in zip(trap_starts, windings, trap_carriers)
    ) * mv.scalar())
    light_cone = [list(core.field_states(packet_field, line_split, line_rate, line_step, n_line_steps, 1)) for packet_field in line_packets]
    trapped = list(core.field_states(trapped_packet, trap_split, trap_rate, line_step, n_line_steps, 1))
    # Each run is drawn whole, as one diagram of space and time.
    no_well = 0 * line_packet(line, 0.0, 0, 0.0)                              # Scalar+[V]
    save_figure(image_figure(render.spacetime_picture((line, line), light_cone, line_factor, (no_well, no_well))),
                "staggered_leapfrog_light_cone")
    trap_depth = (1 - shrink[0]) / trap_dip                                   # Scalar+[V]
    save_figure(image_figure(render.spacetime_picture((line,), [trapped], line_factor, (trap_depth,))),
                "staggered_leapfrog_compact_trap")

    # checks
    assert not (trap_split * trap_rate + trap_rate * trap_split)
    # On a plane wave of the lattice, placed on the blades of its cells, the coboundary is `-t` times the outer product
    # of the wave's vector of differences across an edge with the wave, which signs every facet by the outer product of
    # the direction across it with its blade, and the coboundary less its adjugate is `-t` times their geometric product.
    differences = (core.joined_axes * (2 * np.sin(lattice_wavenumbers * spacing / 2) / spacing)).sum(axis=0)   # [] Vector+
    for applied, product in ((wave_coboundary, differences ^ (core.jmv.sa * core.Placed)),
                             (wave_derivative, differences * (core.jmv.sa * core.Placed))):
        expected = staggered.on_cells(tuple(-core.jmv.t * product(wave) for wave in lattice_waves), compact_torus,
                                      core.joined_axes, core.jmv.t, core.Held).map(core.ctx.include_from_algebra)
        difference = applied - expected
        assert (duality(difference) & difference).select[0] < 1e-24 * (duality(expected) & expected).select[0]
    # On the ring, the packet the same around the compact direction runs on the light cone, out to the ends of the ring
    # halfway through the run, and the packet that turns around it stays well inside; through the well of compact length
    # the step keeps its form.
    halfway = n_line_steps // 2
    far = mv.scalar(((smv.x & cell_centres(line, spacing)[0]).abs() > 0.8 * halfway * line_step)[:, None].astype(float)).field()
    on_cone, inside_cone = (
        (far * densities).sites.sum() / densities.sites.sum()
        for densities in (core.half_densities(run[halfway], line, line_split, duality).sum(axis=0) for run in light_cone)
    )
    assert on_cone > 0.8 and inside_cone < 1e-3
    trap_forms = stack([
        (duality(field) & (field + line_step * 0.5 * (trap_rate(field) - trap_split(trap_rate(field))))).select[0]
        for field in trapped
    ])                                                                        # [n_line_steps + 1] Scalar+
    assert ((trap_forms / trap_forms[0] - 1).abs() < 1e-9).all()

if __name__ == "__main__":
    import sys

    {"compact": compact_diagrams}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
