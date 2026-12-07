"""Standalone browser WebGPU page for a fly-through of the three-dimensional electron of `spatial`, bound in potential
wells on a periodic cubical torus.

The page steps the electron live with the leapfrog of `spatial.leapfrog`, written out cell by cell in the `numga`
WGSL dialect: each of the eight kinds of cell takes the coboundary from its facets and the coboundary run back from
the cells it is a facet of, every value carried across half a link by a rotor in `sa`, and its own rest mass, with the
sign of its grade, as `planar.mass_well_hamiltonian` makes them; the two halves of the temporal parity step in turn,
each turned by half a step of the potential on the time links either side of its update, as
`exact_modes.time_link_stepped` steps them. Which facets a cell reads, with which sign, and which of them lies a step
on is read off `Cubical.d` and `Cubical.coboundary_edges` of a torus, so the page's step is the one `numga` takes. The
field is held in sixteen-bit floats, two components to a word, and every step's arithmetic is done in thirty-two; the
rotors of the half links and of the time links are made once, whenever the wells or the field change.

The page finds its levels itself, behind the picture: a block of states, each kept to one sector of the wells'
symmetries, is filtered round after round, each state by a rollout weighed by its own level's turning as
`examples.util.exact_modes` filters its blocks, and turned into the eigenstates of the energy within each sector; the
level diagram draws the levels so found, and a level shown is one of the block's states.
The state is stepped once a displayed frame, at most `most_steps` times a second of wall time, and its colours and phase
are read in a frame that turns with the shown level's energy less a visible turn a step, so that the level's phase
turns once in `turn_seconds` while beats between levels and transients go at their own pace. Its three colours, each one real combination of a site's components, are painted into a small three-dimensional texture,
which a tracer after `numga.render.volumes`'s tracer of a torus reads with the hardware's interpolation, as a glowing
volume or as the surface on which the density crosses a level.

    python -m examples.standard_model.fine_structure.spatial_web first
    python -m examples.standard_model.fine_structure.spatial_web chosen <combinations.npz>

writes `electron_webgpu.html` beside this module for the box cut into cells of side `spatial_scenarios.page_spacing`,
its colours the sizes of the components through `xt`, `yt` and `zt`, or the combinations `spatial_scenarios` chose
and kept.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from examples.standard_model.fine_structure import spatial
from examples.standard_model.fine_structure import spatial_scenarios as scenarios
from examples.util import staggered
from numga import stack
from numga.render import volumes
from numga.topology import Cubical
from numga.wgsl import Layout, compile, sampled
from numga.wgsl.page import encoded, write_page
from numga.wgsl.runner import coefficients

mv = spatial.mv
page_path = Path(__file__).parent / "electron_webgpu.html"
template_path = Path(__file__).parent / "spatial_web_template.html"
# The diagram's energies run from the mass to `top` level spacings above it, past the top of the lowest four shells;
# the scenes, their wells and field and the numbers they follow from are `spatial_scenarios`'.
top = scenarios.shells + 1.2
# The canvas of the fly-through and of the level diagram below it, in points.
view_size, levels_size = (640, 400), (640, 240)
# How many times as finely as the vertices the colours are painted for the tracer, and the tracer's samples per pixel side.
paint_factor, samples_per_side = 2, 1
# The tracer's look: the share of a colour below which it shows nothing, how much a unit length at full strength hides,
# and the shading of a place by the lamp; the surface's level as a share of the density's exposure.
glow_floor, glow_opacity, glow_shading = 0.12, 0.35, 0.5
# The floor of the views read against the density, the spin and the phase, which show the electron to the edges of
# its field as the field's own colours do.
quiet_floor = 0.02
surface_level, surface_opacity = 0.25, 8.0
# The share of a well's marking ball that shows through the iso-surface where the surface covers it; the glow hides
# nothing it does not dim.
ball_through = 0.4
# How often a ray reads the colours in the width of one of their texels, and half the angle the view spans from
# bottom to top. The rays reach as far as `reach`, beyond anywhere the eye is flown, so that the box shows whole from
# far off; the grid's lines are spaced for a view reaching `grid_reach_share` of the box along `x`.
readings_per_texel, half_angle, reach, grid_reach_share = 2.0, 0.55, 1e5, 0.65
# The eye at the start, facing the middle of the box from `eye_distance` away, looking along the direction
# `eye_azimuth` around from `x` towards `y` and `eye_elevation` up towards `z`: diagonally across the wells' axis and
# down onto it from above, off the planes of the grid, and far enough that the highest shell the solve covers, whose
# classical diameter is `fill` of the box's short side about each well, shows whole in the default scene.
eye_distance, eye_azimuth, eye_elevation = 6.0 * scenarios.ell, 0.85, -0.42
# The exposure's percentile over a state's sites and phases.
exposure_percentile = 99.3
# The most steps of the leapfrog a second of wall time, however fast the display or the GPU, and the time the shown
# level's phase takes to turn once, read in the frame that turns with its energy, at that many steps a second.
most_steps, turn_seconds = scenarios.most_steps, 2.0
# A filtered span's energies within `level_width` of one another belong to one level, a share of the wells' level
# spacing; a state earns the name of a mode where one step takes it from itself turned by its own turn by less than
# `mode_residual` of its size, just above the floor the field's sixteen-bit storage sets, where a level polished round
# after round comes to rest (`spatial_web_frames`, about a thousandth).
level_width, mode_residual = 0.05, 2e-3
# A refined estimate fades into the picture over about this many seconds.
fade_seconds = 1.0
# The level diagram's block: `n_slots` states, enough for the lowest three orbital levels with the electron's four
# copies and two spins in each, the turnings of a π level both, given to the sectors of the wells' symmetries as the
# wells' shells predict their levels, from the levels along the axis solved on `n_axial` places (the lowest
# `n_axial_levels` of them); each round filters every state at its own level over a rollout as long as the level
# spacing takes to turn `round_turns` radians, so that its band is the same share of the spacing at every speed, a
# state not yet within `near_residual` of a mode over one of `wide_turns`, whose wider band catches a level a few
# spacings off. The rounds have at least `solve_ms` of the GPU's time a displayed frame, which a frame holds at sixty a
# second beside the picture.
n_slots, round_turns, wide_turns, near_residual, solve_ms = 32, 20.0, 4.0, 0.03, 5.0
# A state is drawn once it has stood near a mode for `hold_rounds` rounds in a row, and stays drawn until it has stood
# away from one as many rounds.
hold_rounds = 3
n_axial, n_axial_levels = 256, 6
# The parts the vertices are summed in on the GPU, and the levels the exposure's percentile is read between.
n_parts, n_counts = 64, 128
# The plane across the grey axis of colour space, in which the colour measure reads a colour's hue.
hue_plane = np.array([[1 / np.sqrt(2), -1 / np.sqrt(2), 0.0], [1 / np.sqrt(6), 1 / np.sqrt(6), -2 / np.sqrt(6)]])
# The ramp of the density view, and the two inks of the orbital view, one for each sense of turning about the axis.
density_ramp = np.array([1.0, 0.62, 0.22])
turning_inks = np.array([[1.0, 0.55, 0.12], [0.15, 0.6, 1.0]])
# The grey of a place where the field carries no spin, or turns neither way about the wells' axis.
still_grey = 0.6
# An electron at rest of positive energy, `rest_parity(at_rest) == at_rest` on a vertex, as the hydrogen molecule's.
at_rest = ((mv.scalar() + mv.ta) / np.sqrt(2)).cast(spatial.Electron)        # [] Electron+
# On a cell of odd grade, where the rest mass enters with the other sign, an electron at rest of positive energy.
at_rest_odd = ((mv.scalar() - mv.ta) / np.sqrt(2)).cast(spatial.Electron)   # [] Electron+
# A half link's turn in the plane of the charge.
Turn = (mv.scalar() + mv.sa).gatype                                           # Rotor+
# The four internal blades a cell's value has a component on; a site's real components are read through their reverses.
internal_blades = stack((mv.scalar(), mv.ts, mv.ta, mv.sa))                    # [4] Electron+
# The rotation of a site's thirty-two real components whose first three rows read the components through `xt`, `yt`
# and `zt`: the scalar parts of the edges along `x`, `y` and `z`, the second, third and fourth kinds of cell.
shown_components = (4, 8, 12)
first_components = np.eye(32)[list(shown_components) + [index for index in range(32) if index not in shown_components]]   # [32, 32]


class Compiled(NamedTuple):
    """A program of the dialect and the layout of its buffers."""
    program: Any
    layout: Layout


# --- plumbing -------------------------------------------------------------------------
def cell_kinds(cubical: Cubical) -> list[tuple[int, np.ndarray]]:
    """The eight kinds of cell as the electron's chains hold them, grade after grade: each kind's grade and the axes it
    spans (`[3]` of zero and one)."""
    return [(grade, spans) for grade in range(cubical.n_dim + 1) for spans in staggered.cell_kinds(cubical, grade)]


def facets(cubical: Cubical) -> list[list[tuple[int, np.ndarray, float, bool, int]]]:
    """For each kind of cell, the entries of the coboundary into a cell of that kind (`Cubical.d`), read at the middle
    of the torus: the kind of each facet, its anchor's step from the cell's anchor (`[3]`), the entry's sign, whether
    the facet lies a step on along the axis it is crossed by (`Cubical.coboundary_edges`), and that axis."""
    kinds = cell_kinds(cubical)
    first_kind = np.cumsum([0] + [len(staggered.cell_kinds(cubical, grade)) for grade in range(cubical.n_dim + 1)])
    n_sites = cubical.n_vertices
    middle = np.asarray(cubical.shape) // 2
    site = int(np.ravel_multi_index(middle, cubical.shape))
    entries = [[] for _ in kinds]
    for grade, (derivative, far_edges) in enumerate(zip(cubical.d, cubical.coboundary_edges)):
        for within, spans in enumerate(staggered.cell_kinds(cubical, grade + 1)):
            row = within * n_sites + site
            chosen = derivative.rows == row
            for column, sign, edge in zip(derivative.columns[chosen], derivative.cells[chosen], far_edges[chosen]):
                facet = first_kind[grade] + column // n_sites
                offset = (cubical.coordinates[column % n_sites] - middle + 1) % np.asarray(cubical.shape) - 1
                axis = int(np.argmax(spans & (1 - kinds[facet][1])))
                entries[first_kind[grade + 1] + within].append((int(facet), offset, float(sign), bool(edge >= 0), axis))
    return entries


# A cell's value held in sixteen-bit floats, two components to a word, and widened to thirty-two bits for arithmetic:
# its components on `1`, `ts`, `ta` and `sa`, each read by pairing.
packing = """
fn unpacked(held: vec2<u32>) -> Electron {
    let first = unpack2x16float(held.x);
    let second = unpack2x16float(held.y);
    return (first.x * one + first.y * mv.ts + second.x * mv.ta + second.y * mv.sa).cast(Electron);
}

fn packed(value: Electron) -> vec2<u32> {
    return vec2<u32>(pack2x16float(vec2<f32>(value.scalar_product(one), value.scalar_product(mv.ts))),
                     pack2x16float(vec2<f32>(value.scalar_product(mv.ta), -value.scalar_product(mv.sa))));
}
"""


def step_source(cubical: Cubical) -> str:
    """The leapfrog's rate in the dialect, from the coboundary's entries (`facets`): each kind of cell has a function
    for the rate of one half of the field there, `-sa` times the Hamiltonian of `planar.mass_well_hamiltonian` on that
    half, its coboundary from its facets, less the coboundary run back from the cells it is a facet of; and a function
    for that Dirac operator of the whole field."""
    kinds = cell_kinds(cubical)
    entries = facets(cubical)

    def beside(offset: np.ndarray) -> str:
        return "site" if not offset.any() else f"beside(site, vec3<i32>({', '.join(str(int(o)) for o in offset)}))"

    def dirac(kind: int, read) -> list[str]:
        """The lines that name the cells beside a cell of `kind` and sum the Dirac operator there of the values
        `read` gives for them."""
        lines = []
        # From each facet, carried to the cell's middle by a half link: outgoing from this cell to its far facet,
        # and the reverse of the near facet's outgoing half link into this cell.
        covariant = []
        for number, (facet, offset, sign, far, axis) in enumerate(entries[kind]):
            lines.append(f"    let facet_{number} = {facet}u * n_sites + {beside(offset)};")
            turn = f"turns[3u * here + {axis}u]" if far else f"turns[3u * facet_{number} + {axis}u].reverse()"
            covariant.append(f"{sign} * {turn} * {read(f'facet_{number}')}")
        # From each cell this one is a facet of, the entry run back: its rotor reversed.
        codifferential = []
        for coface, coface_entries in enumerate(entries):
            for facet, offset, sign, far, axis in coface_entries:
                if facet != kind:
                    continue
                number = len(codifferential)
                lines.append(f"    let coface_{number} = {coface}u * n_sites + {beside(-offset)};")
                turn = f"turns[3u * coface_{number} + {axis}u].reverse()" if far else f"turns[3u * here + {axis}u]"
                codifferential.append(f"{sign} * {turn} * {read(f'coface_{number}')}")
        derivative = " - ".join(filter(None, ["(" + " + ".join(covariant) + ")" if covariant else "",
                                              "(" + " + ".join(codifferential) + ")" if codifferential else ""]))
        if not covariant:
            derivative = "-" + derivative
        return lines + [f"    let dirac = ({derivative}) / spacing;"]

    functions = []
    for kind, (grade, _) in enumerate(kinds):
        parity = 1 - 2 * (grade % 2)
        halved = lambda cell, parity=parity: f"half_of(unpacked(source[base + {cell}]), {-parity}.0 * which)"
        functions.append("\n".join([f"fn rate_{kind}(base: u32, site: u32, which: f32) -> Electron {{",
                                     f"    let here = {kind}u * n_sites + site;"] + dirac(kind, halved) + [
                                     f"    let own = half_of(unpacked(source[base + here]), {parity}.0 * which);",
                                     f"    return -mv.sa * (mv.sa * dirac - {parity}.0 * rest_mass * (mv.tsa * own * mv.s));",
                                     "}"]))
        whole = lambda cell: f"unpacked(source[base + {cell}])"
        functions.append("\n".join([f"fn dirac_{kind}(base: u32, site: u32) -> Electron {{",
                                     f"    let here = {kind}u * n_sites + site;"] + dirac(kind, whole) + ["    return dirac;", "}"]))
    last = len(kinds) - 1
    rates = "\n".join(f"    if (kind == {kind}u) {{ return rate_{kind}(base, site, which); }}" for kind in range(last))
    diracs = "\n".join(f"    if (kind == {kind}u) {{ return dirac_{kind}(base, site); }}" for kind in range(last))
    return step_header + packing + "\n\n".join(functions) + f"""

// The rate of one half of the field at a cell of any state of the block: `which` is minus one for the moving half,
// one for the resting half.
fn rate(index: u32, which: f32) -> Electron {{
    let base = (index / (8u * n_sites)) * 8u * n_sites;
    let cell = index % (8u * n_sites);
    let kind = cell / n_sites;
    let site = cell % n_sites;
{rates}
    return rate_{last}(base, site, which);
}}

// The Dirac operator of the whole field at a cell of any state of the block.
fn dirac_at(index: u32) -> Electron {{
    let base = (index / (8u * n_sites)) * 8u * n_sites;
    let cell = index % (8u * n_sites);
    let kind = cell / n_sites;
    let site = cell % n_sites;
{diracs}
    return dirac_{last}(base, site);
}}
"""


step_header = """
var<uniform> extent: vec3<u32>;
var<uniform> n_sites: u32;
var<uniform> n_threads: u32;
var<uniform> step_size: f32;
var<uniform> spacing: f32;
var<uniform> rest_mass: f32;
var<storage, read> source: array<vec2<u32>>;
var<storage, read_write> onward: array<vec2<u32>>;
var<storage, read> turns: array<Turn>;
var<storage, read> time_turns: array<Turn>;
var<storage, read> potential: array<f32>;

// The vertex `offset` steps from `site`, the torus closing on itself along every axis.
fn beside(site: u32, offset: vec3<i32>) -> u32 {
    let n = vec3<i32>(extent);
    let at = vec3<i32>(i32(site / (extent.y * extent.z)), i32((site / extent.z) % extent.y), i32(site % extent.z));
    let to = ((at + offset) % n + n) % n;
    return u32((to.x * n.y + to.y) * n.z + to.z);
}

// The resting half of a value (`sign` one) or its moving half (`sign` minus one), the split of the temporal parity
// `t * value * t.inverse()` taken with the sign of the cell's grade.
fn half_of(value: Electron, sign: f32) -> Electron {
    return 0.5 * (value + sign * (mv.t * value * mv.t.inverse()));
}

// One half of a cell's value stepped on by the rate of the other half (`which` names that other half), turned by
// half a step of the potential on the time links either side of its update, as `exact_modes.time_link_stepped`
// steps it; the other half stays as it is.
fn time_stepped(index: u32, which: f32) -> Electron {
    let cell = index % (8u * n_sites);
    let kind = cell / n_sites;
    let parity = 1.0 - 2.0 * (f32(kind >= 1u && kind <= 3u) + f32(kind == 7u));
    let own = unpacked(source[index]);
    let changed = half_of(own, -parity * which);
    let turn = time_turns[cell];
    return (own - changed) + turn * (turn * changed + step_size * rate(index, which));
}
"""

# The resting half steps on by the rate of the moving half, then the moving half by the rate of the resting half, each
# from one buffer into the other: the two halves of one step, each an entry of its own.
resting_entry = """
@compute @workgroup_size(64)
fn resting_step(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    onward[index] = packed(time_stepped(index, -1.0));
}
"""

moving_entry = """
@compute @workgroup_size(64)
fn moving_step(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    onward[index] = packed(time_stepped(index, 1.0));
}
"""

# The small parts of states whose large parts are at rest on cells of one kind: on the cells beside those, the Dirac
# operator of the state over twice the rest mass, `(mv.sa * dirac) / (2 * mass)`, as the Hamiltonian's equation there
# gives it for a state of positive energy near the rest mass. Where the Dirac operator reads only empty cells, the
# value stays as it is.
small_entry = """
@compute @workgroup_size(64)
fn small_parts(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    onward[index] = packed(unpacked(source[index]) + (mv.sa * dirac_at(index)) / (2.0 * rest_mass));
}
"""

# The energy of a state's cells: its Hamiltonian, the rate of both halves turned back by a quarter, `sa * rate`, and the
# potential energy on the time links, for the pairings that resolve a filtered span into its levels.
energy_entry = """
@compute @workgroup_size(64)
fn energy(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    let cell = index % (8u * n_sites);
    onward[index] = packed(mv.sa * (rate(index, 1.0) + rate(index, -1.0)) + potential[cell] * unpacked(source[index]));
}
"""

linking_source = """
var<uniform> n_cells: u32;
var<uniform> step_size: f32;
var<storage, read> halves: array<vec4<f32>>;
var<storage, read> potential: array<f32>;
var<storage, read_write> turns: array<Turn>;
var<storage, read_write> time_turns: array<Turn>;

// The rotor of each half link a cell's facets are carried across, along each axis, and of each cell's time link, half
// a step of its potential energy, `(mv.sa * (-0.5 * step_size * potential)).exp()`: made once whenever the wells or
// the field change.
@compute @workgroup_size(64)
fn link(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let cell = id.x + id.y * groups.x * 64u;
    if (cell >= n_cells) { return; }
    let half = halves[cell];
    turns[3u * cell] = (half.x * mv.sa).exp();
    turns[3u * cell + 1u] = (half.y * mv.sa).exp();
    turns[3u * cell + 2u] = (half.z * mv.sa).exp();
    time_turns[cell] = (mv.sa * (-0.5 * step_size * potential[cell])).exp();
}
"""

filter_source = """
var<uniform> n_threads: u32;
var<uniform> n_cells: u32;
var<storage, read> state: array<vec2<u32>>;
var<storage, read_write> filtered: array<Electron>;
var<storage, read_write> clock: array<u32>;
var<storage, read> aims: array<f32>;
var<storage, read> lengths: array<f32>;
""" + packing + """
// Each step's state weighed by a Hann window over its own rollout, `lengths` steps long, and turned back by its own
// aim's turning a step, the turn of the level it is aimed at: a mode that turns so adds up, and the rest cancel. The
// turn so far is read in whole turns, its fraction taken before the cosine, and the sum is kept in thirty-two bits.
@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    let count = f32(clock[0]);
    let length = lengths[index / n_cells];
    let weight = select(0.0, 2.0 / length * pow(sin(3.14159265 * (count + 0.5) / length), 2.0), count < length);
    let angle = 6.2831853 * fract(aims[index / n_cells] / 6.2831853 * count);
    let value = unpacked(state[index]);
    filtered[index] = filtered[index] + weight * (cos(angle) * value + sin(angle) * (mv.sa * value));
}

// A share of each state's image under one of the wells' symmetries added into its sum, the share that state's sector
// gives that symmetry: summed over all of them, each state's projection onto its own sector.
@compute @workgroup_size(64)
fn project(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    filtered[index] = filtered[index] + aims[index / n_cells] * unpacked(state[index]);
}

@compute @workgroup_size(1)
fn tick() {
    clock[0] = clock[0] + 1u;
}
"""

keeping_source = """
var<uniform> n_threads: u32;
var<storage, read> filtered: array<Electron>;
var<storage, read_write> kept: array<vec2<u32>>;
""" + packing + """
// The filtered states, held again in sixteen bits.
@compute @workgroup_size(64)
fn keep(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    kept[index] = packed(filtered[index]);
}
"""

pairing_source = """
var<uniform> n_cells: u32;
var<uniform> n_states: u32;
var<uniform> n_starts: u32;
var<uniform> n_chunks: u32;
var<uniform> chunk: u32;
var<storage, read> left: array<vec2<u32>>;
var<storage, read> right: array<vec2<u32>>;
var<storage, read_write> partials: array<vec2<f32>>;
var<storage, read> clock: array<u32>;
""" + packing + """
// Two cells' values paired plainly, every component with itself.
fn paired(a: Electron, b: Electron) -> f32 {
    return (metric(a) & b).scalar_product(one);
}

// A chunk's share of the pairings of each of `n_starts` starts with the state, and of each one's quarter turn with the
// state, kept for the step the clock counts.
@compute @workgroup_size(64)
fn correlate(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_starts * n_chunks) { return; }
    let part = index % n_chunks;
    let begun = index / n_chunks;
    var sums = vec2<f32>(0.0, 0.0);
    for (var cell = part * chunk; cell < min((part + 1u) * chunk, n_cells); cell++) {
        let start = unpacked(left[begun * n_cells + cell]);
        let state = unpacked(right[cell]);
        sums = sums + vec2<f32>(paired(start, state), paired(mv.sa * start, state));
    }
    partials[(clock[0] * n_starts + begun) * n_chunks + part] = sums;
}

// A chunk's share of the pairings of every two states of a block, the first also turned by a quarter.
@compute @workgroup_size(64)
fn gram(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_states * n_states * n_chunks) { return; }
    let part = index % n_chunks;
    let first = (index / n_chunks) / n_states;
    let second = (index / n_chunks) % n_states;
    var sums = vec2<f32>(0.0, 0.0);
    for (var cell = part * chunk; cell < min((part + 1u) * chunk, n_cells); cell++) {
        let one_value = unpacked(left[first * n_cells + cell]);
        let other_value = unpacked(left[second * n_cells + cell]);
        sums = sums + vec2<f32>(paired(one_value, other_value), paired(mv.sa * one_value, other_value));
    }
    partials[index] = sums;
}

// A chunk's share of the pairings of every state of a block with every state of a second block, the first also
// turned by a quarter: an operator's matrix on the block's span, the second block holding the operator's images.
@compute @workgroup_size(64)
fn cross(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_states * n_states * n_chunks) { return; }
    let part = index % n_chunks;
    let first = (index / n_chunks) / n_states;
    let second = (index / n_chunks) % n_states;
    var sums = vec2<f32>(0.0, 0.0);
    for (var cell = part * chunk; cell < min((part + 1u) * chunk, n_cells); cell++) {
        let one_value = unpacked(left[first * n_cells + cell]);
        let other_value = unpacked(right[second * n_cells + cell]);
        sums = sums + vec2<f32>(paired(one_value, other_value), paired(mv.sa * one_value, other_value));
    }
    partials[index] = sums;
}
"""

# The GPU's own reductions: sums of parts and the colour pick's moments,
# so that only a few numbers come back.
summing_source = """
var<uniform> n_sums: u32;
var<uniform> n_parts: u32;
var<storage, read> parts: array<vec2<f32>>;
var<storage, read_write> sums: array<vec2<f32>>;

// Each sum of its `n_parts` parts, laid one after another.
@compute @workgroup_size(64)
fn sum_parts(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_sums) { return; }
    var total = vec2<f32>(0.0, 0.0);
    for (var part = 0u; part < n_parts; part++) { total = total + parts[index * n_parts + part]; }
    sums[index] = total;
}
"""

colouring_source = """
var<uniform> n_sites: u32;
var<uniform> n_states: u32;
var<uniform> block: u32;
var<uniform> n_probes: u32;
var<uniform> n_phases: u32;
var<uniform> n_parts: u32;
var<storage, read> picks: array<vec4<f32>>;
var<storage, read> probes: array<vec2<f32>>;
var<storage, read_write> moments: array<vec2<f32>>;

// For each probe, a combination of the block's first `n_states` states (`probes`, a number on each state and one on
// its quarter turn), at each phase across half a turn, over a part of the vertices: the sums the colour measure of
// `staggered.component_measure` needs, each vertex's colours weighed by its brightness, the sum of their sizes; the
// brightness, the brightness times the hue in the plane across the grey axis, and times the hue's squares.
@compute @workgroup_size(64)
fn moments_of(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_probes * n_phases * n_parts) { return; }
    let part = index % n_parts;
    let phase = (index / n_parts) % n_phases;
    let probe = index / (n_parts * n_phases);
    let angle = 3.14159265 * f32(phase) / f32(n_phases);
    let length = (n_sites + n_parts - 1u) / n_parts;
    var sums = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (var site = part * length; site < min((part + 1u) * length, n_sites); site++) {
        var colour = vec3<f32>(0.0, 0.0, 0.0);
        for (var state = 0u; state < n_states; state++) {
            let weight = probes[probe * n_states + state];
            let on = cos(angle) * weight.x - sin(angle) * weight.y;
            let turned = sin(angle) * weight.x + cos(angle) * weight.y;
            colour = colour + on * picks[state * n_sites + site].xyz + turned * picks[(block + state) * n_sites + site].xyz;
        }
        let sizes = abs(colour);
        let brightness = sizes.x + sizes.y + sizes.z;
        let size = sqrt(sizes.x * sizes.x + sizes.y * sizes.y + sizes.z * sizes.z) + 1e-12;
        let across = hue_across * sizes;
        let along = hue_along * sizes;
        let hue = vec2<f32>(across.x + across.y + across.z, along.x + along.y + along.z) / size;
        sums[0] += brightness;
        sums[1] += brightness * hue.x;
        sums[2] += brightness * hue.y;
        sums[3] += brightness * hue.x * hue.x;
        sums[4] += brightness * hue.x * hue.y;
        sums[5] += brightness * hue.y * hue.y;
    }
    let base = (probe * n_phases + phase) * 3u;
    for (var pair = 0u; pair < 3u; pair++) {
        moments[(base + pair) * n_parts + part] = vec2<f32>(sums[2u * pair], sums[2u * pair + 1u]);
    }
}
"""

blending_source = """
var<uniform> n_threads: u32;
var<uniform> keep: f32;
var<uniform> take: f32;
var<storage, read_write> shown: array<vec2<u32>>;
var<storage, read> toward: array<vec2<u32>>;
""" + packing + """
// The shown state moved a share of the way toward a refined estimate that evolves beside it, the two weighed so that
// their sum keeps the shown state's size: the cross-fade of the estimate into the picture, a frame at a time.
@compute @workgroup_size(64)
fn blend(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    shown[index] = packed(keep * unpacked(shown[index]) + take * unpacked(toward[index]));
}
"""

combine_source = """
var<uniform> n_cells: u32;
var<uniform> n_states: u32;
var<storage, read> block: array<vec2<u32>>;
var<storage, read> weights: array<vec2<f32>>;
var<storage, read_write> combined: array<vec2<u32>>;
""" + packing + """
// Every state of a block's turn into a new basis: each new state the sum of the old ones, each weighed by a number and
// its quarter turn by another, `weights` holding each new state's numbers on the old in turn.
@compute @workgroup_size(64)
fn rotate(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_states * n_cells) { return; }
    let output = index / n_cells;
    let cell = index % n_cells;
    let first = weights[output * n_states];
    var sum = first.x * unpacked(block[cell]) + first.y * (mv.sa * unpacked(block[cell]));
    for (var state = 1u; state < n_states; state++) {
        let value = unpacked(block[state * n_cells + cell]);
        let weight = weights[output * n_states + state];
        sum = sum + weight.x * value + weight.y * (mv.sa * value);
    }
    combined[index] = packed(sum);
}

// The sum of a block's states, each weighed by a number and its quarter turn by another.
@compute @workgroup_size(64)
fn combine(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let cell = id.x + id.y * groups.x * 64u;
    if (cell >= n_cells) { return; }
    var sum = weights[0].x * unpacked(block[cell]) + weights[0].y * (mv.sa * unpacked(block[cell]));
    for (var state = 1u; state < n_states; state++) {
        let value = unpacked(block[state * n_cells + cell]);
        sum = sum + weights[state].x * value + weights[state].y * (mv.sa * value);
    }
    combined[cell] = packed(sum);
}
"""

seed_source = """
var<uniform> n_sites: u32;
var<uniform> n_cells: u32;
var<uniform> n_threads: u32;
var<uniform> seed: u32;
var<storage, read> envelope: array<f32>;
var<storage, read> ground: array<f32>;
var<storage, read_write> seeds: array<vec2<u32>>;
""" + packing + """
// A number between minus one and one, the same for the same key.
fn hashed(key: u32) -> f32 {
    var state = key * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return f32((word >> 22u) ^ word) / 2147483648.0 - 1.0;
}

// Noise on every component of the vertices and of the faces across the wells' axis, gathered about the wells by the
// envelope: the two kinds of cell even in grade that the mirror and the turns about the axis carry onto themselves, so
// that the symmetries' eigenvalues on a state whose large part lies there are those of its orbital part alone.
@compute @workgroup_size(64)
fn seed_states(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    let key = (index * 4u) ^ (seed * 2654435761u);
    let noise = (hashed(key) * one + hashed(key + 1u) * mv.ts + hashed(key + 2u) * mv.ta + hashed(key + 3u) * mv.sa).cast(Electron);
    let kind = (index % n_cells) / n_sites;
    seeds[index] = packed(f32(kind == 0u || kind == 6u) * envelope[index % n_cells] * noise);
}

// The harmonic approximation of the wells' ground level, as many states as there are kinds of cell, each with its
// large part on the cells of one kind: there the oscillator's Gaussian envelope times an electron at rest of positive
// energy on a cell of that grade, `rest_parity(at_rest) == at_rest`. The stepper's `small_parts` adds the small parts
// on the cells beside them.
@compute @workgroup_size(64)
fn analytic(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    let cell = index % n_cells;
    let kind = cell / n_sites;
    let odd = f32(kind >= 1u && kind <= 3u) + f32(kind == 7u);
    let rest = (1.0 - odd) * at_rest + odd * at_rest_odd;
    seeds[index] = packed(f32(kind == index / n_cells) * ground[cell] * rest);
}
"""

setting_source = """
var<uniform> extent: vec3<u32>;
var<uniform> n_sites: u32;
var<uniform> spacing: f32;
var<uniform> stiffness: f32;
var<uniform> cap: f32;
var<uniform> first: Point;
var<uniform> second: Point;
var<uniform> reach: f32;
var<uniform> quarter_flux: f32;
var<uniform> oscillator: f32;
var<storage, read_write> potential: array<f32>;
var<storage, read_write> halves: array<vec4<f32>>;
var<storage, read_write> envelope: array<f32>;
var<storage, read_write> ground: array<f32>;

fn coordinates(site: u32) -> vec3<u32> {
    return vec3<u32>(site / (extent.y * extent.z), (site / extent.z) % extent.y, site % extent.z);
}

// The shortest displacement on the torus from a well to a cell, each axis wrapped onto half the box either way.
fn periodic_offset(displacement: Point, periods: vec3<f32>) -> Point {
    let along = planes & displacement;
    let wrapped = along - round(along / periods) * periods;
    return (directions * wrapped).sum();
}

// At every cell: the electron's potential energy at its middle, the lower of the wells' periodic harmonic dips,
// `0.5 * stiffness * r ** 2`, capped at `cap`; how much of a random state gathers there, a periodic Gaussian as wide
// as `reach` about each well; the envelope of the wells' harmonic ground level there, a periodic Gaussian of the
// oscillator's width about each well; and the outgoing half-step angles in `sa` on the doubled half-step torus across
// `yz`, carrying exact uniform flux `quarter_flux` through every quarter-plaquette in `yz` in the periodic symmetric
// gauge (`planar.uniform_field_coboundary`).
@compute @workgroup_size(64)
fn set_cells(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let cell = id.x + id.y * groups.x * 64u;
    if (cell >= 8u * n_sites) { return; }
    let span = spans[cell / n_sites];
    let anchor = coordinates(cell % n_sites);
    let periods = vec3<f32>(extent) * spacing;
    let steps = vec3<f32>(anchor) + 0.5 * vec3<f32>(span) - vec3<f32>(extent / 2u);
    let middle = (directions * steps).sum() * spacing;
    let from_first = periodic_offset(middle - first, periods).antinorm();
    let from_second = periodic_offset(middle - second, periods).antinorm();
    let nearest = min(from_first, from_second);
    potential[cell] = min(0.5 * stiffness * nearest * nearest, cap);
    envelope[cell] = exp(-0.5 * from_first * from_first / (reach * reach)) + exp(-0.5 * from_second * from_second / (reach * reach));
    ground[cell] = exp(-0.5 * from_first * from_first / (oscillator * oscillator))
                 + exp(-0.5 * from_second * from_second / (oscillator * oscillator));
    let doubled = extent.yz * 2u;
    let half_at = anchor.yz * 2u + span.yz;
    let n = vec2<f32>(doubled);
    let h = vec2<f32>(half_at);
    let seam_y = select(1.0, 1.0 + n.x, half_at.x == doubled.x - 1u);
    let seam_z = select(1.0, 1.0 + n.y, half_at.y == doubled.y - 1u);
    halves[cell] = vec4<f32>(0.0,
                             -0.5 * quarter_flux * (h.y - 0.5 * n.y) * seam_y,
                              0.5 * quarter_flux * (h.x - 0.5 * n.x) * seam_z,
                              0.0);
}
"""

reading_source = """
var<uniform> extent: vec3<u32>;
var<uniform> n_sites: u32;
var<uniform> factor: u32;
var<uniform> exposure: f32;
var<uniform> fullness: f32;
var<uniform> n_states: u32;
var<uniform> spacing: f32;
var<uniform> phase: f32;
var<uniform> n_parts: u32;
var<uniform> n_counts: u32;
var<storage, read> state: array<vec2<u32>>;
var<storage, read> readers: array<Electron>;
var<storage, read_write> picks: array<vec4<f32>>;
var painted: texture_storage_3d<rgba16float, write>;
""" + packing + """
fn held(at: vec3<i32>) -> u32 {
    let n = vec3<i32>(extent);
    let within = ((at % n) + n) % n;
    return u32((within.x * n.y + within.y) * n.z + within.z);
}

// The value on the cells of one kind at a place, in steps from the first vertex, between the eight cells of that kind
// around it: a cell's value sits at its middle, half a step on from its anchor along each axis it spans.
fn kind_at(base: u32, kind: u32, place: vec3<f32>) -> Electron {
    let steps = place - 0.5 * vec3<f32>(spans[kind]);
    let low = floor(steps);
    let share = steps - low;
    let corner = vec3<i32>(low);
    let cells = base + kind * n_sites;
    let near = (1.0 - share.y) * ((1.0 - share.x) * unpacked(state[cells + held(corner)]) + share.x * unpacked(state[cells + held(corner + vec3<i32>(1, 0, 0))]))
             + share.y * ((1.0 - share.x) * unpacked(state[cells + held(corner + vec3<i32>(0, 1, 0))]) + share.x * unpacked(state[cells + held(corner + vec3<i32>(1, 1, 0))]));
    let far = (1.0 - share.y) * ((1.0 - share.x) * unpacked(state[cells + held(corner + vec3<i32>(0, 0, 1))]) + share.x * unpacked(state[cells + held(corner + vec3<i32>(1, 0, 1))]))
            + share.y * ((1.0 - share.x) * unpacked(state[cells + held(corner + vec3<i32>(0, 1, 1))]) + share.x * unpacked(state[cells + held(corner + vec3<i32>(1, 1, 1))]));
    return (1.0 - share.z) * near + share.z * far;
}

// The value on the cells of one kind at a place, turned in `sa` by `angle` as a level of positive energy turns over
// time, `cos(angle) * value - sin(angle) * (mv.sa * value)`.
fn turned_at(base: u32, kind: u32, place: vec3<f32>, angle: f32) -> Electron {
    let held_value = kind_at(base, kind, place);
    return cos(angle) * held_value - sin(angle) * (mv.sa * held_value);
}

// The three colours at a place, each one real combination of the components of every kind of cell, signed, and the
// density there, the plain pairing of every value with itself, `(metric(value) & value)`, of the state turned by
// `angle`.
fn colours_at(base: u32, place: vec3<f32>, angle: f32) -> vec4<f32> {
    var colours = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var kind = 0u; kind < 8u; kind++) {
        let value = turned_at(base, kind, place, angle);
        colours = colours + vec4<f32>(value.scalar_product(readers[kind]), value.scalar_product(readers[8u + kind]),
                                      value.scalar_product(readers[16u + kind]), (metric(value) & value).scalar_product(one));
    }
    return colours;
}

// Two cells' values paired plainly, every component with itself.
fn paired(a: Electron, b: Electron) -> f32 {
    return (metric(a) & b).scalar_product(one);
}

// The texel a thread paints, and its place in steps from the first vertex.
fn texel_of(index: u32) -> vec3<u32> {
    let n = extent * factor;
    return vec3<u32>(index / (n.y * n.z), (index / n.z) % n.y, index % n.z);
}

// The field's own colours, read in the frame turning with the shown level (`phase`), signed, over their exposure,
// and the density over its own: as the level's phase turns in that frame, its colours pulse twice a turn.
@compute @workgroup_size(64)
fn paint_field(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    let n = extent * factor;
    if (index >= n.x * n.y * n.z) { return; }
    let texel = texel_of(index);
    let colours = colours_at(0u, vec3<f32>(texel) / f32(factor), phase);
    textureStore(painted, vec3<i32>(texel), vec4<f32>(colours.xyz / exposure, colours.w / fullness));
}

// The density alone, on one ramp of colour.
@compute @workgroup_size(64)
fn paint_density(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    let n = extent * factor;
    if (index >= n.x * n.y * n.z) { return; }
    let texel = texel_of(index);
    let density = colours_at(0u, vec3<f32>(texel) / f32(factor), phase).w / fullness;
    textureStore(painted, vec3<i32>(texel), vec4<f32>(density * ramp, density));
}

// The conventional phase: every cell's value, read in the frame turning with the shown level, against an electron
// at rest of positive energy on a cell of its grade and against that electron's quarter turn in `sa`, summed into the
// two parts of one complex number, its angle the hue and its size the brightness: a level's hue turns with its phase.
@compute @workgroup_size(64)
fn paint_phase(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    let n = extent * factor;
    if (index >= n.x * n.y * n.z) { return; }
    let texel = texel_of(index);
    let place = vec3<f32>(texel) / f32(factor);
    var along = 0.0;
    var across = 0.0;
    for (var kind = 0u; kind < 8u; kind++) {
        let value = turned_at(0u, kind, place, phase);
        let odd = f32(kind >= 1u && kind <= 3u) + f32(kind == 7u);
        let rest = (1.0 - odd) * at_rest + odd * at_rest_odd;
        along = along + paired(rest, value);
        across = across + paired(mv.sa * rest, value);
    }
    let size = sqrt(along * along + across * across) / sqrt(fullness);
    let angle = atan2(across, along);
    let hue = 0.5 + 0.5 * vec3<f32>(cos(angle), cos(angle - 2.0943951), cos(angle + 2.0943951));
    textureStore(painted, vec3<i32>(texel), vec4<f32>(size * hue, colours_at(0u, place, 0.0).w / fullness));
}

// The spin at each place, the patch of the plane the field turns in: its parts in the planes `yz`, `zx` and `xy`,
// each `-0.5` times the pairing of the field with its quarter turn in `sa` carried by the plane, `sa * plane * field`,
// the plane carrying each kind of cell's value to the kind its blade becomes (`spin_kinds`, `spin_signs`). The
// direction the spin points is the hue, `0.5 + 0.5 * direction` in red, green and blue, how polarized the field is
// there, its spin over half its density, the saturation, and the density the brightness.
@compute @workgroup_size(64)
fn paint_spin(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    let n = extent * factor;
    if (index >= n.x * n.y * n.z) { return; }
    let texel = texel_of(index);
    let place = vec3<f32>(texel) / f32(factor);
    var values: array<Electron, 8>;
    for (var kind = 0u; kind < 8u; kind++) {
        values[kind] = kind_at(0u, kind, place);
    }
    var spin = vec3<f32>(0.0, 0.0, 0.0);
    var density = 0.0;
    for (var kind = 0u; kind < 8u; kind++) {
        let turned = mv.sa * values[kind];
        let targets = spin_kinds[kind];
        spin = spin - 0.5 * spin_signs[kind] * vec3<f32>(paired(values[targets.x], turned), paired(values[targets.y], turned), paired(values[targets.z], turned));
        density = density + paired(values[kind], values[kind]);
    }
    let size = sqrt(spin.x * spin.x + spin.y * spin.y + spin.z * spin.z);
    let polarized = min(2.0 * size / max(density, 1e-20), 1.0);
    let pointing = 0.5 + 0.5 * spin / max(size, 1e-20);
    let brightness = density / fullness;
    textureStore(painted, vec3<i32>(texel), vec4<f32>(brightness * ((1.0 - polarized) * vec3<f32>(still_grey) + polarized * pointing), brightness));
}

// The orbital angular momentum about the wells' axis, the line along `x` through the middle: the pairing of the field
// with its quarter turn in `sa` turned in the plane `yz` about that line, `-sa * (y * d/dz - z * d/dy)`, read with
// differences across a step. Orange where it turns one way, blue where it turns the other, as saturated as the turning
// over the density, a unit of it in full, and the density the brightness.
@compute @workgroup_size(64)
fn paint_orbital(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    let n = extent * factor;
    if (index >= n.x * n.y * n.z) { return; }
    let texel = texel_of(index);
    let place = vec3<f32>(texel) / f32(factor);
    let off_axis = (place - vec3<f32>(extent / 2u)) * spacing;
    var orbital = 0.0;
    var density = 0.0;
    for (var kind = 0u; kind < 8u; kind++) {
        let value = kind_at(0u, kind, place);
        let along_z = (kind_at(0u, kind, place + vec3<f32>(0.0, 0.0, 0.5)) - kind_at(0u, kind, place - vec3<f32>(0.0, 0.0, 0.5))) / spacing;
        let along_y = (kind_at(0u, kind, place + vec3<f32>(0.0, 0.5, 0.0)) - kind_at(0u, kind, place - vec3<f32>(0.0, 0.5, 0.0))) / spacing;
        orbital = orbital - paired(value, mv.sa * (off_axis.y * along_z - off_axis.z * along_y));
        density = density + paired(value, value);
    }
    let turning = clamp(orbital / max(density, 1e-20), -1.0, 1.0);
    let ink = select(turning_other, turning_one, turning > 0.0);
    let brightness = density / fullness;
    textureStore(painted, vec3<i32>(texel), vec4<f32>(brightness * ((1.0 - abs(turning)) * vec3<f32>(still_grey) + abs(turning) * ink), brightness));
}

// The colours and the density at the vertices of every state of a block, and of every state's quarter turn after them.
@compute @workgroup_size(64)
fn sample(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= 2u * n_states * n_sites) { return; }
    let which = index / n_sites;
    let site = index % n_sites;
    let place = vec3<f32>(f32(site / (extent.y * extent.z)), f32((site / extent.z) % extent.y), f32(site % extent.z));
    // The quarter turn `mv.sa * value` is the value turned by minus a quarter of a turn.
    picks[index] = colours_at((which % n_states) * 8u * n_sites, place, -1.5707963 * f32(which / n_states));
}

// The live state's exposure, found on the GPU: each vertex's colour sizes at phases across half a turn and its
// density, the largest of them over parts of the vertices and over all, and how many of them exceed each of
// `n_counts` levels spaced evenly in ratio from a hundredth of the largest to the largest. Laid out in the picks:
// four places a vertex for its twelve sizes and its density, then each part's largest, the largest, each part's
// counts, and the counts.
fn sizes_at(site: u32) -> array<vec4<f32>, 4> {
    let place = vec3<f32>(f32(site / (extent.y * extent.z)), f32((site / extent.z) % extent.y), f32(site % extent.z));
    let colours = colours_at(0u, place, 0.0);
    let turned = colours_at(0u, place, -1.5707963);
    var sizes: array<vec4<f32>, 4>;
    for (var phase = 0u; phase < 3u; phase++) {
        let angle = 3.14159265 * f32(phase) / 4.0;
        sizes[phase] = vec4<f32>(abs(cos(angle) * colours.xyz + sin(angle) * turned.xyz), 0.0);
    }
    sizes[3] = vec4<f32>(abs(-0.70710678 * colours.xyz + 0.70710678 * turned.xyz), colours.w);
    return sizes;
}

@compute @workgroup_size(64)
fn sized(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let site = id.x + id.y * groups.x * 64u;
    if (site >= n_sites) { return; }
    let sizes = sizes_at(site);
    for (var place = 0u; place < 4u; place++) { picks[4u * site + place] = sizes[place]; }
}

fn part_of(part: u32) -> vec2<u32> {
    let length = (n_sites + n_parts - 1u) / n_parts;
    return vec2<u32>(part * length, min((part + 1u) * length, n_sites));
}

@compute @workgroup_size(64)
fn largest(@builtin(global_invocation_id) id: vec3<u32>) {
    let part = id.x;
    if (part >= n_parts) { return; }
    let range = part_of(part);
    var most = vec2<f32>(0.0, 0.0);
    for (var site = range.x; site < range.y; site++) {
        for (var place = 0u; place < 4u; place++) {
            let sizes = picks[4u * site + place];
            most = max(most, vec2<f32>(max(max(sizes.x, sizes.y), sizes.z), select(0.0, sizes.w, place == 3u)));
        }
    }
    picks[4u * n_sites + part] = vec4<f32>(most, 0.0, 0.0);
}

@compute @workgroup_size(1)
fn largest_of_all() {
    var most = vec2<f32>(0.0, 0.0);
    for (var part = 0u; part < n_parts; part++) { most = max(most, picks[4u * n_sites + part].xy); }
    picks[4u * n_sites + n_parts] = vec4<f32>(most, 0.0, 0.0);
}

fn level_of(count: u32, most: f32) -> f32 {
    return most * pow(0.01, 1.0 - f32(count) / f32(n_counts - 1u));
}

@compute @workgroup_size(64)
fn counted(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_parts * n_counts) { return; }
    let part = index / n_counts;
    let count = index % n_counts;
    let most = picks[4u * n_sites + n_parts].xy;
    let levels = vec2<f32>(level_of(count, most.x), level_of(count, most.y));
    let range = part_of(part);
    var above = vec2<f32>(0.0, 0.0);
    for (var site = range.x; site < range.y; site++) {
        for (var place = 0u; place < 4u; place++) {
            let sizes = picks[4u * site + place];
            above.x = above.x + f32(sizes.x > levels.x) + f32(sizes.y > levels.x) + f32(sizes.z > levels.x);
        }
        above.y = above.y + f32(picks[4u * site + 3u].w > levels.y);
    }
    picks[4u * n_sites + n_parts + 1u + index] = vec4<f32>(above, 0.0, 0.0);
}

@compute @workgroup_size(64)
fn counted_of_all(@builtin(global_invocation_id) id: vec3<u32>) {
    let count = id.x;
    if (count >= n_counts) { return; }
    var above = vec2<f32>(0.0, 0.0);
    for (var part = 0u; part < n_parts; part++) { above = above + picks[4u * n_sites + n_parts + 1u + part * n_counts + count].xy; }
    picks[4u * n_sites + n_parts + 1u + n_parts * n_counts + count] = vec4<f32>(above, 0.0, 0.0);
}
"""

# The tracer of `numga.render.volumes`, here of a single copy of the torus's box: each ray is clipped to the box,
# entering it through one face and leaving through another, and reads the painted colours with the hardware's
# interpolation only between; outside the box is empty, and the eye may be anywhere. The grid's lines are drawn where
# they cross the box. A cut leaves out everything on the eye's side of its plane, and draws the field's reading on the
# plane as a solid face, or in a surface a cap. The relief a glow shades by is the strength of its colours, a
# surface's the density.
box_source = """
var<uniform> sites: vec3<u32>;
var<uniform> periods: vec3<f32>;
var<uniform> eye: Point;
var<uniform> toward: Point;
var<uniform> across: Point;
var<uniform> up: Point;
var<uniform> n_steps: u32;
var<uniform> stride: f32;
var<uniform> slope_step: f32;
var<uniform> line_spacing: vec3<f32>;
var<uniform> cut: Plane;
var<uniform> cut_at: f32;
var<uniform> cutting: u32;
var<uniform> first_well: Point;
var<uniform> second_well: Point;
var<uniform> n_wells: u32;
var<uniform> ball_radius: f32;
var<uniform> ball_through: f32;
var colours: texture_3d<f32>;
var interpolating: sampler;

// How far along the ray it meets the ball about a well's centre, or a far depth if it misses it.
fn ball_meets(centre: Point, direction: Point) -> f32 {
    let offset = eye - centre;
    let along = offset.dual_inverse() & direction;
    let reach = along * along - ((offset.dual_inverse() & offset) - ball_radius * ball_radius);
    let meets = -along - sqrt(max(reach, 0.0));
    return select(1e30, meets, reach >= 0.0 && meets > 0.0);
}

// The painted colours and density at a place in the box.
fn reading_at(place: Point) -> vec4<f32> {
    let steps = (planes & place) / periods * vec3<f32>(sites);
    return textureSampleLevel(colours, interpolating, (steps + 0.5) / vec3<f32>(sites), 0.0);
}

fn height_at(place: Point) -> f32 {
    return relief_of(reading_at(place));
}

// How fast the relief rises along each axis at a place, as the plane that reads a step's share of it.
fn slope_at(place: Point, step: f32) -> Plane {
    let rise = vec3<f32>(
        height_at(place + (directions * vec3<f32>(step, 0, 0)).sum()) - height_at(place - (directions * vec3<f32>(step, 0, 0)).sum()),
        height_at(place + (directions * vec3<f32>(0, step, 0)).sum()) - height_at(place - (directions * vec3<f32>(0, step, 0)).sum()),
        height_at(place + (directions * vec3<f32>(0, 0, step)).sum()) - height_at(place - (directions * vec3<f32>(0, 0, step)).sum()));
    return (planes * rise).sum();
}

fn sample(pixel: vec2<f32>) -> Sample {
    let shares = through(pixel);
    let direction = toward * shares.x + across * shares.y + up * shares.z;
    // The lamp stands behind the eye, over its left shoulder.
    let lamp = (up * 0.6 - across * 0.5 - toward * 0.62) / lamp_reach;
    let mirrored = sqrt(max(2.0 - 2.0 * (lamp.dual_inverse() & direction), 1e-6));
    let from = planes & eye;
    let heading = planes & direction;

    // Where the ray enters the box and where it leaves it: between the two faces across each axis, the ray is inside
    // from the later of its entries to the earlier of its exits, and never behind the eye.
    let across_axis = select(heading, vec3<f32>(1e-8), abs(heading) < vec3<f32>(1e-8));
    let to_low = -from / across_axis;
    let to_high = (periods - from) / across_axis;
    let nearer = min(to_low, to_high);
    let farther = max(to_low, to_high);
    let entry = max(max(max(nearer.x, nearer.y), nearer.z), 0.0);
    let exit = min(min(farther.x, farther.y), farther.z);
    // With a cut, the ray starts where it crosses the cut's plane into the side kept, beyond the eye's: nothing on the
    // eye's side shows, and a ray running away from the side kept never reaches it.
    let across_cut = cut & direction;
    let to_cut = (cut_at - (cut & eye)) / select(across_cut, 1e-8, abs(across_cut) < 1e-8);
    let start = select(entry, max(entry, to_cut), cutting == 1u);
    if (exit <= start || (cutting == 1u && across_cut <= 0.0)) {
        return background;
    }
    // A solid ball at each well's centre: the ray ends where it meets the nearer, if that lies in what is shown.
    let first_meets = ball_meets(first_well, direction);
    let second_meets = select(1e30, ball_meets(second_well, direction), n_wells == 2u);
    var centre = first_well;
    if (second_meets < first_meets) { centre = second_well; }
    let meets = min(first_meets, second_meets);
    let hit = meets >= start && meets <= exit;
    let ends = select(exit, meets, hit);

    // The grid's lines the ray passes inside the box. Lines along one axis stand on a lattice in the plane of the
    // other two, where the ray is a straight line: at each grid plane it crosses along the axis it runs further
    // along, the nearest line of that plane is the only one it can pass within a line's width.
    var line_depths: array<f32, n_kept_lines>;
    var line_covers: array<f32, n_kept_lines>;
    var n_lines = 0u;
    for (var axis = 0u; axis < 3u; axis++) {
        let first = (axis + 1u) % 3u;
        let second = (axis + 2u) % 3u;
        let further = abs(heading[first]) >= abs(heading[second]);
        let a = select(second, first, further);
        let b = select(first, second, further);
        let run = heading[a] * heading[a] + heading[b] * heading[b];
        if (line_strength <= 0.0 || run < 1e-8) { continue; }
        let first_plane = (from[a] + heading[a] * start) / line_spacing[a];
        let onward = sign(heading[a]);
        // The first grid plane is the one just behind the ray's start: a line on it may still be nearest the ray.
        let nearest = select(ceil(first_plane), floor(first_plane), onward < 0.0) - onward;
        for (var crossing = 0u; crossing < n_grid_crossings; crossing++) {
            let on_a = (nearest + onward * f32(crossing)) * line_spacing[a];
            if ((on_a - from[a]) / heading[a] > ends + line_spacing[a]) { break; }
            let on_b = round((from[b] + heading[b] * (on_a - from[a]) / heading[a]) / line_spacing[b]) * line_spacing[b];
            let to_line = vec2<f32>(on_a - from[a], on_b - from[b]);
            let met = (to_line.x * heading[a] + to_line.y * heading[b]) / run;
            let away = abs(to_line.x * heading[b] - to_line.y * heading[a]) / sqrt(run);
            if (met <= start - 1e-3 || met >= ends + 1e-3) { continue; }
            let cover = line_cover(away, met * grain, met);
            if (cover > 0.0) {""" + volumes.keeping + """            }
        }
    }

    // Where the ray crosses the cut's plane inside the box, the cut's face: the field's reading there as a lit plane.
    var light = Light(vec3<f32>(0.0), 1.0);
    if (cutting == 1u && to_cut >= entry) {
        light = faced(light, reading_at(eye + direction * to_cut), surface_of(cut & lamp, across_cut, mirrored));
    }

    // Samples a stride apart from the start to the exit, at most `n_steps` of them; the lines are drawn in turn
    // between them, those on the faces with the first and the last.
    let n_taken = max(min(u32(ceil((ends - start) / stride)), n_steps), 1u);
    let piece = (ends - start) / f32(n_taken);
    for (var index = 0u; index < n_taken; index++) {
        let low = select(start + f32(index) * piece, -1e30, index == 0u);
        let high = select(start + f32(index + 1u) * piece, 1e30, index + 1u == n_taken);
        for (var line = 0u; line < n_lines; line++) {
            if (line_depths[line] >= low && line_depths[line] < high) {
                light = lined(light, line_covers[line]);
            }
        }
        let depth = start + (f32(index) + 0.5) * piece;
        let place = eye + direction * depth;
        let reading = reading_at(place);
        let height = relief_of(reading);
        var surface = vec3<f32>(1.0, 1.0, 0.0);
        if (abs(height) > 1e-6) {
            let slope = slope_at(place, slope_step);
            let steepest = max(slope.norm(), 1e-6);
            surface = surface_of((slope & lamp) / steepest, (slope & direction) / steepest, mirrored);
        }
        light = gathered(light, vec4<f32>(reading.xyz, 0.0), height, surface, piece, depth);
        if (light.passing < 0.004) { break; }
    }
    if (hit) {
        // The ball lit as a surface, by its outward normal where the ray meets it; where what lies before it covers
        // it, it still shows through, a share `ball_through` of it over what covers it.
        let normal = (eye + direction * meets - centre) / ball_radius;
        let surface = surface_of(-(lamp.dual_inverse() & normal), -(direction.dual_inverse() & normal), mirrored);
        let ball = lighted(vec3<f32>(0.9, 0.9, 0.9), surface);
        light = Light(mix(light.colour + light.passing * ball, ball, ball_through * (1.0 - light.passing)), 0.0);
    }
    return light.colour + light.passing * background;
}
"""

glow_relief = """
fn relief_of(reading: vec4<f32>) -> f32 {
    let strength = max(abs(reading.xyz) - vec3<f32>(floor_share), vec3<f32>(0.0)) / (1.0 - floor_share);
    return strength.x + strength.y + strength.z;
}

// A cut's face where the ray meets it: the reading there in its inks at its own strength, lit as a plane, solid
// wherever the reading shows at all.
fn faced(light: Light, reading: vec4<f32>, surface: vec3<f32>) -> Light {
    let strength = max(abs(reading.xyz) / exposure - vec3<f32>(floor_share), vec3<f32>(0.0)) / (1.0 - floor_share);
    let cover = smoothstep(0.0, 0.1, max(max(strength.x, strength.y), strength.z));
    let colour = lighted(min(ink_0 * strength.x + ink_1 * strength.y + ink_2 * strength.z, vec3<f32>(1.0)), surface);
    return Light(light.colour + light.passing * cover * colour, light.passing * (1.0 - cover));
}
"""

surface_relief = """
fn relief_of(reading: vec4<f32>) -> f32 {
    return reading.w;
}

// A cut's face where the ray meets it: inside the surface, a cap in the surface's colours, lit as a plane.
fn faced(light: Light, reading: vec4<f32>, surface: vec3<f32>) -> Light {
    let inside = smoothstep(level, level + band, relief_of(reading));
    let colour = lighted(inked(vec4<f32>(abs(reading.xyz), 0.0) / exposure), surface);
    return Light(light.colour + light.passing * inside * colour, light.passing * (1.0 - inside));
}
"""

display_source = """
struct View {
    columns: u32,
    stride: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read> pixels: array<f32>;
@group(0) @binding(1) var<uniform> view: View;

@vertex
fn vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let corner = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fragment(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let base = (u32(at.y) * view.columns + u32(at.x)) * view.stride;
    return vec4<f32>(clamp(vec3<f32>(pixels[base], pixels[base + 1u], pixels[base + 2u]), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"""


def moved(cubical: Cubical, turn: np.ndarray) -> list[tuple[int, float, list[str]]]:
    """For each kind of cell, where a map of the torus about its middle vertex sends a cell's reading: the integer
    orthogonal `turn` (`[3, 3]`) moves the cell's corners, and the cell reads the cell they land on, with the sign of
    the turn's orientation on the axes the cell spans, so that the map is the pullback of the field's cochains, which
    commutes with the leapfrog. Each kind's entry: the kind read, the sign, and the anchor read as WGSL expressions of
    the cell's own anchor `at`."""
    kinds = cell_kinds(cubical)
    middle = np.asarray(cubical.shape) // 2
    entries = []
    for _, spans in kinds:
        image_spans = np.abs(turn) @ spans
        image_kind = [int(np.all(other == image_spans)) for _, other in kinds].index(1)
        # The turned anchor, less a step along every axis that a spanned axis turns onto backwards.
        shift = np.minimum(turn * spans[None, :], 0).sum(axis=1)
        constant = middle - turn @ middle + shift
        anchor = [" + ".join([str(int(constant[axis]))] + [f"{int(turn[axis, other])} * at.{'xyz'[other]}" for other in range(3) if turn[axis, other]])
                  for axis in range(3)]
        # The orientation of the turned axes the cell spans, against the order of the axes of the cell they land on.
        spanned = np.flatnonzero(spans)
        images = turn[:, spanned][np.flatnonzero(image_spans)]
        sign = float(np.round(np.linalg.det(images))) if len(spanned) else 1.0
        entries.append((image_kind, sign, anchor))
    return entries


def acting_helpers(cubical: Cubical) -> str:
    """The helper functions for the symmetries of the wells: `mirrored_at`, `quartered_at` and `spun_at`, from the
    cochain pullbacks (`moved`) and the spin table (`spin_table`)."""
    mirror = np.diag([-1, 1, 1])
    quarter = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    maps = dict(mirrored=moved(cubical, mirror), quartered=moved(cubical, quarter))
    functions = []
    for name, entries in maps.items():
        lines = [f"fn {name}_at(base: u32, kind: u32, at: vec3<i32>) -> Electron {{"]
        for kind, (read, sign, anchor) in enumerate(entries[:-1]):
            lines.append(f"    if (kind == {kind}u) {{ return {sign} * unpacked(source[base + {read}u * n_sites + held(vec3<i32>({', '.join(anchor)}))]); }}")
        read, sign, anchor = entries[-1]
        lines.append(f"    return {sign} * unpacked(source[base + {read}u * n_sites + held(vec3<i32>({', '.join(anchor)}))]);")
        lines.append("}")
        functions.append("\n".join(lines))
    # The spin about the axis: the plane `yz` carries each kind's value to the kind its blade becomes; each cell reads
    # the kind carried onto its own.
    targets, signs = spin_table(cubical)
    lines = ["fn spun_at(base: u32, kind: u32, site: u32) -> Electron {"]
    for kind in range(len(targets) - 1):
        source_kind = int(np.flatnonzero(targets[:, 0] == kind)[0])
        lines.append(f"    if (kind == {kind}u) {{ return {-0.5 * signs[source_kind, 0]} * (mv.sa * unpacked(source[base + {source_kind}u * n_sites + site])); }}")
    source_kind = int(np.flatnonzero(targets[:, 0] == len(targets) - 1)[0])
    lines.append(f"    return {-0.5 * signs[source_kind, 0]} * (mv.sa * unpacked(source[base + {source_kind}u * n_sites + site]));")
    lines.append("}")
    functions.append("\n".join(lines))
    return spans_constant(cubical) + acting_header + packing + "\n\n".join(functions) + "\n"


mirrored_entry = """
@compute @workgroup_size(64)
fn mirrored(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    let base = (index / (8u * n_sites)) * 8u * n_sites;
    let cell = index % (8u * n_sites);
    let site = cell % n_sites;
    let at = vec3<i32>(i32(site / (extent.y * extent.z)), i32((site / extent.z) % extent.y), i32(site % extent.z));
    onward[index] = packed(mirrored_at(base, cell / n_sites, at));
}
"""

quartered_entry = """
@compute @workgroup_size(64)
fn quartered(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    let base = (index / (8u * n_sites)) * 8u * n_sites;
    let cell = index % (8u * n_sites);
    let kind = cell / n_sites;
    let site = cell % n_sites;
    let at = vec3<i32>(i32(site / (extent.y * extent.z)), i32((site / extent.z) % extent.y), i32(site % extent.z));
    var value = quartered_at(base, kind, at);
    let chi = quarter_turn_phase(kind, at);
    if (chi != 0.0) { value = (chi * mv.sa).exp() * value; }
    onward[index] = packed(value);
}
"""

spun_entry = """
@compute @workgroup_size(64)
fn spun(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    let base = (index / (8u * n_sites)) * 8u * n_sites;
    let cell = index % (8u * n_sites);
    onward[index] = packed(spun_at(base, cell / n_sites, cell % n_sites));
}
"""

# The state's part on the vertices and the faces across the axis, the two kinds of cell on which the symmetries'
# eigenvalues are the orbital's own: the copies of a level whose large part lies there carry its orbital name.
named_part_entry = """
@compute @workgroup_size(64)
fn named_part(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    let kind = (index % (8u * n_sites)) / n_sites;
    onward[index] = select(vec2<u32>(0u, 0u), source[index], kind == 0u || kind == 6u);
}
"""


def acting_source(cubical: Cubical) -> str:
    """The symmetries of the wells as passes over a block of states, each writing its image of every state: the
    mirror across the midplane between the wells and the magnetic quarter turn about their axis
    (`planar.uniform_quarter_turn`), as pullbacks of the cochains that commute with the leapfrog; and the spin about
    the axis, `-0.5 * sa` times the plane `yz` carrying each kind's value."""
    return acting_helpers(cubical) + mirrored_entry + quartered_entry + spun_entry + named_part_entry


acting_header = """
var<uniform> extent: vec3<u32>;
var<uniform> n_sites: u32;
var<uniform> n_threads: u32;
var<uniform> quarter_flux: f32;
var<storage, read> source: array<vec2<u32>>;
var<storage, read_write> onward: array<vec2<u32>>;

// The vertex at `at`, the torus closing on itself along every axis.
fn held(at: vec3<i32>) -> u32 {
    let n = vec3<i32>(extent);
    let within = ((at % n) + n) % n;
    return u32((within.x * n.y + within.y) * n.z + within.z);
}

// The gauge phase on the `z`-seam that makes the quarter turn about `x` commute with the periodic symmetric gauge in
// `yz`: zero everywhere off `2 * at.z + span.z == 0`.
fn quarter_turn_phase(kind: u32, at: vec3<i32>) -> f32 {
    let span = spans[kind];
    let half_z = u32(at.z) * 2u + span.z;
    if (half_z != 0u || quarter_flux == 0.0) { return 0.0; }
    let n_y = f32(extent.y * 2u);
    let h_y = f32(u32(at.y) * 2u + span.y);
    return -0.5 * quarter_flux * n_y * (h_y - 0.5 * n_y);
}
"""


def spin_table(cubical: Cubical) -> tuple[np.ndarray, np.ndarray]:
    """Where each spatial plane, `yz`, `zx` and `xy`, carries the value of each kind of cell when it multiplies the
    field from the left, `plane * blade == sign * other_blade`: the kind it goes to and the sign (`[8, 3]` each)."""
    blades = []
    for _, spans in cell_kinds(cubical):
        blade = volumes.mv.scalar()
        for axis in np.flatnonzero(spans):
            blade = blade ^ volumes.planes[int(axis)]
        blades.append(blade)
    targets, signs = np.zeros((8, 3), dtype=int), np.zeros((8, 3))
    for which, plane in enumerate((volumes.mv.yz, volumes.mv.zx, volumes.mv.xy)):
        for kind, blade in enumerate(blades):
            image = plane * blade
            for other, other_blade in enumerate(blades):
                overlap = float(np.asarray(image.scalar_product(other_blade.reverse()).to_array()).ravel()[0])
                if abs(overlap) > 0.5:
                    targets[kind, which] = other
                    signs[kind, which] = overlap / float(np.asarray(other_blade.scalar_product(other_blade.reverse()).to_array()).ravel()[0])
    return targets, signs


def spin_constants(cubical: Cubical) -> str:
    """The spin table (`spin_table`) as WGSL constants: the kind each plane carries each kind's value to, and the sign."""
    targets, signs = spin_table(cubical)
    kinds = ", ".join(f"vec3<u32>({', '.join(f'{int(value)}u' for value in row)})" for row in targets)
    sizes = ", ".join(f"vec3<f32>({', '.join(repr(float(value)) for value in row)})" for row in signs)
    return f"const spin_kinds = array<vec3<u32>, 8>({kinds});\nconst spin_signs = array<vec3<f32>, 8>({sizes});\n"


def spans_constant(cubical: Cubical) -> str:
    """The axes each kind of cell spans, as a WGSL constant."""
    entries = ", ".join(f"vec3<u32>({', '.join(str(int(axis)) for axis in spans)})" for _, spans in cell_kinds(cubical))
    return f"const spans = array<vec3<u32>, 8>({entries});\n"


def described(compiled: Compiled, values: dict) -> dict:
    """A program as the page builds it: its code, bindings, entry points, and its uniforms as one block of initial
    values with each one's byte offset and number format."""
    program, layout = compiled
    data, offsets, formats = bytearray(), {}, {}
    for name, kind in program.uniforms:
        alignment, _ = layout.size(kind)
        data += bytes(-len(data) % alignment)
        offsets[name] = len(data)
        formats[name] = "u32" if layout.dtype(kind) == np.uint32 else "i32" if layout.dtype(kind) == np.int32 else "f32"
        data += layout.pack(kind, values[name])
    data += bytes(-len(data) % 16)
    return dict(
        code=program.code,
        bindings=[dict(index=binding.index, name=binding.name, kind=binding.kind, type=str(binding.type),
                       writable=binding.kind == "storage" and binding.access == "read_write") for binding in program.bindings],
        entry_points={name: list(size) for name, size in program.entry_points},
        uniforms=encoded(bytes(data)), offsets=offsets, formats=formats,
    )


def electron_program(source: str, constants: dict) -> Compiled:
    """A program over the electron's internal algebra, its values of type `Electron` and its half links' turns `Turn`."""
    program = compile(source, spatial.planar.ga, dict(Electron=spatial.Electron, Turn=Turn), dict(one=mv.scalar()) | constants)
    return Compiled(program, Layout(program, spatial.planar.ga.gatype.scalar()))


def space_program(source: str, constants: dict) -> Compiled:
    """A program over the algebra of space of `numga.render.volumes`, its places of type `Point`."""
    program = compile(source, volumes.ga, dict(Point=volumes.Point, Plane=volumes.Plane), constants)
    return Compiled(program, Layout(program, volumes.ga.gatype.scalar()))


def tracer(gathering: volumes.Gathering, relief: str) -> Compiled:
    """The tracer of the painted colours, its light gathered by `gathering` and its relief `relief`, one sample a pixel."""
    return space_program(sampled(samples_per_side) + volumes.shared + gathering.source + relief + box_source,
                         dict(planes=volumes.planes, directions=volumes.planes.dual(),
                              lamp_reach=np.float32(np.sqrt(0.36 + 0.25 + 0.3844)),
                              n_kept_lines=np.uint32(volumes.n_kept_lines),
                              n_grid_crossings=np.uint32(volumes.n_grid_crossings)) | gathering.constants)


def contents(rotation: np.ndarray, spacing: float) -> dict:
    """Everything the page needs for the scenes' box cut into cells of side `spacing`: its programs, the readers of its
    three colours from the first three rows of `rotation` (`[32, 32]`, a site's real components in the order of the
    kinds of cell, each read through `1`, `ts`, `ta` and `sa`), the scenes it starts from, and its settings."""
    box_shape = tuple(int(round(side / spacing)) for side in scenarios.box_size)
    step = min(scenarios.most_courant * spacing, scenarios.stability / scenarios.mass)
    cubical = Cubical.torus(box_shape)
    shape = np.array(box_shape, dtype=np.uint32)
    n_sites = cubical.n_vertices
    # The reader of each colour on each kind of cell: a colour's combination of that kind's four components, each
    # read through the reverse of its blade.
    readers = (internal_blades.reverse() * rotation[:3].reshape(3, 8, 4)).sum(axis=-1)   # [3, 8] Electron+
    periods = np.asarray(scenarios.box_size)
    texels = shape * paint_factor
    stride = spacing / paint_factor / readings_per_texel
    # The most samples a ray takes: across the box's longest diagonal.
    n_steps = np.uint32(np.ceil(np.sqrt((periods ** 2).sum()) / stride) + 1)
    middle = (shape // 2) * spacing                                           # [3]
    view = volumes.looking(volumes.mv.vector(middle).dual(), eye_distance, eye_azimuth, eye_elevation, half_angle, reach, view_size[::-1])
    # A place's or a direction's coordinates, for the page to steer the eye by.
    coordinates = lambda place: np.asarray((volumes.planes & place).to_array(), dtype=float).ravel().tolist()
    tracing = dict(sites=texels, periods=periods, n_steps=n_steps, stride=np.float32(stride), slope_step=np.float32(spacing / paint_factor),
                   line_spacing=volumes.grid_spacing(box_shape, periods, grid_reach_share * periods[0]),
                   pixels=np.array(view_size, dtype=np.uint32),
                   **volumes.framed(view, volumes.Web(strength=0.12)))
    cutting = dict(cut=volumes.mv.x, cut_at=np.float32(0.0), cutting=np.uint32(0))
    # The balls that mark the wells' centres, three quarters of a cell across.
    marking = dict(first_well=volumes.mv.vector(middle).dual(), second_well=volumes.mv.vector(middle).dual(), n_wells=np.uint32(1),
                   ball_radius=np.float32(0.75 * spacing))
    glow_look = volumes.Look(np.eye(3), exposure=1.0, floor=glow_floor, opacity=glow_opacity, shading=glow_shading)
    skin_look = volumes.Look(np.eye(3), exposure=1.0, opacity=surface_opacity, shading=0.6, gloss=0.25)
    electron = dict(extent=shape, n_sites=np.uint32(n_sites))
    cells = dict(n_cells=np.uint32(8 * n_sites))
    threads = dict(n_threads=np.uint32(8 * n_sites))
    return dict(
        programs=dict(
            stepping=described(electron_program(step_source(cubical) + resting_entry + moving_entry + small_entry + energy_entry, {}),
                               electron | threads | dict(step_size=np.float32(step), spacing=np.float32(spacing),
                                                         rest_mass=np.float32(scenarios.mass))),
            linking=described(electron_program(linking_source, {}), cells | dict(step_size=np.float32(step))),
            filtering=described(electron_program(filter_source, {}), threads | cells),
            keeping=described(electron_program(keeping_source, {}), threads),
            pairing=described(electron_program(pairing_source, dict(metric=spatial.electron_metric)),
                              cells | dict(n_states=np.uint32(1), n_starts=np.uint32(1), n_chunks=np.uint32(-(-8 * n_sites // 1024)), chunk=np.uint32(1024))),
            acting=described(electron_program(acting_source(cubical), {}), electron | threads | dict(quarter_flux=np.float32(0.0))),
            combining=described(electron_program(combine_source, {}), cells | dict(n_states=np.uint32(1))),
            blending=described(electron_program(blending_source, {}), threads | dict(keep=np.float32(1.0), take=np.float32(0.0))),
            seeding=described(electron_program(seed_source, dict(at_rest=at_rest, at_rest_odd=at_rest_odd)),
                              electron | cells | threads | dict(seed=np.uint32(scenarios.noise_seed))),
            setting=described(space_program(spans_constant(cubical) + setting_source,
                                            dict(planes=volumes.planes, directions=volumes.planes.dual())),
                              electron | dict(spacing=np.float32(spacing), stiffness=np.float32(scenarios.mass * scenarios.omega ** 2),
                                              cap=np.float32(scenarios.voltage_cap * scenarios.mass), first=volumes.mv.vector([0.0, 0.0, 0.0]).dual(),
                                              second=volumes.mv.vector([0.0, 0.0, 0.0]).dual(), reach=np.float32(scenarios.reach),
                                              quarter_flux=np.float32(0.0), oscillator=np.float32(scenarios.ell))),
            reading=described(electron_program(spans_constant(cubical) + spin_constants(cubical) + reading_source,
                                               dict(metric=spatial.electron_metric, at_rest=at_rest, at_rest_odd=at_rest_odd, ramp=density_ramp,
                                                    turning_one=turning_inks[0], turning_other=turning_inks[1], still_grey=np.float32(still_grey))),
                              electron | dict(factor=np.uint32(paint_factor), exposure=np.float32(1.0), fullness=np.float32(1.0),
                                              n_states=np.uint32(1), spacing=np.float32(spacing), phase=np.float32(0.0),
                                              n_parts=np.uint32(n_parts), n_counts=np.uint32(n_counts))),
            summing=described(electron_program(summing_source, {}), dict(n_sums=np.uint32(1), n_parts=np.uint32(1))),
            colouring=described(electron_program(colouring_source, dict(hue_across=hue_plane[0], hue_along=hue_plane[1])),
                                dict(n_sites=np.uint32(n_sites), n_states=np.uint32(1), block=np.uint32(n_slots),
                                     n_probes=np.uint32(1), n_phases=np.uint32(scenarios.n_phases), n_parts=np.uint32(n_parts))),
            glowing=described(tracer(volumes.glow, glow_relief), tracing | cutting | marking | dict(ball_through=np.float32(0.0)) | volumes.lit(glow_look)),
            skinning=described(tracer(volumes.skin, surface_relief), tracing | cutting | marking | dict(ball_through=np.float32(ball_through))
                               | volumes.skinned(skin_look, surface_level)),
        ),
        display=display_source,
        readers=encoded(coefficients(readers.reshape(-1), spatial.Electron)),
        # A place's coefficients along each axis of space, for the page to place the eye by.
        axes=[np.frombuffer(coefficients(direction, volumes.Point), np.float32).tolist() for direction in volumes.planes.dual()],
        # The plane across each axis, for the page's slice.
        planes=[np.frombuffer(coefficients(plane, volumes.Plane), np.float32).tolist() for plane in volumes.planes],
        middle=middle.tolist(), periods=periods.tolist(),
        eye=coordinates(view.eye), facing=[coordinates(direction) for direction in (view.toward, view.across, view.up)],
        n_sites=n_sites, texels=texels.tolist(), n_block=n_slots, round_turns=round_turns, wide_turns=wide_turns, near_residual=near_residual, chunk=1024, noise_seed=scenarios.noise_seed,
        step=step, spacing=spacing, mass_omega=scenarios.mass_omega, voltage_cap=scenarios.voltage_cap, ell=scenarios.ell,
        most_courant=scenarios.most_courant, stability=scenarios.stability, top=top,
        halfway=float(scenarios.halfway_separation), solve_ms=solve_ms, hold_rounds=hold_rounds,
        kept_share=scenarios.kept_share, n_phases=scenarios.n_phases, n_parts=n_parts, n_counts=n_counts, exposure_percentile=exposure_percentile, most_steps=most_steps,
        visible_turn=2 * np.pi / (most_steps * turn_seconds),
        glow_floor=glow_floor, quiet_floor=quiet_floor, level_width=level_width, mode_residual=mode_residual, fade_seconds=fade_seconds,
        n_axial=n_axial, n_axial_levels=n_axial_levels,
        surface_level=surface_level, half_height=float(np.tan(half_angle)),
        reach=float(reach), size=list(view_size), levels_size=list(levels_size),
        scenes=[dict(name=name, separation=float(separation), velocity=float(speed), field=int(field))
                for name, separation, speed, field in zip(scenarios.scene_names, scenarios.scene_separations,
                                                         scenarios.scene_velocities, scenarios.scene_fields)],
        ranges=dict(separation=scenarios.separation_range, velocity=scenarios.velocity_range, field=scenarios.field_range),
        box_shape=list(box_shape),
    )


def page(rotation: np.ndarray, spacing: float) -> None:
    """Writes `electron_webgpu.html` from its template and `contents(rotation, spacing)`."""
    write_page(template_path, page_path, contents(rotation, spacing))


if __name__ == "__main__":
    arguments = sys.argv[1:]
    page(first_components if arguments[0] == "first" else np.load(arguments[1])["rotation"], scenarios.page_spacing)
