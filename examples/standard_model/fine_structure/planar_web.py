"""Standalone browser WebGPU page of the planar electron of `planar` in two wells of the electric potential on a
periodic cubical torus, in or out of a magnetic field: the two-dimensional companion of `electron_webgpu.html`.

The page steps the electron live with the leapfrog of `planar.leapfrog_step`, written out cell by cell in the `numga`
WGSL dialect. Each of the four kinds of cell, the vertices, the edges along `x` and along `y` and the faces, takes the
coboundary from its facets and the coboundary run back from the cells it is a facet of, every value carried across
half a link by a rotor in `sa` (`planar.uniform_field_coboundary`), and the electron's rest mass, the same everywhere,
with the sign of its grade (`planar.mass_well_hamiltonian`). The wells are periodic harmonic dips of the electric
potential, which turns each cell in place: it enters on the time links, half a step's turn
`(mv.sa * (-0.5 * step * potential)).exp()` on either side of each half's update, as `exact_modes.time_link_stepped`
steps it. Which facets a cell reads, with which sign, and which of them lies a step on is read off `Cubical.d` and
`Cubical.coboundary_edges` of a torus, so the page's step is the one `numga` takes. The field is held in sixteen-bit
floats, two components to a word, and every step's arithmetic is done in thirty-two.

The scene has two exact symmetries: the magnetic half turn about the middle of the box (`planar.uniform_half_turn`),
which takes one well onto the other in any quantized uniform field, and without a field the mirror between the wells.
Each is the pullback of a reflection of the torus through its middle vertex (`staggered.reflection_pullback`), with the
seam gauge rotor on the half-turn boundary, and the step commutes with both, so its modes fall into sectors of their
characters, named as a diatomic molecule's orbitals are. Behind the picture a block of states, enough for
the wells' lowest levels with all four copies of each, is solved round after round and never begun again while the
sliders move: each round filters every state by a short rollout at its own energy, kept within the bound window,
projects it onto its sector, and turns the block into the Ritz states of the energy, as `examples.util.exact_modes`
filters its blocks. Each new state carries on the name of the state it continues, so that the level diagram drawn
from the block follows each level through a change of the wells or the field. Of a level's four copies on the four
kinds of cell, the two whose large parts lie on the vertices and the faces read the orbital's own symmetry and are
the ones drawn. Refinement, on by default, fades in the shown state's projection onto its level's states in the block,
where it leaves at most half what the state leaves outside its turning in one step.

The field is drawn as an image a whole number of screen pixels to a cell, in the house colours of `planar_render`:
each colour the size of one real combination of a site's sixteen real components, the three combinations picked once
for each level shown, for the most colour at a steady brightness (`staggered.component_rotation`), turned from the
sizes of `xt`, `yt` and `sa`. Each kind of cell is read at the pixels as the static pictures read it
(`staggered.brought_to_sites`): its Fourier series on the torus, shifted from the cells' middles, read at every pixel.
Colours and phase are read in a frame that turns with the shown level's energy less a visible turn, so that the
level's phase turns once in `turn_seconds` while beats between levels and transients go at their own pace. Every
state stays on the GPU; what comes back to the page is small: the block's pairings under the energy, the spin, the
mirror and each kind of cell, each state's turn and residual, a state's characters, and the colour measures of a
batch of candidate combinations.

    python -m examples.standard_model.fine_structure.planar_web

writes `planar_electron_webgpu.html` beside this module.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from examples.standard_model.fine_structure import double_well_scenarios as wells
from examples.standard_model.fine_structure import planar
from examples.util import staggered
from numga import NumpyContext, stack
from numga.topology import Cubical
from numga.wgsl import Layout, compile
from numga.wgsl.page import encoded, write_page
from numga.wgsl.runner import coefficients

mv = planar.mv
space = NumpyContext(planar.space).multivector
page_path = Path(__file__).parent / "planar_electron_webgpu.html"
template_path = Path(__file__).parent / "planar_web_template.html"

# The box and its cells: those of the planar double well.
box_size, spacing = wells.box_size, wells.spacing
box_shape = wells.box_shape
# The wells as the fine-structure sweep against v/c of `geometric_calculus` lays its well (`wells.harmonic_scales` and
# `wells.vc_well`, kind 'voltage', of `discrete/numpy/examples`): a harmonic dip of the electric potential,
# `0.5 * mass * omega ** 2 * r ** 2`, capped at `voltage_cap` times the mass, short of the Klein regime; two wells the
# lower of two such dips wrapped periodically on the torus. Its orbitals keep their size at every v/c: `mass * omega`
# is fixed at `mass_omega`, so that the top of the lowest `shells` shells reaches `fill` of the box's width with its
# classical diameter, and `omega / mass == (v/c) ** 2`, so that the ground state's speed sets the relativistic effects,
# spin and orbit among them, and nothing else. The ground state's size, the oscillator length, is `ell`, and the wells'
# separation is counted in it. The leapfrog's step is at most `most_courant` cells and at most `stability` over the mass.
n_dim, shells, fill, voltage_cap = 2, 4, 0.6, 1.8
mass_omega = (2 * (shells - 1) + n_dim) / (fill / 2 * box_size[1]) ** 2
ell = float(1 / np.sqrt(mass_omega))
most_courant, stability = wells.most_courant, wells.stability
# The scenes' speed, in the middle of the page's range, and what it makes: the mass, the level spacing and the step.
velocity = 0.4
mass, omega = float(np.sqrt(mass_omega) / velocity), float(np.sqrt(mass_omega) * velocity)
step = min(most_courant * spacing, stability / mass)
# The uniform magnetic flux through the box's face, quantized in whole flux quanta on the periodic torus in the
# half-step periodic symmetric gauge (`planar.uniform_field_coboundary`): up to `max_flux_quanta` quanta (cyclotron
# frequency about a quarter of the level spacing), which splits the levels by their spin without crowding the orbital
# into the lattice's cells.
max_flux_quanta = int(round(0.25 * mass_omega * np.prod(box_size) / (2 * np.pi)))
# The separations, in `ell`, at which the bonding and antibonding levels of the two wells' lowest shell lie apart by
# three quarters, a half and a quarter of one well's spacing from `1s` to `1p` at the scenes' speed, read off the exact
# modes of the leapfrog in these wells by `planar_web_frames sweep`.
three_quarters_separation, halfway_separation, quarter_separation = 0.98, 1.83, 2.74
# The sliders' ranges: the separation up to half the box's long side, the wells as far apart as the torus allows, each
# as far from the other either way around, where the lower of the two dips is the torus's own; the speed from
# where the beat of the lowest two levels, at the scenes' separation, takes about ten seconds at the page's pace, the
# step shrinking as the mass grows, to where the top of the lowest four shells, four level spacings above the mass,
# reaches the mass; and the quantized magnetic flux from none up to `max_flux_quanta` flux quanta.
separation_range, velocity_range, field_range = (0.0, float(box_size[0] / 2 / ell)), (0.2, 0.5), (0, max_flux_quanta)
# The scenes the page starts from, each with every symmetry broken that the diagram reads: two wells of one depth
# clearly apart, the separation of the wells along `x` in `ell`, at the speed, in a uniform field of 3 flux quanta,
# which parts every level cleanly by its spin.
scene_separations = np.array([halfway_separation, quarter_separation, three_quarters_separation])   # [n_scenes]
scene_velocities = np.full(len(scene_separations), velocity)                  # [n_scenes]
scene_fields = np.full(len(scene_separations), 3, dtype=int)                  # [n_scenes]
scene_names = tuple(f"wells {separation:.1f} ℓ apart in a field" for separation in scene_separations)
# The random states a block is seeded with: noise on every component, gathered about each well within a Gaussian as wide
# as the top shell's classical reach, and the seed of the noise.
reach, noise_seed = fill / 2 * box_size[1], 1
# The level diagram's block: `n_block` states, a quarter of them kept in each sector of the half turn and the mirror,
# so that the lowest eight orbital levels, each with one of its four copies in every sector, fill it and the lowest
# four of them have four above them. Each round filters every state by a rollout of `n_round_steps` steps at its own
# energy, a state not yet near a mode by one of `n_wide_steps`, whose wider band catches a level a few spacings off;
# a fresh block is aimed at the levels the wells' shells predict, from the levels along their axis solved on
# `n_axial` places, and the highest state of each group is seeded anew every round to look for a level the block
# lacks. A rollout is as long as the level spacing takes to turn `round_turns` times a step's turn, `wide_turns` for
# the wider band, so that its band is the same share of the level spacing at every speed: the main lobe of its Hann
# window `4 * pi / round_turns` of the spacing either side. Ritz states within `level_width` of the level spacing of one
# another are one level as far as the energy can tell, and a state counts as near a mode below `near_residual`. The
# diagram's energies run from the mass to `top` level spacings above it, the top of `geometric_calculus`'s band.
n_block, round_turns, wide_turns, n_axial = 32, 20.0, 5.0, 256
level_width, near_residual, top = 0.05, 0.03, shells + 1.2
# A state is called a mode where what one step leaves outside its turning, over its size, is under `mode_residual`:
# above what rounding to sixteen bits leaves of a mode once it has evolved through a fade, about 1e-3, and under what a
# fifteenth of the nearest other level of its symmetry, a shell away, leaves.
mode_residual = 2e-3
# The colours of a state: the four phases over half a turn at which they are weighed; the shares of the colours' sizes
# and of the density under their exposures, read off histograms of `n_bins` bins; and the most candidates whose colours
# are weighed at once, with the step of the finite differences between them.
n_phases, exposure_share, density_share, n_bins = 4, 0.993, 0.999, 512
most_candidates, difference_step = 64, 1e-3
hue_floor, amplitude_weight = 0.05, 10.0
# The most steps of the leapfrog a second of wall time, however fast the display or the GPU, and the time the shown
# level's phase takes to turn once, read in the frame that turns with its energy, at that many steps a second. A
# refined state takes the place of the state shown over `fade_seconds`.
most_steps, turn_seconds, fade_seconds = 60, 2.0, 1.0
# The image: screen pixels to a cell, and the level diagram in points.
cell_pixels, levels_size = 20, (640, 220)
# The ramp of the density view, the two inks of the spin view, one for each sense of turning in the plane, and the grey
# of a place where the field carries no spin.
density_ramp = np.array([1.0, 0.62, 0.22])
spin_inks = np.array([[0.031, 0.569, 0.698], [0.918, 0.345, 0.047]])
still_grey = 0.6
# An electron at rest of positive energy on a cell of even grade, and on a cell of odd grade, where the rest mass
# enters with the other sign.
at_rest = ((mv.scalar() + mv.ta) / np.sqrt(2)).cast(planar.Electron)         # [] Electron+
at_rest_odd = ((mv.scalar() - mv.ta) / np.sqrt(2)).cast(planar.Electron)     # [] Electron+
# A half link's turn in the plane of the charge.
Turn = planar.PhaseRotor                                                      # Rotor+
# The four internal blades a cell's value has a component on; a site's real components are read through their reverses.
internal_blades = stack((mv.scalar(), mv.ts, mv.ta, mv.sa))                    # [4] Electron+
# The places of space: a direction along each axis, and the plane across each.
Point = planar.SpacePoint                                                     # Antivector-
planes = stack((space.x, space.y))                                            # [2] Plane+
directions = planes.dual()                                                    # [2] Point-


class Compiled(NamedTuple):
    """A program of the dialect and the layout of its buffers."""
    program: Any
    layout: Layout


# --- plumbing -------------------------------------------------------------------------
def cell_kinds(cubical: Cubical) -> list[tuple[int, np.ndarray]]:
    """The kinds of cell as the electron's chains hold them, grade after grade: each kind's grade and the axes it spans
    (`[n_dim]` of zero and one)."""
    return [(grade, spans) for grade in range(cubical.n_dim + 1) for spans in staggered.cell_kinds(cubical, grade)]


def facets(cubical: Cubical) -> list[list[tuple[int, np.ndarray, float, bool, int]]]:
    """For each kind of cell, the entries of the coboundary into a cell of that kind (`Cubical.d`), read at the middle
    of the torus: the kind of each facet, its anchor's step from the cell's anchor (`[n_dim]`), the entry's sign,
    whether the facet lies a step on along the axis it is crossed by (`Cubical.coboundary_edges`), and that axis."""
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


def kind_constants(cubical: Cubical) -> str:
    """The axes each kind of cell spans and the sign of its grade, as WGSL constants."""
    kinds = cell_kinds(cubical)
    spans = ", ".join(f"vec2<u32>({', '.join(str(int(axis)) for axis in kind_spans)})" for _, kind_spans in kinds)
    signs = ", ".join(repr(float(1 - 2 * (grade % 2))) for grade, _ in kinds)
    return f"const spans = array<vec2<u32>, {len(kinds)}>({spans});\nconst grade_signs = array<f32, {len(kinds)}>({signs});\n"


def spin_constants(cubical: Cubical) -> str:
    """Where the plane of space carries the value of each kind of cell when it multiplies the field from the left,
    `xy * blade == sign * other_blade`, the Hodge star of `planar.hodge_star`, as WGSL constants: the kind it goes to
    and the sign."""
    blades = []
    for _, spans in cell_kinds(cubical):
        blade = space.scalar()
        for axis in np.flatnonzero(spans):
            blade = blade ^ planes[int(axis)]
        blades.append(blade)
    targets, signs = [], []
    for blade in blades:
        image = space.xy * blade
        overlaps = [float(np.asarray(image.scalar_product(other.reverse()).to_array()).ravel()[0]) for other in blades]
        target = int(np.argmax(np.abs(overlaps)))
        targets.append(target)
        signs.append(overlaps[target] / float(np.asarray(blades[target].scalar_product(blades[target].reverse()).to_array()).ravel()[0]))
    kinds = ", ".join(f"{target}u" for target in targets)
    sizes = ", ".join(repr(sign) for sign in signs)
    return f"const spin_kinds = array<u32, {len(targets)}>({kinds});\nconst spin_signs = array<f32, {len(signs)}>({sizes});\n"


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
    half, its coboundary from its facets, less the coboundary run back from the cells it is a facet of, and the rest
    mass with the sign of the cell's grade; and a function for that Dirac operator of the whole field."""
    kinds = cell_kinds(cubical)
    entries = facets(cubical)
    n_dim, n_kinds = cubical.n_dim, len(kinds)

    def beside(offset: np.ndarray) -> str:
        return "site" if not offset.any() else f"beside(site, vec2<i32>({', '.join(str(int(o)) for o in offset)}))"

    def dirac(kind: int, read) -> list[str]:
        """The lines that name the cells beside a cell of `kind` and sum the Dirac operator there of the values
        `read` gives for them."""
        lines = []
        # From each facet, carried to the cell's middle by a half link: outgoing from this cell to its far facet,
        # and the reverse of the near facet's outgoing half link into this cell.
        covariant = []
        for number, (facet, offset, sign, far, axis) in enumerate(entries[kind]):
            lines.append(f"    let facet_{number} = {facet}u * n_sites + {beside(offset)};")
            turn = f"turns[{n_dim}u * here + {axis}u]" if far else f"turns[{n_dim}u * facet_{number} + {axis}u].reverse()"
            covariant.append(f"{sign} * {turn} * {read(f'facet_{number}')}")
        # From each cell this one is a facet of, the entry run back: its rotor reversed.
        codifferential = []
        for coface, coface_entries in enumerate(entries):
            for facet, offset, sign, far, axis in coface_entries:
                if facet != kind:
                    continue
                number = len(codifferential)
                lines.append(f"    let coface_{number} = {coface}u * n_sites + {beside(-offset)};")
                turn = f"turns[{n_dim}u * coface_{number} + {axis}u].reverse()" if far else f"turns[{n_dim}u * here + {axis}u]"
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
                                     f"    return -mv.sa * (mv.sa * dirac - {parity}.0 * mass * (mv.tsa * own * mv.s));",
                                     "}"]))
        whole = lambda cell: f"unpacked(source[base + {cell}])"
        functions.append("\n".join([f"fn dirac_{kind}(base: u32, site: u32) -> Electron {{",
                                     f"    let here = {kind}u * n_sites + site;"] + dirac(kind, whole) + ["    return dirac;", "}"]))
    last = n_kinds - 1
    rates = "\n".join(f"    if (kind == {kind}u) {{ return rate_{kind}(base, site, which); }}" for kind in range(last))
    diracs = "\n".join(f"    if (kind == {kind}u) {{ return dirac_{kind}(base, site); }}" for kind in range(last))
    return kind_constants(cubical) + step_header + packing + "\n\n".join(functions) + f"""

// The rate of one half of the field at a cell of any state of the block: `which` is minus one for the moving half,
// one for the resting half.
fn rate(index: u32, which: f32) -> Electron {{
    let base = (index / ({n_kinds}u * n_sites)) * {n_kinds}u * n_sites;
    let cell = index % ({n_kinds}u * n_sites);
    let kind = cell / n_sites;
    let site = cell % n_sites;
{rates}
    return rate_{last}(base, site, which);
}}

// The Dirac operator of the whole field at a cell of any state of the block.
fn dirac_at(index: u32) -> Electron {{
    let base = (index / ({n_kinds}u * n_sites)) * {n_kinds}u * n_sites;
    let cell = index % ({n_kinds}u * n_sites);
    let kind = cell / n_sites;
    let site = cell % n_sites;
{diracs}
    return dirac_{last}(base, site);
}}

// The energy at a cell of any state of the block: the Hamiltonian, the rate of both halves turned back by a quarter,
// `sa * rate`, with the electric potential, which the step lays on the time links.
fn energy_at(index: u32) -> Electron {{
    return mv.sa * (rate(index, 1.0) + rate(index, -1.0)) + potentials[index % ({n_kinds}u * n_sites)] * unpacked(source[index]);
}}

// Half a step's turn of the electric potential at a cell of any state of the block, the half of its time link on
// either side of each half's update.
fn time_turn(index: u32) -> Turn {{
    return (mv.sa * (-0.5 * step_size * potentials[index % ({n_kinds}u * n_sites)])).exp();
}}

fn grade_sign(index: u32) -> f32 {{
    return grade_signs[(index % ({n_kinds}u * n_sites)) / n_sites];
}}
"""


step_header = """
var<uniform> extent: vec2<u32>;
var<uniform> n_sites: u32;
var<uniform> n_threads: u32;
var<uniform> step_size: f32;
var<uniform> spacing: f32;
var<uniform> mass: f32;
var<storage, read> source: array<vec2<u32>>;
var<storage, read_write> onward: array<vec2<u32>>;
var<storage, read> potentials: array<f32>;
var<storage, read> turns: array<Turn>;

// The vertex `offset` steps from `site`, the torus closing on itself along every axis.
fn beside(site: u32, offset: vec2<i32>) -> u32 {
    let n = vec2<i32>(extent);
    let at = vec2<i32>(i32(site / extent.y), i32(site % extent.y));
    let to = ((at + offset) % n + n) % n;
    return u32(to.x * n.y + to.y);
}

// The resting half of a value (`sign` one) or its moving half (`sign` minus one), the split of the temporal parity
// `t * value * t.inverse()` taken with the sign of the cell's grade.
fn half_of(value: Electron, sign: f32) -> Electron {
    return 0.5 * (value + sign * (mv.t * value * mv.t.inverse()));
}
"""

# The resting half steps on by the rate of the moving half, then the moving half by the rate of the resting half, each
# from one buffer into the other and each turned by half a step of the potential before and after its update: the two
# halves of one step, each an entry of its own.
resting_entry = """
@compute @workgroup_size(64)
fn resting_step(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    let value = unpacked(source[index]);
    let resting = half_of(value, grade_sign(index));
    let turn = time_turn(index);
    onward[index] = packed(value - resting + turn * (turn * resting + step_size * rate(index, -1.0)));
}
"""

moving_entry = """
@compute @workgroup_size(64)
fn moving_step(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    let value = unpacked(source[index]);
    let moving = half_of(value, -grade_sign(index));
    let turn = time_turn(index);
    onward[index] = packed(value - moving + turn * (turn * moving + step_size * rate(index, 1.0)));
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
    onward[index] = packed(unpacked(source[index]) + (mv.sa * dirac_at(index)) / (2.0 * mass));
}
"""

# The energy of every state of a block, for the pairings that turn a filtered block into its levels.
energy_entry = """
@compute @workgroup_size(64)
fn energy(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    onward[index] = packed(energy_at(index));
}
"""

linking_source = """
var<uniform> n_cells: u32;
var<storage, read> halves: array<vec2<f32>>;
var<storage, read_write> turns: array<Turn>;

// The rotor of each half link a cell's facets are carried across, along each axis, made once for every field.
@compute @workgroup_size(64)
fn link(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let cell = id.x + id.y * groups.x * 64u;
    if (cell >= n_cells) { return; }
    let half = halves[cell];
    turns[2u * cell] = (half.x * mv.sa).exp();
    turns[2u * cell + 1u] = (half.y * mv.sa).exp();
}
"""

filter_source = """
var<uniform> n_threads: u32;
var<uniform> n_cells: u32;
var<storage, read> state: array<vec2<u32>>;
var<storage, read_write> filtered: array<Electron>;
var<storage, read_write> clock: array<u32>;
var<storage, read> aims: array<vec2<f32>>;
""" + packing + """
// Each step's state weighed by a Hann window over its own rollout, the second of its aim's two numbers steps long, and
// turned back by the turning of the level it is aimed at, the first, a step: a mode that turns so adds up, and the
// rest cancel. The turn so far is read in whole turns, its fraction taken before the cosine, and the sum is kept in
// thirty-two bits.
@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    let aim = aims[index / n_cells];
    let count = f32(clock[0]);
    let weight = select(0.0, 2.0 / aim.y * pow(sin(3.14159265 * (count + 0.5) / aim.y), 2.0), count < aim.y);
    let angle = 6.2831853 * fract(aim.x / 6.2831853 * count);
    let value = unpacked(state[index]);
    filtered[index] = filtered[index] + weight * (cos(angle) * value + sin(angle) * (mv.sa * value));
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
var<uniform> n_sites: u32;
var<uniform> n_states: u32;
var<uniform> n_chunks: u32;
var<uniform> chunk: u32;
var<uniform> offset: u32;
var<storage, read> left: array<vec2<u32>>;
var<storage, read> right: array<vec2<u32>>;
var<storage, read_write> partials: array<vec2<f32>>;
""" + packing + """
// Two cells' values paired plainly, every component with itself.
fn paired(a: Electron, b: Electron) -> f32 {
    return (metric(a) & b).scalar_product(one);
}

// A chunk's share of the pairings of each of the `n_states` states of `left` with the one state of `right`, and of
// each one's quarter turn with it.
@compute @workgroup_size(64)
fn correlate(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_states * n_chunks) { return; }
    let part = index % n_chunks;
    let state = index / n_chunks;
    var sums = vec2<f32>(0.0, 0.0);
    for (var cell = part * chunk; cell < min((part + 1u) * chunk, n_cells); cell++) {
        let start = unpacked(left[state * n_cells + cell]);
        let other = unpacked(right[cell]);
        sums = sums + vec2<f32>(paired(start, other), paired(mv.sa * start, other));
    }
    partials[offset + index] = sums;
}

// The pairings over the cells of each kind of every state of `left` with every state of `right`, the first also
// turned by a quarter: summed over the kinds, a map's matrix on the block where `right` holds its images; each kind's
// alone, how much of each state lies on that kind of cell.
@compute @workgroup_size(64)
fn kinds(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= 4u * n_states * n_states) { return; }
    let kind = index / (n_states * n_states);
    let first = (index / n_states) % n_states;
    let second = index % n_states;
    var sums = vec2<f32>(0.0, 0.0);
    for (var site = 0u; site < n_sites; site++) {
        let cell = kind * n_sites + site;
        let one_value = unpacked(left[first * n_cells + cell]);
        let other_value = unpacked(right[second * n_cells + cell]);
        sums = sums + vec2<f32>(paired(one_value, other_value), paired(mv.sa * one_value, other_value));
    }
    partials[offset + index] = sums;
}

// Each state of `left` paired with the same state of `right`, a step on, and its quarter turn with it; then each of the
// two paired with itself: the state's turn over the step, and how much of the step lies outside its turning.
@compute @workgroup_size(64)
fn diagonal(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= n_states) { return; }
    var turned = vec2<f32>(0.0, 0.0);
    var sizes = vec2<f32>(0.0, 0.0);
    for (var cell = 0u; cell < n_cells; cell++) {
        let one_value = unpacked(left[id.x * n_cells + cell]);
        let other_value = unpacked(right[id.x * n_cells + cell]);
        turned = turned + vec2<f32>(paired(one_value, other_value), paired(mv.sa * one_value, other_value));
        sizes = sizes + vec2<f32>(paired(one_value, one_value), paired(other_value, other_value));
    }
    partials[offset + 2u * id.x] = turned;
    partials[offset + 2u * id.x + 1u] = sizes;
}
"""

combine_source = """
var<uniform> n_cells: u32;
var<uniform> n_states: u32;
var<storage, read> block: array<vec2<u32>>;
var<storage, read> weights: array<vec2<f32>>;
var<storage, read_write> combined: array<vec2<u32>>;
""" + packing + """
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

// Every state of a block turned into a new basis: each new state the sum of the old ones, each weighed by a number and
// its quarter turn by another, `weights` holding each new state's numbers on the old in turn.
@compute @workgroup_size(64)
fn rotate(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_states * n_cells) { return; }
    let output = index / n_cells;
    let cell = index % n_cells;
    var sum = (0.0 * one).cast(Electron);
    for (var state = 0u; state < n_states; state++) {
        let value = unpacked(block[state * n_cells + cell]);
        let weight = weights[output * n_states + state];
        sum = sum + weight.x * value + weight.y * (mv.sa * value);
    }
    combined[index] = packed(sum);
}
"""

# The reflections of the torus through its middle vertex, along the axes `axes` (one where an axis is reflected): each
# cell reads the cell its corners reflect onto, whose anchor is the image of its far corner along those axes, with a
# sign for each reflected axis it spans, as `staggered.reflection_pullback` reads it. Along both axes it is the
# magnetic half turn about the middle (`planar.uniform_half_turn`), carrying the seam gauge rotor on `h_x == 0` and
# `h_y == 0`; along `x` alone the mirror between the wells.
reflecting = """
fn image_of(cell: u32, axes: vec2<u32>) -> u32 {
    let kind = cell / n_sites;
    let span = spans[kind];
    let site = cell % n_sites;
    let anchor = vec2<u32>(site / extent.y, site % extent.y);
    let image = select(anchor, (2u * (extent / 2u) + 2u * extent - anchor - span) % extent, axes == vec2<u32>(1u, 1u));
    return kind * n_sites + image.x * extent.y + image.y;
}

fn sign_of(cell: u32, axes: vec2<u32>) -> f32 {
    let span = spans[cell / n_sites];
    return select(1.0, -1.0, (span.x * axes.x + span.y * axes.y) % 2u == 1u);
}

fn half_turn_phase(cell: u32) -> f32 {
    let span = spans[cell / n_sites];
    let site = cell % n_sites;
    let anchor = vec2<u32>(site / extent.y, site % extent.y);
    let doubled = extent * 2u;
    let half_at = anchor * 2u + span;
    let n = vec2<f32>(doubled);
    let h = vec2<f32>(half_at);
    let flip_y = f32((doubled.y - half_at.y) % doubled.y);
    let on_y_seam = select(0.0, -0.5 * quarter_flux * n.y * (h.x - 0.5 * n.x), half_at.y == 0u);
    let on_x_seam = select(0.0, -0.5 * quarter_flux * n.x * (flip_y - 0.5 * n.y), half_at.x == 0u);
    return on_y_seam + on_x_seam;
}

fn reflected(base: u32, cell: u32, axes: vec2<u32>) -> Electron {
    let pulled = sign_of(cell, axes) * unpacked(source[base + image_of(cell, axes)]);
    if (all(axes == vec2<u32>(1u, 1u)) && quarter_flux != 0.0) {
        return (half_turn_phase(cell) * mv.sa).exp() * pulled;
    }
    return pulled;
}
"""

projecting_source = """
var<uniform> extent: vec2<u32>;
var<uniform> n_sites: u32;
var<uniform> n_threads: u32;
var<uniform> quarter_flux: f32;
var<storage, read> source: array<vec2<u32>>;
var<storage, read_write> onward: array<vec2<u32>>;
var<storage, read> characters: array<vec4<f32>>;
""" + packing + reflecting

# The projection's entry points, each a program of its own with `projecting_source` where it runs alone.
project_entry = """
// Each state projected onto its sector of the symmetries: the state itself, its half turn, its mirror and the mirror
// of its half turn, weighed by the state's own row of `characters`.
@compute @workgroup_size(64)
fn project(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    let n_cells = 4u * n_sites;
    let cell = index % n_cells;
    let base = index - cell;
    let weights = characters[index / n_cells];
    onward[index] = packed(weights.x * unpacked(source[index]) + weights.y * reflected(base, cell, vec2<u32>(1u, 1u))
                           + weights.z * reflected(base, cell, vec2<u32>(1u, 0u)) + weights.w * reflected(base, cell, vec2<u32>(0u, 1u)));
}
"""

mirrored_entry = """
// The mirror between the wells of every state.
@compute @workgroup_size(64)
fn mirrored(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    let cell = index % (4u * n_sites);
    onward[index] = packed(reflected(index - cell, cell, vec2<u32>(1u, 0u)));
}
"""

spun_entry = """
// The spin of every state as a map, `-0.5 * sa` times the plane of space carrying each kind of cell's value to the kind
// its blade becomes (`spin_kinds`, `spin_signs`), as `planar.spins` reads it: each cell reads the kind carried onto
// its own.
@compute @workgroup_size(64)
fn spun(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    let cell = index % (4u * n_sites);
    let partner = spin_kinds[cell / n_sites];
    onward[index] = packed(-0.5 * spin_signs[partner] * (mv.sa * unpacked(source[index - cell + partner * n_sites + cell % n_sites])));
}
"""

mirroring_source = """
var<uniform> extent: vec2<u32>;
var<uniform> n_sites: u32;
var<uniform> n_chunks: u32;
var<uniform> chunk: u32;
var<uniform> quarter_flux: f32;
var<storage, read> source: array<vec2<u32>>;
var<storage, read_write> sums: array<vec4<f32>>;
""" + packing + reflecting + """
fn paired(a: Electron, b: Electron) -> f32 {
    return (metric(a) & b).scalar_product(one);
}

// A chunk's share of the pairings of a state with its half turn and with its mirror, with itself, and of its spin,
// `-0.5` times its pairing with its quarter turn carried by the plane of space, as `planar.spins` reads it: over the
// pairing with itself, the first two are the state's characters under the symmetries, and the last its spin.
@compute @workgroup_size(64)
fn parities(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= n_chunks) { return; }
    var total = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var cell = id.x * chunk; cell < min((id.x + 1u) * chunk, 4u * n_sites); cell++) {
        let value = unpacked(source[cell]);
        let kind = cell / n_sites;
        let partner = unpacked(source[spin_kinds[kind] * n_sites + cell % n_sites]);
        total = total + vec4<f32>(paired(value, reflected(0u, cell, vec2<u32>(1u, 1u))), paired(value, reflected(0u, cell, vec2<u32>(1u, 0u))),
                                  paired(value, value), -0.5 * spin_signs[kind] * paired(partner, mv.sa * value));
    }
    sums[id.x] = total;
}
"""

# While a refined state takes the place of the state shown, both evolve and the state shown is moved toward the refined
# one, each frame keeping `keep` of itself and taking `take` of the refined state, the projection of the state shown
# and so already at its phase.
blending_source = """
var<uniform> n_cells: u32;
var<uniform> keep: f32;
var<uniform> take: f32;
var<storage, read> live: array<vec2<u32>>;
var<storage, read> estimate: array<vec2<u32>>;
var<storage, read_write> blended: array<vec2<u32>>;
""" + packing + """
@compute @workgroup_size(64)
fn blend(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let cell = id.x + id.y * groups.x * 64u;
    if (cell >= n_cells) { return; }
    blended[cell] = packed(keep * unpacked(live[cell]) + take * unpacked(estimate[cell]));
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

// Noise on every component of every cell, gathered about the wells by the envelope.
@compute @workgroup_size(64)
fn seed_states(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    let key = (index * 4u) ^ (seed * 2654435761u);
    let noise = (hashed(key) * one + hashed(key + 1u) * mv.ts + hashed(key + 2u) * mv.ta + hashed(key + 3u) * mv.sa).cast(Electron);
    seeds[index] = packed(envelope[index % n_cells] * noise);
}

// The harmonic approximation of the wells' ground level, as many states as there are kinds of cell, each with its
// large part on the cells of one kind: there the oscillator's Gaussian envelope times an electron at rest of positive
// energy on a cell of that grade. The stepper's `small_parts` adds the small parts on the cells beside them.
@compute @workgroup_size(64)
fn analytic(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= n_threads) { return; }
    let cell = index % n_cells;
    let kind = cell / n_sites;
    let odd = 0.5 - 0.5 * grade_signs[kind];
    let rest = (1.0 - odd) * at_rest + odd * at_rest_odd;
    seeds[index] = packed(f32(kind == index / n_cells) * ground[cell] * rest);
}
"""

setting_source = """
var<uniform> extent: vec2<u32>;
var<uniform> n_sites: u32;
var<uniform> spacing: f32;
var<uniform> stiffness: f32;
var<uniform> cap: f32;
var<uniform> first: Point;
var<uniform> second: Point;
var<uniform> reach: f32;
var<uniform> quarter_flux: f32;
var<uniform> oscillator: f32;
var<storage, read_write> potentials: array<f32>;
var<storage, read_write> halves: array<vec2<f32>>;
var<storage, read_write> envelope: array<f32>;
var<storage, read_write> ground: array<f32>;

// The shortest displacement on the torus from a well to a cell, each axis wrapped onto half the box either way.
fn periodic_offset(displacement: Point, periods: vec2<f32>) -> Point {
    let along = planes & displacement;
    let wrapped = along - round(along / periods) * periods;
    return (directions * wrapped).sum();
}

// At every cell: the electric potential at its middle, the lower of the wells' periodic harmonic dips,
// `0.5 * stiffness * r**2` about each well's centre, capped at `cap`; how much of a random state gathers there, a
// periodic Gaussian of width `reach` about each well; the envelope of the wells' harmonic ground level there, a
// periodic Gaussian of the oscillator's width about each well; and the outgoing half-step angles in `sa` on the
// doubled half-step torus, carrying exact uniform flux `quarter_flux` through every quarter-plaquette in the periodic
// symmetric gauge (`planar.uniform_field_coboundary`).
@compute @workgroup_size(64)
fn set_cells(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let cell = id.x + id.y * groups.x * 64u;
    if (cell >= 4u * n_sites) { return; }
    let span = spans[cell / n_sites];
    let site = cell % n_sites;
    let anchor = vec2<u32>(site / extent.y, site % extent.y);
    let periods = vec2<f32>(extent) * spacing;
    let steps = vec2<f32>(anchor) + 0.5 * vec2<f32>(span) - vec2<f32>(extent / 2u);
    let middle = (directions * steps).sum() * spacing;
    let from_first = periodic_offset(middle - first, periods).antinorm();
    let from_second = periodic_offset(middle - second, periods).antinorm();
    let nearest = min(from_first, from_second);
    potentials[cell] = min(0.5 * stiffness * nearest * nearest, cap);
    envelope[cell] = exp(-0.5 * from_first * from_first / (reach * reach)) + exp(-0.5 * from_second * from_second / (reach * reach));
    ground[cell] = exp(-0.5 * from_first * from_first / (oscillator * oscillator))
                 + exp(-0.5 * from_second * from_second / (oscillator * oscillator));
    let doubled = extent * 2u;
    let half_at = anchor * 2u + span;
    let n = vec2<f32>(doubled);
    let h = vec2<f32>(half_at);
    let seam_x = select(1.0, 1.0 + n.x, half_at.x == doubled.x - 1u);
    let seam_y = select(1.0, 1.0 + n.y, half_at.y == doubled.y - 1u);
    halves[cell] = vec2<f32>(-0.5 * quarter_flux * (h.y - 0.5 * n.y) * seam_x,
                              0.5 * quarter_flux * (h.x - 0.5 * n.x) * seam_y);
}
"""

reading_source = """
var<uniform> extent: vec2<u32>;
var<uniform> n_sites: u32;
var<uniform> canvas: vec2<u32>;
var<uniform> n_states: u32;
var<uniform> phase: f32;
var<uniform> n_phases: u32;
var<uniform> n_bins: u32;
var<uniform> exposure_share: f32;
var<uniform> density_share: f32;
var<storage, read> state: array<vec2<u32>>;
var<storage, read> readers: array<Electron>;
var<storage, read_write> picks: array<Electron>;
var<storage, read_write> image: array<vec4<f32>>;
var<storage, read_write> tallies: array<atomic<u32>>;
var<storage, read> kernels: array<f32>;
var<storage, read_write> rows: array<Electron>;
""" + packing + """
// The weights by which a kind of cell's values, at its cells' middles, are read at a place of the finer grid the
// picture is drawn on, `canvas` places along each axis: along `x` from the table of the kind's offset, half a step
// where the kind spans `x`, then along `y` likewise. Each table is the torus's band-limited interpolation, its Fourier
// series shifted by the offset and read at the finer places, as `staggered.brought_to_sites` reads it.
fn along_x(span: u32, column: u32, source: u32) -> f32 {
    return kernels[(span * canvas.x + column) * extent.x + source];
}

fn along_y(span: u32, row: u32, source: u32) -> f32 {
    return kernels[2u * canvas.x * extent.x + (span * canvas.y + row) * extent.y + source];
}

// The exposure and fullness, kept as the bits of floats after the histograms.
fn exposure() -> f32 {
    return bitcast<f32>(atomicLoad(&tallies[2u + 2u * n_bins]));
}

fn fullness() -> f32 {
    return bitcast<f32>(atomicLoad(&tallies[3u + 2u * n_bins]));
}

// Two values paired plainly, every component with itself.
fn paired(a: Electron, b: Electron) -> f32 {
    return (metric(a) & b).scalar_product(one);
}

// The first state read along `x` at every column of the finer grid, for each kind of cell and each row of its cells,
// and turned in `sa` by `phase` as a level of positive energy turns over time, `cos(phase) * value - sin(phase) *
// (mv.sa * value)`.
@compute @workgroup_size(64)
fn along_rows(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= 4u * canvas.x * extent.y) { return; }
    let kind = index / (canvas.x * extent.y);
    let column = (index / extent.y) % canvas.x;
    let row = index % extent.y;
    var sum = (0.0 * one).cast(Electron);
    for (var source = 0u; source < extent.x; source++) {
        sum = sum + along_x(spans[kind].x, column, source) * unpacked(state[kind * n_sites + source * extent.y + row]);
    }
    rows[index] = cos(phase) * sum - sin(phase) * (mv.sa * sum);
}

// The values of every kind of cell at a pixel, read along `y` from the rows: `x` across and `y` up, one pixel to each
// place of the finer grid.
fn values_at(index: u32) -> array<Electron, 4> {
    let column = index % canvas.x;
    let row = canvas.y - 1u - index / canvas.x;
    var values: array<Electron, 4>;
    for (var kind = 0u; kind < 4u; kind++) {
        var sum = (0.0 * one).cast(Electron);
        for (var source = 0u; source < extent.y; source++) {
            sum = sum + along_y(spans[kind].y, row, source) * rows[(kind * canvas.x + column) * extent.y + source];
        }
        values[kind] = sum;
    }
    return values;
}

// The value of a kind of cell of a state of the block at a vertex, read along both axes from the cells' middles.
fn vertex_value(base: u32, kind: u32, site: u32) -> Electron {
    let column = (site / extent.y) * (canvas.x / extent.x);
    let row = (site % extent.y) * (canvas.y / extent.y);
    var sum = (0.0 * one).cast(Electron);
    for (var x = 0u; x < extent.x; x++) {
        let weight = along_x(spans[kind].x, column, x);
        if (weight == 0.0) { continue; }
        for (var y = 0u; y < extent.y; y++) {
            sum = sum + weight * along_y(spans[kind].y, row, y) * unpacked(state[base + kind * n_sites + x * extent.y + y]);
        }
    }
    return sum;
}

// The house colours: each the size of one real combination of the components of every kind of cell, read at the
// pixel and in the frame turning with the shown level (`phase`), over their exposure; as the level's phase turns in
// that frame, its colours pulse twice a turn.
@compute @workgroup_size(64)
fn paint_field(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= canvas.x * canvas.y) { return; }
    let values = values_at(index);
    var colours = vec3<f32>(0.0, 0.0, 0.0);
    for (var kind = 0u; kind < 4u; kind++) {
        colours = colours + vec3<f32>(values[kind].scalar_product(readers[kind]), values[kind].scalar_product(readers[4u + kind]),
                                      values[kind].scalar_product(readers[8u + kind]));
    }
    image[index] = vec4<f32>(abs(colours) / exposure(), 1.0);
}

// The probability density, the plain pairing of every value with itself, on one ramp of colour.
@compute @workgroup_size(64)
fn paint_density(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= canvas.x * canvas.y) { return; }
    let values = values_at(index);
    var density = 0.0;
    for (var kind = 0u; kind < 4u; kind++) {
        density = density + paired(values[kind], values[kind]);
    }
    image[index] = vec4<f32>(density / fullness() * ramp, 1.0);
}

// The conventional phase: every cell's value, read in the frame turning with the shown level, against an electron
// at rest of positive energy on a cell of its grade and against that electron's quarter turn in `sa`, summed into the
// two parts of one complex number, its angle the hue and its size the brightness: a level's hue turns with its phase.
@compute @workgroup_size(64)
fn paint_phase(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= canvas.x * canvas.y) { return; }
    let values = values_at(index);
    var along = 0.0;
    var across = 0.0;
    for (var kind = 0u; kind < 4u; kind++) {
        let odd = 0.5 - 0.5 * grade_signs[kind];
        let rest = (1.0 - odd) * at_rest + odd * at_rest_odd;
        along = along + paired(rest, values[kind]);
        across = across + paired(mv.sa * rest, values[kind]);
    }
    let size = sqrt(along * along + across * across) / sqrt(fullness());
    let angle = atan2(across, along);
    image[index] = vec4<f32>(size * (0.5 + 0.5 * vec3<f32>(cos(angle), cos(angle - 2.0943951), cos(angle + 2.0943951))), 1.0);
}

// The spin at each place, the patch of the plane of space the field turns in: `-0.5` times the pairing of the field
// with its quarter turn in `sa` carried by the plane, `sa * xy * field`, the plane carrying each kind of cell's value
// to the kind its blade becomes (`spin_kinds`, `spin_signs`), as `planar.spins` reads it. The sense of the spin picks
// the ink, how polarized the field is there, its spin over half its density, the saturation, and the density the
// brightness.
@compute @workgroup_size(64)
fn paint_spin(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= canvas.x * canvas.y) { return; }
    let values = values_at(index);
    var spin = 0.0;
    var density = 0.0;
    for (var kind = 0u; kind < 4u; kind++) {
        spin = spin - 0.5 * spin_signs[kind] * paired(values[spin_kinds[kind]], mv.sa * values[kind]);
        density = density + paired(values[kind], values[kind]);
    }
    let polarized = min(2.0 * abs(spin) / max(density, 1e-20), 1.0);
    let ink = select(spin_against, spin_along, spin > 0.0);
    image[index] = vec4<f32>(density / fullness() * ((1.0 - polarized) * vec3<f32>(still_grey) + polarized * ink), 1.0);
}

// The value of each kind of cell at the vertices of every state of a block, and of every state's quarter turn after
// them, `mv.sa * value`.
@compute @workgroup_size(64)
fn sample(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if (index >= 2u * n_states * n_sites) { return; }
    let which = index / n_sites;
    let site = index % n_sites;
    for (var kind = 0u; kind < 4u; kind++) {
        let value = vertex_value((which % n_states) * 4u * n_sites, kind, site);
        let quarter = f32(which >= n_states);
        picks[4u * index + kind] = (1.0 - quarter) * value + quarter * (mv.sa * value);
    }
}

// The sizes of the three colours at a vertex of the first state, at the phases across half a turn, and its density.
fn vertex_colours(site: u32, phase_number: u32) -> vec3<f32> {
    let angle = 3.14159265 * f32(phase_number) / f32(n_phases);
    var colours = vec3<f32>(0.0, 0.0, 0.0);
    for (var kind = 0u; kind < 4u; kind++) {
        let held_value = vertex_value(0u, kind, site);
        let value = cos(angle) * held_value + sin(angle) * (mv.sa * held_value);
        colours = colours + vec3<f32>(value.scalar_product(readers[kind]), value.scalar_product(readers[4u + kind]),
                                      value.scalar_product(readers[8u + kind]));
    }
    return abs(colours);
}

fn vertex_density(site: u32) -> f32 {
    var density = 0.0;
    for (var kind = 0u; kind < 4u; kind++) {
        let value = vertex_value(0u, kind, site);
        density = density + paired(value, value);
    }
    return density;
}

// The exposure of the first state, read on the GPU in three passes over the vertices: the largest size of a colour and
// the largest density, as the bits of non-negative floats, which order as the floats do; histograms of both in
// `n_bins` bins up to those; and the sizes under which the shares `exposure_share` and `density_share` of them lie,
// kept after the histograms.
@compute @workgroup_size(64)
fn extremes(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= n_sites) { return; }
    for (var phase_number = 0u; phase_number < n_phases; phase_number++) {
        let colours = vertex_colours(id.x, phase_number);
        atomicMax(&tallies[0], bitcast<u32>(max(max(colours.x, colours.y), colours.z)));
    }
    atomicMax(&tallies[1], bitcast<u32>(vertex_density(id.x)));
}

@compute @workgroup_size(64)
fn histogram(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= n_sites) { return; }
    let top = max(bitcast<f32>(atomicLoad(&tallies[0])), 1e-30);
    for (var phase_number = 0u; phase_number < n_phases; phase_number++) {
        let colours = vertex_colours(id.x, phase_number);
        for (var colour = 0u; colour < 3u; colour++) {
            atomicAdd(&tallies[2u + min(u32(colours[colour] / top * f32(n_bins)), n_bins - 1u)], 1u);
        }
    }
    let densest = max(bitcast<f32>(atomicLoad(&tallies[1])), 1e-30);
    atomicAdd(&tallies[2u + n_bins + min(u32(vertex_density(id.x) / densest * f32(n_bins)), n_bins - 1u)], 1u);
}

@compute @workgroup_size(1)
fn percentiles() {
    let tops = vec2<f32>(bitcast<f32>(atomicLoad(&tallies[0])), bitcast<f32>(atomicLoad(&tallies[1])));
    let totals = vec2<f32>(f32(3u * n_phases * n_sites), f32(n_sites));
    let shares = vec2<f32>(exposure_share, density_share);
    for (var which = 0u; which < 2u; which++) {
        var above = 0.0;
        var bin = n_bins;
        while (bin > 0u && above + f32(atomicLoad(&tallies[2u + which * n_bins + bin - 1u])) <= (1.0 - shares[which]) * totals[which]) {
            above = above + f32(atomicLoad(&tallies[2u + which * n_bins + bin - 1u]));
            bin = bin - 1u;
        }
        atomicStore(&tallies[2u + 2u * n_bins + which], bitcast<u32>(max(f32(bin) / f32(n_bins) * tops[which], 1e-12)));
    }
}
"""

# How a candidate's colours look over the phases across half a turn, after `staggered.component_measure`, summed on the
# GPU over every vertex: a candidate weighs the states whose values at the vertices `picks` holds, each by a number and
# its quarter turn by another, and reads its three colours through readers of its own, one for each colour and kind of
# cell. For each phase, the sums over the sites of the brightness, and of the brightness times the hue and the hue's
# squares, give the brightness-weighed spread of the hues about their mean; the measure is minus the mean over the
# phases of the log of how many colours a frame shows side by side, and the spread of the brightness over its mean.
colouring_source = """
var<uniform> n_sites: u32;
var<uniform> n_states: u32;
var<uniform> n_candidates: u32;
var<uniform> n_phases: u32;
var<uniform> quarter: u32;
var<uniform> hue_floor: f32;
var<uniform> amplitude_weight: f32;
var<storage, read> picks: array<Electron>;
var<storage, read> weighing: array<vec2<f32>>;
var<storage, read> reading: array<Electron>;
var<storage, read_write> moments: array<vec4<f32>>;
var<storage, read_write> measures: array<f32>;

@compute @workgroup_size(64)
fn colour_moments(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= n_candidates * n_phases) { return; }
    let candidate = id.x / n_phases;
    let angle = 3.14159265 * f32(id.x % n_phases) / f32(n_phases);
    var sums = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (var site = 0u; site < n_sites; site++) {
        var colours = vec3<f32>(0.0, 0.0, 0.0);
        for (var kind = 0u; kind < 4u; kind++) {
            // The candidate's state at the phase, `cos(angle) * state + sin(angle) * (mv.sa * state)`, on this kind.
            var at_phase = (0.0 * one).cast(Electron);
            for (var state = 0u; state < n_states; state++) {
                let weights = weighing[candidate * n_states + state];
                let plain = picks[4u * (state * n_sites + site) + kind];
                let turned = picks[4u * (quarter + state * n_sites + site) + kind];
                at_phase = at_phase + cos(angle) * (weights.x * plain + weights.y * turned) + sin(angle) * (weights.x * turned - weights.y * plain);
            }
            let readers = 12u * candidate + kind;
            colours = colours + vec3<f32>(at_phase.scalar_product(reading[readers]), at_phase.scalar_product(reading[readers + 4u]),
                                          at_phase.scalar_product(reading[readers + 8u]));
        }
        colours = abs(colours);
        let brightness = colours.x + colours.y + colours.z;
        let size = sqrt(colours.x * colours.x + colours.y * colours.y + colours.z * colours.z) + 1e-12;
        // The colour's offset in the plane across the grey axis of colour space, its hue.
        let hue = vec2<f32>(0.70710678 * (colours.x - colours.y), 0.40824829 * (colours.x + colours.y - 2.0 * colours.z)) / size;
        sums[0] += brightness;
        sums[1] += brightness * hue.x;
        sums[2] += brightness * hue.y;
        sums[3] += brightness * hue.x * hue.x;
        sums[4] += brightness * hue.x * hue.y;
        sums[5] += brightness * hue.y * hue.y;
    }
    moments[2u * id.x] = vec4<f32>(sums[0], sums[1], sums[2], sums[3]);
    moments[2u * id.x + 1u] = vec4<f32>(sums[4], sums[5], 0.0, 0.0);
}

@compute @workgroup_size(64)
fn colour_measures(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= n_candidates) { return; }
    var logs = 0.0;
    var total = 0.0;
    var squares = 0.0;
    for (var phase_number = 0u; phase_number < n_phases; phase_number++) {
        let first = moments[2u * (id.x * n_phases + phase_number)];
        let second = moments[2u * (id.x * n_phases + phase_number) + 1u];
        let weight = first.x + 1e-30;
        let mean = vec2<f32>(first.y, first.z) / weight;
        let uu = first.w / weight - mean.x * mean.x;
        let uv = second.x / weight - mean.x * mean.y;
        let vv = second.y / weight - mean.y * mean.y;
        logs = logs + log((uu + hue_floor) * (vv + hue_floor) - uv * uv);
        total = total + first.x;
        squares = squares + first.x * first.x;
    }
    let count = f32(n_phases);
    let mean = total / count;
    measures[id.x] = -logs / count + amplitude_weight * sqrt(max(squares / count - mean * mean, 0.0)) / mean;
}
"""

display_source = """
struct View {
    columns: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<storage, read> image: array<vec4<f32>>;
@group(0) @binding(1) var<uniform> view: View;

@vertex
fn vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let corner = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fragment(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let colour = image[u32(at.y) * view.columns + u32(at.x)];
    return vec4<f32>(clamp(colour.xyz, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"""


def interpolation_kernels(n: int, factor: int) -> np.ndarray:
    """The torus's band-limited interpolation along an axis of `n` cells, read `factor` times as finely, for cells
    whose middles lie on the vertices and for cells whose middles lie half a step on (`[2, n * factor, n]`), as
    `staggered.brought_to_sites` reads it: the Fourier series of the samples, its fastest wave shared between the two
    waves it stands for, shifted by the offset and read at the finer places."""
    places = np.arange(n * factor)[:, None] / factor - np.arange(n)[None, :]   # [n * factor, n]
    waves = np.arange(1, n // 2)
    tables = []
    for offset in (0.0, 0.5):
        u = places - offset
        tables.append((1 + 2 * np.cos(2 * np.pi * waves[:, None, None] * u[None] / n).sum(axis=0) + np.cos(np.pi * u)) / n)
    return np.array(tables)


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
    program = compile(source, planar.ga, dict(Electron=planar.Electron, Turn=Turn), dict(one=mv.scalar()) | constants)
    return Compiled(program, Layout(program, planar.ga.gatype.scalar()))


def space_program(source: str, constants: dict) -> Compiled:
    """A program over the plane of space, its places of type `Point` and its lines `Plane`."""
    program = compile(source, planar.space, dict(Point=Point, Plane=planar.space.gatype.vector()), constants)
    return Compiled(program, Layout(program, planar.space.gatype.scalar()))


def sources(cubical: Cubical) -> dict[str, tuple[str, Any, dict]]:
    """Every program of the page by name: its source, the algebra it is compiled over (`electron_program` or
    `space_program`), and its constants."""
    kinds = kind_constants(cubical)
    return dict(
        stepping=(step_source(cubical) + resting_entry + moving_entry + small_entry + energy_entry, electron_program, {}),
        linking=(linking_source, electron_program, {}),
        filtering=(filter_source, electron_program, {}),
        keeping=(keeping_source, electron_program, {}),
        pairing=(pairing_source, electron_program, dict(metric=planar.electron_metric)),
        combining=(combine_source, electron_program, {}),
        projecting=(kinds + spin_constants(cubical) + projecting_source + project_entry + mirrored_entry + spun_entry, electron_program, {}),
        mirroring=(kinds + spin_constants(cubical) + mirroring_source, electron_program, dict(metric=planar.electron_metric)),
        blending=(blending_source, electron_program, {}),
        seeding=(kinds + seed_source, electron_program, dict(at_rest=at_rest, at_rest_odd=at_rest_odd)),
        setting=(kinds + setting_source, space_program, dict(planes=planes, directions=directions)),
        colouring=(colouring_source, electron_program, {}),
        reading=(kinds + spin_constants(cubical) + reading_source, electron_program,
                 dict(metric=planar.electron_metric, at_rest=at_rest, at_rest_odd=at_rest_odd, ramp=density_ramp,
                      spin_along=spin_inks[0], spin_against=spin_inks[1], still_grey=np.float32(still_grey))),
    )


def contents() -> dict:
    """Everything the page needs for the box cut into cells of side `spacing`: its programs with their uniforms, the
    scenes it starts from, and its settings."""
    cubical = Cubical.torus(box_shape)
    shape = np.array(box_shape, dtype=np.uint32)
    n_sites = cubical.n_vertices
    n_cells = 4 * n_sites
    kinds = cell_kinds(cubical)
    chunk = 256
    electron = dict(extent=shape, n_sites=np.uint32(n_sites))
    cells = dict(n_cells=np.uint32(n_cells))
    threads = dict(n_threads=np.uint32(n_cells))
    uniforms = dict(
        stepping=electron | threads | dict(step_size=np.float32(step), spacing=np.float32(spacing), mass=np.float32(mass)),
        linking=cells,
        filtering=threads | cells,
        keeping=threads,
        pairing=cells | dict(n_sites=np.uint32(n_sites), n_states=np.uint32(1), n_chunks=np.uint32(-(-n_cells // chunk)),
                             chunk=np.uint32(chunk), offset=np.uint32(0)),
        combining=cells | dict(n_states=np.uint32(1)),
        projecting=electron | threads | dict(quarter_flux=np.float32(0.0)),
        mirroring=electron | dict(n_chunks=np.uint32(-(-n_cells // chunk)), chunk=np.uint32(chunk), quarter_flux=np.float32(0.0)),
        seeding=dict(n_sites=np.uint32(n_sites)) | cells | threads | dict(seed=np.uint32(noise_seed)),
        setting=electron | dict(spacing=np.float32(spacing), stiffness=np.float32(mass * omega ** 2),
                                cap=np.float32(voltage_cap * mass), first=space.vector([0.0, 0.0]).dual(),
                                second=space.vector([0.0, 0.0]).dual(), reach=np.float32(reach),
                                quarter_flux=np.float32(0.0), oscillator=np.float32(ell)),
        blending=cells | dict(keep=np.float32(1.0), take=np.float32(0.0)),
        colouring=dict(n_sites=np.uint32(n_sites), n_states=np.uint32(1), n_candidates=np.uint32(1), n_phases=np.uint32(n_phases),
                       quarter=np.uint32(n_sites), hue_floor=np.float32(hue_floor), amplitude_weight=np.float32(amplitude_weight)),
        reading=electron | dict(canvas=np.array([1, 1], dtype=np.uint32), n_states=np.uint32(1), phase=np.float32(0.0),
                                n_phases=np.uint32(n_phases), n_bins=np.uint32(n_bins), exposure_share=np.float32(exposure_share),
                                density_share=np.float32(density_share)),
    )
    # The components the colours read at first, `xt`, `yt` and `sa`: the scalar parts of the edges along `x` and along
    # `y`, and the `sa` part of the vertices, each a site's component numbered kind by kind, four to a kind.
    along_x, along_y = (next(number for number, (_, spans) in enumerate(kinds) if list(spans) == axis) for axis in ([1, 0], [0, 1]))
    first_components = [4 * along_x, 4 * along_y, 3]
    return dict(
        programs={name: described(build(source, constants), uniforms[name]) for name, (source, build, constants) in sources(cubical).items()},
        display=display_source,
        # Each internal blade's reverse, through which a component is read, as an `Electron`'s coefficients.
        blades=[np.frombuffer(coefficients(internal_blades[number].reverse(), planar.Electron), np.float32).tolist() for number in range(4)],
        first_components=first_components,
        # A place's coefficients along each axis of space, for the page to place the wells by.
        axes=[np.frombuffer(coefficients(direction, Point), np.float32).tolist() for direction in directions],
        n_sites=n_sites, n_cells=n_cells, box_shape=list(box_shape), n_block=n_block, round_turns=round_turns,
        wide_turns=wide_turns, n_axial=n_axial, level_width=level_width, near_residual=near_residual, top=top,
        chunk=chunk, noise_seed=noise_seed, step=step, spacing=spacing, mass_omega=mass_omega, voltage_cap=voltage_cap,
        mode_residual=mode_residual, n_phases=n_phases, n_bins=n_bins, most_candidates=most_candidates, difference_step=difference_step,
        most_steps=most_steps, visible_turn=2 * np.pi / (most_steps * turn_seconds), fade_seconds=fade_seconds,
        cell_pixels=cell_pixels, levels_size=list(levels_size), ell=ell, halfway=float(halfway_separation),
        most_courant=most_courant, stability=stability,
        scenes=[dict(name=name, separation=float(separation), velocity=float(speed), field=int(field))
                for name, separation, speed, field in zip(scene_names, scene_separations, scene_velocities, scene_fields)],
        ranges=dict(separation=separation_range, velocity=velocity_range, field=field_range),
    )


def page() -> None:
    """Writes `planar_electron_webgpu.html` from its template and `contents()`."""
    write_page(template_path, page_path, contents())


if __name__ == "__main__":
    page()
