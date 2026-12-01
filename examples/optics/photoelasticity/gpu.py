"""The light of a pile of beads between crossed and between parallel circular polarizers, drawn on the GPU sample by
sample.

Each sample finds the bead that covers it among the few beads of its cell of a coarse grid. A bead's stress is the
sum of Flamant's spreads from its contacts, an isotropic tension, and a stress frozen into its rim when it was made,
self-balanced and free of traction on the rim, as a temperature profile frozen in leaves it; the bead may carry a
uniform birefringence frozen into the sheet it was cut from, along an axis of its own, which adds to the stress's
deviator as the stress that would match it; its material passes a slightly tinted share of the light; the tension and the isotropic part of every spread
delay both polarizations alike, so only the deviator reaches the light, and the deviator of a spread along a unit
direction `radial` is the spread times that direction turned twice, `(radial * reference) * (radial * reference)`, an
even element. Summed over the bead's contacts, its norm is the difference of the principal stresses, with no eigenproblem
to solve. Between crossed circular polarizers the light of a stress difference is read off a chart computed once from
the example's polariscope; parallel polarizers pass whatever crossed ones stop.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from numga import NumpyContext, stack
from numga.render import Camera
from numga.wgsl import Shader, sampled
from examples.optics.photoelasticity import core

real = NumpyContext(core.ga).multivector
# A direction turned twice against the reference direction: a scalar and a part in the plate's plane.
Turned = ((real.x.dual() + real.y.dual()) * real.x.dual()).squared().gatype   # Even+

pile_source = '''
struct Sample {
    crossed: vec3<f32>,
    parallel: vec3<f32>,
}
var<uniform> n_beads: u32;
var<uniform> n_strongest: u32;
var<uniform> n_cells: u32;
var<uniform> cell_size: f32;
var<uniform> chart_step: f32;
var<uniform> half_width: f32;
var<uniform> lid_height: f32;
var<uniform> edge_stress: f32;
var<uniform> edge_power: f32;
var<storage, read> tint: array<f32>;
var<storage, read> frozen: array<Turned>;
var<storage, read> centres: array<Planar>;
var<storage, read> radii: array<f32>;
var<storage, read> contacts: array<Planar>;
var<storage, read> forces: array<Cut>;
var<storage, read> cell_starts: array<u32>;
var<storage, read> members: array<u32>;
var<storage, read> chart: array<vec3<f32>>;

fn chart_colour(difference: f32) -> vec3<f32> {
    let last = arrayLength(&chart) - 1u;
    let entry = min(difference / chart_step, f32(last));
    let below = u32(floor(entry));
    return mix(chart[below], chart[min(below + 1u, last)], entry - floor(entry));
}

fn sample(place: vec2<f32>) -> Sample {
    let at = middle + (axes * screen(place)).sum() * half_height;
    // The cell of the coarse grid that holds the place, and the bead among its members that covers it.
    let column = u32(clamp(((mv.x & at) - left) / cell_size, 0.0, f32(n_cells - 1u)));
    let row = u32(clamp(((mv.y & at) - bottom) / cell_size, 0.0, f32(n_cells - 1u)));
    let cell = row * n_cells + column;
    // Two beads pressed together share the chord through their overlap, as pressed rubber flattens: a place belongs
    // to the bead of least power, its squared distance from the centre less its squared radius, among those it lies
    // in. The floor, the walls and the lid flatten the beads pressed into them the same way.
    var bead = n_beads;
    var least = 0.0;
    for (var member = cell_starts[cell]; member < cell_starts[cell + 1u]; member++) {
        let candidate = members[member];
        let power = (at - centres[candidate]).antinorm() * (at - centres[candidate]).antinorm() - radii[candidate] * radii[candidate];
        if (power < least) {
            least = power;
            bead = candidate;
        }
    }
    let inside_box = abs(mv.x & at) < half_width && (mv.y & at) > 0.0 && (mv.y & at) < lid_height;
    if (bead == n_beads || !inside_box) {
        return Sample(vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let offset = at - centres[bead];
    // The stress frozen into the bead's rim when it was made: the radial stress less the hoop stress grows toward the
    // rim as a power of the distance from the centre, turned twice along the outward direction.
    let from_centre = offset.antinorm();
    let outward = offset / max(from_centre, 1e-6);
    let outward_turn = outward * reference;
    let rim = edge_stress * pow(from_centre / radii[bead], edge_power) * outward_turn * outward_turn;
    // The birefringence frozen into the sheet the bead was cut from, as the stress that would match it.
    var deviator = (rim + frozen[bead]).cast(Turned);
    // Each contact's spread, the traction it carries along each direction away from it, turned twice.
    for (var index = bead * n_strongest; index < (bead + 1u) * n_strongest; index++) {
        let toward = offset - contacts[index];
        let distance = toward.antinorm();
        let radial = toward / distance;
        let turn = radial * reference;
        deviator += -2.0 / pi * (forces[index] & radial) / distance * turn * turn;
    }
    // The bead's material passes a share of the light, slightly tinted, whichever way the polarizers stand.
    let passed = vec3<f32>(tint[0], tint[1], tint[2]);
    let crossed = chart_colour(deviator.norm());
    return Sample(passed * crossed, passed * (vec3<f32>(1.0) - crossed));
}
'''


@cache
def pile_shader(middle: tuple[float, float], half_height: float, left: float, bottom: float,
                samples_per_side: int) -> Shader:
    """The pile's light over a square window of `half_height` about `middle`, its cells counted from the window's
    `left` and `bottom` edges, `samples_per_side` samples to a pixel's side."""
    return Shader(
        sampled(samples_per_side) + pile_source,
        core.ga,
        dict(Planar=core.Planar, Cut=core.Cut, Turned=Turned),
        dict(axes=stack((real.x.dual(), real.y.dual())), middle=real.x.dual() * middle[0] + real.y.dual() * middle[1],
             half_height=half_height, left=left, bottom=bottom, reference=real.x.dual(), pi=np.pi,
             ),
    )


def cells(places: np.ndarray, radii: np.ndarray, left: float, bottom: float, cell_size: float,
          n_cells: int) -> tuple[np.ndarray, np.ndarray]:
    """Each cell of a grid `n_cells` square lists the beads at `places` (`[n_beads, 2]` readings) of `radii` whose
    bounding squares reach it: where each cell's members start (`[n_cells**2 + 1]`) and the members, cell by cell."""
    low = np.clip(((places - radii[:, None]) - [left, bottom]) // cell_size, 0, n_cells - 1).astype(int)
    high = np.clip(((places + radii[:, None]) - [left, bottom]) // cell_size, 0, n_cells - 1).astype(int)
    owners, cells_of = [], []
    for column_offset in range(2):
        for row_offset in range(2):
            column, row = low[:, 0] + column_offset, low[:, 1] + row_offset
            reaches = (column <= high[:, 0]) & (row <= high[:, 1])
            owners.append(np.flatnonzero(reaches))
            cells_of.append((row * n_cells + column)[reaches])
    owners, cells_of = np.concatenate(owners), np.concatenate(cells_of)
    order = np.argsort(cells_of, kind="stable")
    starts = np.searchsorted(cells_of[order], np.arange(n_cells**2 + 1))
    return starts.astype(np.uint32), owners[order].astype(np.uint32)


def pile_light(centres: core.Planar, radii: np.ndarray, contacts: core.Planar, forces: core.Cut,
               chart: np.ndarray, chart_step: float, edge_stress: float, edge_power: float, frozen: core.Scalar,
               tint: np.ndarray, half_width: float, lid_height: float, view: Camera,
               samples_per_side: int) -> tuple[np.ndarray, np.ndarray]:
    """The linear light (`[rows, columns, 3]` each, light passing whole reading as one) of beads about `centres`
    (`[n_beads] Planar-`) of `radii`, pressed by `forces` per mm of thickness (`[n_beads, n_strongest] Cut+`) at their
    rim points `contacts` (`[n_beads, n_strongest] Planar-`, from each centre), with `edge_stress` frozen into their rims
    growing as the `edge_power` of the distance from the centre, birefringence `frozen` into each (`[n_beads] Even+`,
    as the stress deviator that would match it), passing the share `tint` (`[3]`) of the light, in a box of
    `half_width` from its floor to its lid at `lid_height`, between
    crossed and between parallel circular polarizers; `chart` holds the crossed light of stress differences
    `chart_step` apart (`[n_chart, 3]`)."""
    left, right, bottom, top = view.extent
    reach = 2 * float(radii.max())
    n_cells = max(1, int((right - left) // reach))
    cell_size = (right - left) / n_cells
    places = (stack((real.x, real.y))[:, None] & centres).to_array().T          # [n_beads, 2]
    starts, members = cells(places, radii, left, bottom, cell_size, n_cells)
    n_beads, n_strongest = contacts.shape
    shader = pile_shader(tuple(view.middle), float(view.half[1]), left, bottom, samples_per_side)
    image = shader(view.shape, n_beads=n_beads, n_strongest=n_strongest, n_cells=n_cells, cell_size=cell_size,
                   chart_step=chart_step, half_width=half_width, lid_height=lid_height, edge_stress=edge_stress,
                   edge_power=edge_power,
                   tint=np.asarray(tint, dtype=np.float32), frozen=frozen, centres=centres,
                   radii=radii.astype(np.float32),
                   contacts=contacts.reshape(-1), forces=forces.reshape(-1), cell_starts=starts, members=members,
                   chart=chart.astype(np.float32))["image"]
    return image["crossed"], image["parallel"]
