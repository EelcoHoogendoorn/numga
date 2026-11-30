"""This module defines scenario parameters and entry points for an electron on two walls where its
mass changes sign, stepping pulses released on a planar cubical torus and computing the bound
fermion's energy against wall separation on a one-dimensional periodic ring."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.standard_model.domain_wall import planar
from numga import stack
from numga.chains import ChainMap, MultiChain
from numga.topology import Cubical

mv = planar.mv
smv = planar.smv

# Sites across and up the planar cubical torus, and the spacing between neighbouring vertices.
n_across, n_up, spacing = 128, 64, 1.0
# Bulk mass away from the walls and transition width across each wall, in steps.
mass, wall_width = 0.5, 1.5
# Heights of the two zero-mass walls, each halfway between two rows.
wall_heights = np.array([15.5, 47.5])
# Gaussian pulse width in steps and release rows: lower wall, mid-slab bulk, upper wall.
pulse_width = 3.0
pulse_rows = np.array([16, 32, 48])
# Leapfrog time step, total steps, frame stride, and GIF frame duration in milliseconds.
step, stride = 0.5, 2
n_steps = 100
frame_duration_ms = 40

# Sites along the one-dimensional periodic ring and wall separations in steps.
n_line = 96
distances = np.arange(6, 32, 2)                                               # [n_distances]
# Empirical electron and muon masses as shares of the tau mass.
lepton_mass_ratios = np.array([0.511 / 1776.86, 105.66 / 1776.86])


# --- plumbing -------------------------------------------------------------------------
def plane_positions(cubical: Cubical) -> planar.SpacePoint:
    """These vertex places (`SpacePoint-[V]`) lie on the two-dimensional periodic cubical torus."""
    return smv.vector(cubical.coordinates.astype(float) * spacing).dual().field()


def edge_axes(cubical: Cubical, positions: planar.SpacePoint) -> tuple[np.ndarray, np.ndarray]:
    """These boolean masks (`[E]`, `[E]`) select edges directed along `x` and `y` on `cubical`."""
    box_span = (cubical.shape[0] * spacing, cubical.shape[1] * spacing)
    return planar.edge_axes(cubical, positions, spacing, box_span)


def line_positions(cubical: Cubical) -> planar.SpacePoint:
    """These vertex places (`SpacePoint-[V]`) lie along `y` on the one-dimensional periodic ring."""
    return (smv.y.dual() * (cubical.coordinates[:, 0].astype(float) * spacing)).field()


def mass_sizes(heights: planar.SpaceScalar, wall_low: float, wall_high: float) -> planar.Scalar:
    """This wall mass profile (`Scalar+[N]`) equals `+mass` between `wall_low` and `wall_high`,
    `-mass` outside them, and zero on each wall."""
    profile = mass * ((heights - wall_low) / wall_width).tanh() * ((wall_high - heights) / wall_width).tanh()
    return planar.ctx.include_from_algebra(profile)


def walls(cubical: Cubical, positions: planar.SpacePoint) -> MultiChain:
    """This `MultiChain(Scalar+)` evaluates the wall mass at every unwrapped cell centre of `cubical`."""
    box_span = (cubical.shape[0] * spacing, cubical.shape[1] * spacing)
    centres = planar.cell_centres(cubical, positions, box_span)
    return MultiChain(*(
        mass_sizes(smv.y & centre, float(wall_heights[0]), float(wall_heights[1]))
        for centre in centres
    ))


def pulses(cubical: Cubical, positions: planar.SpacePoint, wall_chirality: ChainMap) -> MultiChain:
    """This batched initial state (`[2] MultiChain(Electron+)`) releases three round Gaussian pulses
    at rest on the lower wall, mid-slab bulk, and upper wall, placing bound chiral halves on each
    wall first and the opposite unbound halves second."""
    V, E, F = cubical.n_elements
    across = smv.x & positions                                                # SpaceScalar+[V]
    up = smv.y & positions                                                    # SpaceScalar+[V]
    middle_x = cubical.shape[0] * spacing / 2
    zero_e = mv.scalar(np.zeros((E, 1))).cast(planar.Electron).field()        # Electron+[E]
    zero_f = mv.scalar(np.zeros((F, 1))).cast(planar.Electron).field()        # Electron+[F]
    vertex_pulses = []
    for row in pulse_rows:
        gaussian = (-0.5 * (((across - middle_x) / pulse_width).squared() +
                            ((up - row * spacing) / pulse_width).squared())).exp()  # SpaceScalar+[V]
        vertex_field = planar.ctx.include_from_algebra(gaussian).cast(planar.Electron)  # Electron+[V]
        vertex_pulses.append(MultiChain(vertex_field, zero_e, zero_f))
    lower, between, upper = vertex_pulses
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    # Applying `wall_chirality` projects a vertex pulse onto the `+1` lower-wall or `-1` upper-wall chiral half.
    bound = (lower + wall_chirality(lower)) * inv_sqrt2 + between + (upper - wall_chirality(upper)) * inv_sqrt2
    unbound = (lower - wall_chirality(lower)) * inv_sqrt2 + between + (upper + wall_chirality(upper)) * inv_sqrt2
    return MultiChain(*(stack((bound[k], unbound[k])) for k in range(len(bound))))


def separated_walls(cubical: Cubical, positions: planar.SpacePoint) -> list[MultiChain]:
    """The returned list holds one-dimensional wall mass `MultiChain`s on `cubical` for each wall separation in `distances`."""
    box_span = (0.0, cubical.shape[0] * spacing)
    centres = planar.cell_centres(cubical, positions, box_span)
    heights = tuple(smv.y & centre for centre in centres)
    middle = (cubical.shape[0] - 1) * spacing / 2
    return [
        MultiChain(*(
            mass_sizes(height, float(middle - 0.5 * dist * spacing), float(middle + 0.5 * dist * spacing))
            for height in heights
        ))
        for dist in distances
    ]


# --- math -----------------------------------------------------------------------------
def bound_energies() -> planar.Scalar:
    """The lowest bound fermion energy (`[n_distances] Scalar+`) is evaluated across all wall
    separations on the one-dimensional periodic ring."""
    cubical = Cubical.torus((n_line,))
    positions = line_positions(cubical)
    return stack([
        planar.least_energies(planar.hamiltonian(cubical, wall_mass, spacing), cubical, 1)[0]
        for wall_mass in separated_walls(cubical, positions)
    ])


def released_pulses() -> tuple[Cubical, planar.SpacePoint, ChainMap, Iterator[MultiChain]]:
    """The returned tuple holds the planar cubical torus, vertex places, wall-chirality reflection,
    and stream of batched `[2] MultiChain(Electron+)` states from release."""
    cubical = Cubical.torus((n_across, n_up))
    positions = plane_positions(cubical)
    box_span = (cubical.shape[0] * spacing, cubical.shape[1] * spacing)
    wall_flip = planar.wall_flip_map(cubical, positions, spacing, box_span)
    wall_chirality = planar.wall_chirality_map(cubical, wall_flip)
    rate = planar.electron_rate(cubical, walls(cubical, positions), spacing)
    initial = pulses(cubical, positions, wall_chirality)
    return cubical, positions, wall_chirality, planar.electron_states(cubical, rate, initial, step, n_steps, stride)


def main() -> None:
    from examples.standard_model.domain_wall import planar_render
    from examples.util.animation import save_animation, save_figure

    cubical, positions, wall_chirality, states = released_pulses()
    wall_masses = walls(cubical, positions)
    drawn = []

    def recorded() -> Iterator[planar.Scalar]:
        for electron in states:
            drawn.append(planar.half_strengths(cubical, wall_chirality, electron))
            yield drawn[-1]

    save_figure(planar_render.mass_figure(cubical, positions, wall_masses[0], mass), "domain_wall_mass")
    save_animation(planar_render.halves_frames(cubical, positions, recorded()), "domain_wall_pulses", frame_duration_ms)
    energies = bound_energies()                                               # [n_distances] Scalar+
    save_figure(planar_render.distance_figure(distances * spacing, energies, lepton_mass_ratios), "domain_wall_distance")

    # checks
    # Every two additional steps between the walls divide the bound fermion energy by exp(mass * 2).
    falls = energies[1:] / energies[:-1]                                      # [n_distances - 1] Scalar+
    assert ((falls / np.exp(-mass * 2 * spacing) - 1).abs() < 0.05).all()
    # The bound halves stay concentrated on the walls' rows while the unbound halves spread away.
    up = smv.y & positions                                                    # SpaceScalar+[V]
    near_walls = ((up - pulse_rows[0] * spacing).abs() < 4 * spacing) | ((up - pulse_rows[2] * spacing).abs() < 4 * spacing)
    mask = mv.scalar(near_walls.astype(float)[:, None]).field()               # Scalar+[V]
    weights = drawn[-1].squared().sum(axis=0)                                 # [2] Scalar+[V]
    stayed = (mask * weights).sites.sum() / weights.sites.sum()               # [2] Scalar+
    assert stayed[0] > 0.55 and stayed[1] < 0.2


if __name__ == "__main__":
    main()
