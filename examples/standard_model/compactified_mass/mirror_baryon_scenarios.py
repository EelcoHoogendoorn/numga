"""A quark bound by a winding of the mass direction has the same energy levels in the
mirror image of that winding. The chiral readings of the same states reverse sign.

The calculation holds the length of the mass vector fixed and varies the radius of
the winding. At each radius it solves for the states nearest zero in a baryon, its
mirror image and a field with the same radial profile and no winding. The ordinary
energy measures phase in `sa`. The chiral reading also accounts for the handedness
of the states.

The command `python -m examples.standard_model.compactified_mass.mirror_baryon_scenarios`
draws the spectra and bound states. With `NUMGA_STATES` set it also saves the states,
so the `pictures` argument can redraw the figures from the same calculation.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

from examples.standard_model.compactified_mass import core, scenarios
from examples.util import solvers, staggered
from numga import concatenate, stack
from numga.chains import ChainMap, MultiChain
from numga.topology import Cubical

# Twenty-one Skyrmion radii spanning the full `scenarios.flow_radii` range (`M R` in `[0.56, 2.96]`).
radii = scenarios.flow_radii[::2]                                             # [n_radii]
n_radii = len(radii)
mr_values = scenarios.fermion_mass * radii                                    # [n_radii]

# Crossing doublet size (`16` real states) and LOBPCG target/seed counts for `B = +-1`.
n_crossing = core.n_copies
n_target = 2 * core.n_copies
n_seeds = 3 * core.n_copies
n_fresh = core.n_copies // 2

# Complete achiral lowest band for the `B = 0` lump (`8` cell kinds * `16` states = `128` signed states).
# Seeding `n_lump_target = 64` states in the `+1` half of `split` spans all `128` signed states via `(u, H u)`.
n_lump_band = 8 * core.n_copies
n_lump_target = 4 * core.n_copies
n_lump_seeds = n_lump_target + n_fresh

max_iter = 80
solve_tol = 5e-4

# Side-by-side 3D volumetric panel width in pixels and animation palette cap.
mode_panel_px = 260
n_animation_colours = 240


class BaryonSweep(NamedTuple):
    """Solved crossing-doublet ordinary energies, chiral energies, handedness eigenvalues,
    baryon windings, and states across `radii` for a topological baryon charge (`B = +1` or `-1`)."""

    baryon: int
    windings: core.Scalar
    crossing_ordinary: core.Scalar
    crossing_chiral: core.Scalar
    crossing_handedness: core.Scalar
    crossing_states: list[MultiChain]


class LumpSweep(NamedTuple):
    """Solved `128`-state lowest band ordinary energies, chiral energies, and baryon windings across
    `radii` for the non-winding `B = 0` lump."""

    windings: core.Scalar
    ordinary: core.Scalar
    chiral: core.Scalar


# --- plumbing -------------------------------------------------------------------------
def warm_seeds(
    states: MultiChain,
    energies: core.Scalar,
    fresh: MultiChain,
    n_seed_block: int,
    n_fresh_seeds: int,
) -> MultiChain:
    """A fixed-size seed block (`[n_seed_block] MultiChain`) pairing the lowest-`|E|` states from a
    previous radius with `n_fresh_seeds` fresh random seeds so newly descending levels stay in span."""
    n_keep = min(int(energies.shape[0]), n_seed_block - n_fresh_seeds)
    nearest = energies.abs().argsort()[:n_keep]
    kept = states.map(lambda chain: chain[nearest])
    added = fresh.map(lambda chain: chain[: n_seed_block - n_keep])
    return MultiChain(*(concatenate((left, right), axis=0) for left, right in zip(kept, added)))


def warm_resting_seeds(
    states: MultiChain,
    energies: core.Scalar,
    split: ChainMap,
    fresh: MultiChain,
    n_seed_block: int,
    n_fresh_seeds: int,
) -> MultiChain:
    """A fixed-size seed block (`[n_seed_block] MultiChain`) in the `+1` half of `split`, taking
    the resting halves of the lowest positive-energy states beside `n_fresh_seeds` fresh resting seeds."""
    positive = np.flatnonzero(energies > 0.0)
    n_keep = min(len(positive), n_seed_block - n_fresh_seeds)
    chosen = positive[energies[positive].argsort()[:n_keep]]
    selected = states.map(lambda chain: chain[chosen])
    extra = fresh.map(lambda chain: chain[: n_seed_block - n_keep])
    kept = 0.5 * (selected + split(selected))
    added = 0.5 * (extra + split(extra))
    return MultiChain(*(concatenate((left, right), axis=0) for left, right in zip(kept, added)))


def crossing_size(sizes: np.ndarray, chiral_curve: core.Scalar) -> float:
    """The Skyrmion size `M R` at which the crossing doublet's mean chiral energy (`[n_radii] Scalar+`)
    passes through zero by linear interpolation across the sign change."""
    values = np.asarray(chiral_curve.to_array(), dtype=np.float64).ravel()    # [n_radii]
    changes = np.flatnonzero(np.sign(values[:-1]) != np.sign(values[1:]))
    if not len(changes):
        raise ValueError("The sampled radii do not bracket a chiral sign change")
    index = int(changes[0])
    low, high = values[index], values[index + 1]
    return float(sizes[index] - low * (sizes[index + 1] - sizes[index]) / (high - low))


# --- math -----------------------------------------------------------------------------
def handedness_spectrum(states: MultiChain, cubical: Cubical) -> core.Scalar:
    """The eigenvalues of `core.handedness` on the span of orthonormal `states` (`[n_states] MultiChain`)
    brought to the vertices of `cubical` (`[n_states] Scalar+`, ascending)."""
    at_vertices = staggered.colocated(states, cubical, core.space_axes, core.mv.t)   # [n_states] Fermion+[V]
    overlaps = solvers.inner_gram(at_vertices, core.handedness(at_vertices))         # [n_states, n_states] Scalar+
    values, _ = solvers.symmetric_eigh(overlaps)
    return values


def baryon_sweep(cubical: Cubical, baryon: int, sweep_radii: np.ndarray) -> BaryonSweep:
    """The two levels nearest zero for each radius give the ordinary and chiral spectra."""
    coordinates = core.cell_coordinates(cubical, scenarios.spacing)
    free = MultiChain.zeros(core.context, cubical.n_elements, core.Scalar)
    links = (core.mv.sa * np.zeros(cubical.n_elements[1])).exp()              # [E] PhaseRotor+
    seeds = scenarios.seed_block(coordinates, scenarios.box_half, n_seeds, 7)

    windings: list[core.Scalar] = []
    crossing_ordinary: list[core.Scalar] = []
    crossing_chiral: list[core.Scalar] = []
    crossing_handedness: list[core.Scalar] = []
    crossing_states: list[MultiChain] = []

    for step_index, radius in enumerate(sweep_radii):
        started = time.monotonic()
        mass_direction = MultiChain(*(
            scenarios.skyrmion_mass_field(baryon, centres, float(radius), np.pi) for centres in coordinates
        ))
        winding = core.baryon_winding(mass_direction[0], cubical).sites.sum()   # [] Scalar+
        hamiltonian = core.fermion_hamiltonian(
            cubical, scenarios.spacing, links, scenarios.fermion_mass, mass_direction, free,
        )
        energies, states, residuals = core.fermion_levels(
            hamiltonian, cubical, scenarios.spacing, scenarios.fermion_mass,
            seeds, n_target, max_iter, solve_tol, scenarios.solve_residual_bound,
        )

        # Isolate the 16 states nearest zero energy (the crossing doublet for B = +-1).
        if energies.shape[0] < n_crossing:
            raise ArithmeticError(f"Incomplete doublet at radius {radius:g}")
        nearest = np.sort(energies.abs().argsort()[:n_crossing])
        near_energies = energies[nearest]                                     # [n_crossing] Scalar+
        near_states = states.map(lambda chain: chain[nearest])
        near_chiral = core.chiral_energies(near_states, near_energies, cubical)   # [n_crossing] Scalar+
        near_handed = handedness_spectrum(near_states, cubical)               # [n_crossing] Scalar+

        windings.append(winding)
        crossing_ordinary.append(near_energies)
        crossing_chiral.append(near_chiral)
        crossing_handedness.append(near_handed)
        crossing_states.append(near_states)

        mr = scenarios.fermion_mass * float(radius)
        elapsed = time.monotonic() - started
        print(
            f"B={baryon:+d} [{step_index + 1:2d}/{len(sweep_radii)}] M R={mr:.3f} ({elapsed:.1f}s): "
            f"winding={float(winding.to_array()):+.4f}, "
            f"|E_0|/M={float(near_energies.abs().mean().to_array()) / scenarios.fermion_mass:.5f}, "
            f"E_chiral/M={float(near_chiral.mean().to_array()) / scenarios.fermion_mass:+.5f}, "
            f"|handedness|={float(near_handed.abs().mean().to_array()):.5f}, "
            f"max_res={float(residuals[nearest].max().to_array()):.2e}",
            flush=True,
        )

        if step_index + 1 < len(sweep_radii):
            needed = max(n_fresh, n_seeds - energies.shape[0])
            fresh = scenarios.seed_block(coordinates, scenarios.box_half, needed, 100 + step_index)
            seeds = warm_seeds(states, energies, fresh, n_seeds, n_fresh)

    return BaryonSweep(
        baryon=baryon,
        windings=stack(windings),
        crossing_ordinary=stack(crossing_ordinary),
        crossing_chiral=stack(crossing_chiral),
        crossing_handedness=stack(crossing_handedness),
        crossing_states=crossing_states,
    )


def lump_sweep(cubical: Cubical, sweep_radii: np.ndarray) -> LumpSweep:
    """Solves the complete `128`-state lowest band of the non-winding `B = 0` lump across
    `sweep_radii` (`[n_radii]`) by seeding the `+1` half of the bipartite split so `(u, H u)`
    recovers both opposite-energy halves and all eight complementary cell kinds together."""
    coordinates = core.cell_coordinates(cubical, scenarios.spacing)
    free = MultiChain.zeros(core.context, cubical.n_elements, core.Scalar)
    links = (core.mv.sa * np.zeros(cubical.n_elements[1])).exp()              # [E] PhaseRotor+
    split = ChainMap.parity(cubical.n_elements) * (core.mv.t * core.CellFermion * core.mv.t.inverse())
    initial = scenarios.seed_block(coordinates, scenarios.box_half, n_lump_seeds, 7)
    seeds = 0.5 * (initial + split(initial))

    windings: list[core.Scalar] = []
    ordinary: list[core.Scalar] = []
    chiral: list[core.Scalar] = []

    for step_index, radius in enumerate(sweep_radii):
        started = time.monotonic()
        mass_direction = MultiChain(*(
            scenarios.skyrmion_mass_field(0, centres, float(radius), np.pi) for centres in coordinates
        ))
        winding = core.baryon_winding(mass_direction[0], cubical).sites.sum()   # [] Scalar+
        hamiltonian = core.fermion_hamiltonian(
            cubical, scenarios.spacing, links, scenarios.fermion_mass, mass_direction, free,
        )
        energies, states, residuals = core.fermion_levels(
            hamiltonian, cubical, scenarios.spacing, scenarios.fermion_mass,
            seeds, n_lump_target, max_iter, solve_tol, scenarios.solve_residual_bound,
        )
        if energies.shape[0] < n_lump_band:
            raise ArithmeticError(f"Incomplete control band at radius {radius:g}")
        band = np.sort(energies.abs().argsort()[:n_lump_band])
        band_energies = energies[band]                                        # [n_lump_band] Scalar+
        band_states = states.map(lambda chain: chain[band])
        band_chiral = core.chiral_energies(band_states, band_energies, cubical)   # [n_lump_band] Scalar+

        windings.append(winding)
        ordinary.append(band_energies)
        chiral.append(band_chiral)

        mr = scenarios.fermion_mass * float(radius)
        elapsed = time.monotonic() - started
        print(
            f"B=+0 [{step_index + 1:2d}/{len(sweep_radii)}] M R={mr:.3f} ({elapsed:.1f}s): "
            f"winding={float(winding.to_array()):+.4f}, "
            f"|E|/M=[{float(band_energies.abs().min().to_array()) / scenarios.fermion_mass:.4f}, "
            f"{float(band_energies.abs().max().to_array()) / scenarios.fermion_mass:.4f}], "
            f"|E_chiral|/M=[{float(band_chiral.abs().min().to_array()) / scenarios.fermion_mass:.4f}, "
            f"{float(band_chiral.abs().max().to_array()) / scenarios.fermion_mass:.4f}], "
            f"max_res={float(residuals[band].max().to_array()):.2e}",
            flush=True,
        )

        if step_index + 1 < len(sweep_radii):
            fresh = scenarios.seed_block(coordinates, scenarios.box_half, n_fresh, 300 + step_index)
            seeds = warm_resting_seeds(states, energies, split, fresh, n_lump_seeds, n_fresh)

    return LumpSweep(
        windings=stack(windings),
        ordinary=stack(ordinary),
        chiral=stack(chiral),
    )


# --- plumbing -------------------------------------------------------------------------
def _save_sweeps(path: Path, plus: BaryonSweep, minus: BaryonSweep, lump: LumpSweep) -> None:
    """Stores solved sweep spectra and crossing states on the remote VM for fast redrawing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        radii=radii,
        windings_plus=np.asarray(plus.windings.to_array()),
        windings_minus=np.asarray(minus.windings.to_array()),
        windings_lump=np.asarray(lump.windings.to_array()),
        crossing_ordinary_plus=np.asarray(plus.crossing_ordinary.to_array()),
        crossing_ordinary_minus=np.asarray(minus.crossing_ordinary.to_array()),
        crossing_chiral_plus=np.asarray(plus.crossing_chiral.to_array()),
        crossing_chiral_minus=np.asarray(minus.crossing_chiral.to_array()),
        crossing_handedness_plus=np.asarray(plus.crossing_handedness.to_array()),
        crossing_handedness_minus=np.asarray(minus.crossing_handedness.to_array()),
        crossing_states_plus=np.stack([np.asarray(state.pack()) for state in plus.crossing_states]),
        crossing_states_minus=np.stack([np.asarray(state.pack()) for state in minus.crossing_states]),
        lump_ordinary=np.asarray(lump.ordinary.to_array()),
        lump_chiral=np.asarray(lump.chiral.to_array()),
    )


def _draw_all(cubical: Cubical, plus: BaryonSweep, minus: BaryonSweep, lump: LumpSweep) -> float:
    """Renders and saves both the two-panel ordinary-vs-chiral chart and the 3D crossing-mode
    animation to `PLOT_DIR`, returning the `B = +1` crossing `M R`."""
    import matplotlib.pyplot as plt

    from examples.standard_model.compactified_mass import mirror_baryon_render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    mass = scenarios.fermion_mass
    mr_cross_plus = crossing_size(mr_values, plus.crossing_chiral.mean(axis=1))
    mr_cross_minus = crossing_size(mr_values, minus.crossing_chiral.mean(axis=1))
    mr_cross = 0.5 * (mr_cross_plus + mr_cross_minus)

    chart = mirror_baryon_render.mirror_chiral_flow_figure(
        mr_values,
        plus.crossing_ordinary / mass,
        minus.crossing_ordinary / mass,
        lump.ordinary / mass,
        plus.crossing_chiral / mass,
        minus.crossing_chiral / mass,
        lump.chiral / mass,
        mr_cross,
    )
    save_figure(chart, "compactified_mass_mirror_chiral_flow")
    plt.close(chart)

    pairs_plus = [(states, plus.crossing_ordinary[index]) for index, states in enumerate(plus.crossing_states)]
    pairs_minus = [(states, minus.crossing_ordinary[index]) for index, states in enumerate(minus.crossing_states)]
    frames = mirror_baryon_render.mirror_baryon_mode_frames(
        cubical, pairs_plus, pairs_minus, mass, scenarios.box_half, mode_panel_px,
    )
    save_animation(frames, "compactified_mass_mirror_baryon_modes", SMOOTH_DURATION_MS, colors=n_animation_colours)
    return mr_cross_plus


def main() -> None:
    cubical = Cubical.torus((scenarios.n_grid, scenarios.n_grid, scenarios.n_grid))
    plus = baryon_sweep(cubical, 1, radii)
    minus = baryon_sweep(cubical, -1, radii)
    lump = lump_sweep(cubical, radii)

    if "NUMGA_STATES" in os.environ:
        _save_sweeps(Path(os.environ["NUMGA_STATES"]) / "compactified_mass_mirror_baryon.npz", plus, minus, lump)

    mr_cross_plus = _draw_all(cubical, plus, minus, lump)
    mr_cross_minus = crossing_size(mr_values, minus.crossing_chiral.mean(axis=1))

    # The smallest profiles vary over less than a grid spacing.
    mass = scenarios.fermion_mass
    resolved = radii >= scenarios.spacing                                     # [n_radii]
    ord_diff = (plus.crossing_ordinary - minus.crossing_ordinary).abs().max() / mass
    chiral_reversal = (plus.crossing_chiral + minus.crossing_chiral[:, ::-1]).abs().max() / mass
    chiral_spread_plus = (plus.crossing_chiral.max(axis=1) - plus.crossing_chiral.min(axis=1)).max() / mass
    chiral_spread_minus = (minus.crossing_chiral.max(axis=1) - minus.crossing_chiral.min(axis=1)).max() / mass
    handed_abs_all_min = min(float(plus.crossing_handedness.abs().min().to_array()),
                             float(minus.crossing_handedness.abs().min().to_array()))
    handed_abs_resolved_min = min(float(plus.crossing_handedness[resolved].abs().min().to_array()),
                                  float(minus.crossing_handedness[resolved].abs().min().to_array()))
    handed_abs_max = max(float(plus.crossing_handedness.abs().max().to_array()),
                         float(minus.crossing_handedness.abs().max().to_array()))
    lump_min_chiral = float(lump.chiral.abs().min().to_array()) / mass

    print(f"baryon_winding B=+1 (R >= spacing): [{float(plus.windings[resolved].min().to_array()):+.5f}, {float(plus.windings[resolved].max().to_array()):+.5f}], at R_max={float(plus.windings[-1].to_array()):+.5f}", flush=True)
    print(f"baryon_winding B=-1 (R >= spacing): [{float(minus.windings[resolved].min().to_array()):+.5f}, {float(minus.windings[resolved].max().to_array()):+.5f}], at R_max={float(minus.windings[-1].to_array()):+.5f}", flush=True)
    print(f"baryon_winding B= 0 max:            {float(lump.windings.abs().max().to_array()):.2e}", flush=True)
    print(f"max |E_ord(+1) - E_ord(-1)| / M:        {float(ord_diff.to_array()):.3e}", flush=True)
    print(f"max |E_chiral(+1) + E_chiral(-1)| / M:  {float(chiral_reversal.to_array()):.3e}", flush=True)
    print(f"max crossing-level chiral spread / M:   B=+1 {float(chiral_spread_plus.to_array()):.3e}, B=-1 {float(chiral_spread_minus.to_array()):.3e}", flush=True)
    print(f"crossing M R:                           B=+1 {mr_cross_plus:.4f} ({float(plus.crossing_chiral[0].mean().to_array()) / mass:+.4f} -> {float(plus.crossing_chiral[-1].mean().to_array()) / mass:+.4f}), "
          f"B=-1 {mr_cross_minus:.4f} ({float(minus.crossing_chiral[0].mean().to_array()) / mass:+.4f} -> {float(minus.crossing_chiral[-1].mean().to_array()) / mass:+.4f})", flush=True)
    print(f"|handedness| crossing doublet:          all M R [{handed_abs_all_min:.5f}, {handed_abs_max:.5f}], resolved (R >= a) [{handed_abs_resolved_min:.5f}, {handed_abs_max:.5f}]", flush=True)
    print(f"B=0 lump minimum |E_chiral| / M:        {lump_min_chiral:.4f}", flush=True)

    # checks
    # Topological winding reverses sign exactly between B = +1 and B = -1 and vanishes for the lump.
    assert (plus.windings + minus.windings).abs().max() < 1e-6
    assert lump.windings.abs().max() < 1e-6
    assert plus.windings[-1] > 0.99 and minus.windings[-1] < -0.99
    # Ordinary sa-energies coincide for B = +1 and B = -1 across all sampled sizes M R.
    assert ord_diff < 1e-5
    # Chiral energies reverse sign between B = +1 and B = -1 across every sampled size M R.
    assert chiral_reversal < 1e-4
    # All 16 states of the crossing doublet collapse to one signed chiral energy and cross zero in opposite senses.
    assert chiral_spread_plus < 1e-3 and chiral_spread_minus < 1e-3
    assert plus.crossing_chiral[0].mean() * plus.crossing_chiral[-1].mean() < 0.0
    assert minus.crossing_chiral[0].mean() * minus.crossing_chiral[-1].mean() < 0.0
    assert (plus.crossing_chiral[0].mean() * minus.crossing_chiral[0].mean()) < 0.0
    assert 1.70 < mr_cross_plus < 2.10 and abs(mr_cross_plus - mr_cross_minus) < 1e-3
    # For every lattice-resolved Skyrmion (R >= spacing), colocated handedness eigenvalues stay close to +-1.
    assert handed_abs_resolved_min > 0.97
    # Without topological winding the complete 128-state lump band stays gapped away from zero.
    assert lump_min_chiral > 0.80


def pictures() -> None:
    """Redraws the mirror-baryon chart and 3D mode animation from stored states in `NUMGA_STATES`."""
    cubical = Cubical.torus((scenarios.n_grid, scenarios.n_grid, scenarios.n_grid))
    stored = np.load(Path(os.environ["NUMGA_STATES"]) / "compactified_mass_mirror_baryon.npz")
    template = MultiChain.zeros(core.context, cubical.n_elements, core.CellFermion)
    scalar = core.context.with_dtype(np.float64).multivector.scalar

    def load_baryon(baryon: int, tag: str) -> BaryonSweep:
        states = [template.unpack(core.context.xp.asarray(frame)) for frame in stored[f"crossing_states_{tag}"]]
        return BaryonSweep(
            baryon=baryon,
            windings=scalar(stored[f"windings_{tag}"][..., None]),
            crossing_ordinary=scalar(stored[f"crossing_ordinary_{tag}"][..., None]),
            crossing_chiral=scalar(stored[f"crossing_chiral_{tag}"][..., None]),
            crossing_handedness=scalar(stored[f"crossing_handedness_{tag}"][..., None]),
            crossing_states=states,
        )

    lump = LumpSweep(
        windings=scalar(stored["windings_lump"][..., None]),
        ordinary=scalar(stored["lump_ordinary"][..., None]),
        chiral=scalar(stored["lump_chiral"][..., None]),
    )
    _draw_all(cubical, load_baryon(1, "plus"), load_baryon(-1, "minus"), lump)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["solve", "pictures"], nargs="?", default="solve")
    if parser.parse_args().scene == "pictures":
        pictures()
    else:
        main()
