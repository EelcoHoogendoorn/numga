"""This module runs single-nucleus fine-structure sweeps, diatomic separation energy sweeps, and live bivector-RGB animations for three-dimensional relativistic electrons in real geometric algebra.

Running this module computes single-nucleus `1s_{1/2}`, `2p_{1/2}`, `2s_{1/2}`, and `2p_{3/2}` shells (including spin-orbit splitting and finite-nuclear-size shifts), traces diatomic molecular orbital energies across internuclear separations, checks phase-rotor evolution against staggered leapfrog integration, and writes a 2x2 orbital gallery, a `2p` closeup as a volume beside the surface of its density, and a three-panel verification chart to `plots/`. Passing `--cinema` runs the high-resolution GPU configuration writing native H.264 MP4 movies alongside GIF animations.
"""

from __future__ import annotations

from collections.abc import Iterator
import sys
from typing import NamedTuple

import numpy as np

from examples.standard_model.molecular_orbitals import core
from numga import stack
from numga.topology import Cubical

mv = core.mv

# Shared animation cadence (40 ms / 25 fps, forward-only).
frame_duration_ms = 40
n_animation_colours = 256

# Unified physical parameters placing 1s and 2p relativistic shells cleanly inside the mass gap.
electron_mass = 1.6
single_nuclear_charge = 0.78
diatomic_nuclear_charge = 0.62
nuclear_radius = 0.55
sweep_nuclear_radius = 1.15
render_separation = 4.2
box_length = 24.0
single_box_length = 24.0
# Transverse right-ideal angle separating xt, yt, sa phases cleanly across full RGB hues.
ideal_display_angle = np.pi / 8.0

# Sweep configurations for the three-panel verification chart.
local_nuclear_radii = np.array([0.85, 1.05, 1.25, 1.45])                      # [4]
cinema_nuclear_radii = np.array([0.85, 1.00, 1.15, 1.30, 1.45])               # [5]
local_separations = np.array([1.6, 2.4, 3.2, 4.0, 4.8, 5.6, 6.4, 7.2])        # [8]
cinema_separations = np.array([1.6, 2.2, 2.8, 3.4, 4.0, 4.6, 5.2, 5.8, 6.4, 7.2])   # [10]

# Grid and frame budgets for local CPU vs Colab GPU cinema runs.
n_local_grid, n_cinema_grid = 13, 25
n_local_sweep, n_cinema_sweep = 13, 19
n_local_frames, n_cinema_frames = 36, 100


class OrbitalShell(NamedTuple):
    """This record stores a classified relativistic molecular shell with its energy, modes, peak `|J_x|`, and top circulating state."""

    energy: core.Scalar
    modes: core.Electron
    j_max: core.Scalar
    top_mode: core.Electron


class DiatomicSolution(NamedTuple):
    """This record stores solved diatomic molecular shells and the periodic cubical torus setup at one internuclear separation."""

    cubical: Cubical
    lengths: tuple[float, float, float]
    nuclei: core.Position
    potential: core.SpacetimeVector
    max_residual: core.Scalar
    sigma_1s_g: OrbitalShell
    sigma_1s_u: OrbitalShell
    pi_2p_u12: OrbitalShell
    pi_2p_u32: OrbitalShell
    sigma_2_g: OrbitalShell
    sigma_3_g: OrbitalShell
    sigma_2p_g: OrbitalShell
    pi_2p_g12: OrbitalShell
    pi_2p_g32: OrbitalShell


def make_torus(n_grid: int, length: float) -> tuple[Cubical, tuple[float, float, float]]:
    """A periodic three-dimensional `Cubical` torus of shape `(n_grid, n_grid, n_grid)` spans box side lengths `(length, length, length)`."""
    return Cubical.torus((n_grid, n_grid, n_grid)), (length, length, length)


def seed_modulation(
    cubical: Cubical,
    lengths: tuple[float, float, float],
    n_pairs: int,
    seed: int,
) -> np.ndarray:
    """Low-order spatial harmonics modulated by deterministic random electron weights and symmetry-breaking noise (`[n_pairs, V, 4]`) seed the solver on `cubical`."""
    return np.asarray(core.seed_modulation(cubical, lengths, n_pairs, seed))


# --- math -----------------------------------------------------------------------------
def classify_shells(
    energies: core.Scalar,
    modes: core.Electron,
    cubical: Cubical,
    lengths: tuple[float, float, float],
) -> list[OrbitalShell]:
    """Diagonalizing `J_x` inside each four-real-dimensional Kramers shell classifies one parity sector."""
    shells = []
    for index in range(0, modes.shape[0], 4):
        subspace = modes[index:index + 4]                                     # [4] Electron+[V]
        j_values, j_modes = core.diagonalize_axial_subspace(subspace, cubical, lengths)   # [4] Scalar+, [4] Electron+[V]
        shells.append(OrbitalShell(
            energy=energies[index],
            modes=subspace,
            j_max=j_values.abs().max(),
            top_mode=j_modes[-1],
        ))
    return shells


def single_nucleus_shells(
    nuclear_radii: np.ndarray,
    n_grid: int,
    length: float,
    mass: float,
    charge: float,
    max_iter: int,
    tol: float,
) -> tuple[core.Scalar, core.Scalar, core.Scalar, core.Scalar]:
    """A single-nucleus radius sweep computes relativistic `1s_{1/2}`, `2p_{1/2}`, `2s_{1/2}`, and `2p_{3/2}` bound shell energies (`[...] Scalar+` each)."""
    cubical, lengths = make_torus(n_grid, length)
    nuclei = mv(core.SpatialVector, [[0, 0, 0]]).dual()                       # [1] Position-
    charges = np.array([charge])                                              # [1]

    n_even, n_odd = 8, 12
    e_1s, e_2p12, e_2s12, e_2p32 = [], [], [], []
    for radius in nuclear_radii:
        potential = core.nuclear_potential(nuclei, charges, float(radius), cubical, lengths)   # SpacetimeVector+[V]
        # Matching total block size `n_block = 16` across both parity sectors reuses one compiled XLA graph.
        even_energies, _, _ = core.solve_bound_modes(
            nuclei, mass, potential, cubical, lengths, +1.0, n_even, 8, max_iter, tol, 7,
        )
        odd_energies, _, _ = core.solve_bound_modes(
            nuclei, mass, potential, cubical, lengths, -1.0, n_odd, 4, max_iter, tol, 13,
        )
        e_1s.append(even_energies[0])
        e_2s12.append(even_energies[4])
        e_2p12.append(odd_energies[0])
        e_2p32.append(odd_energies[4])
    return stack(e_1s), stack(e_2p12), stack(e_2s12), stack(e_2p32)


def solve_diatomic_orbitals(
    separation: float,
    n_grid: int,
    length: float,
    mass: float,
    charge: float,
    radius: float,
    max_iter: int,
    tol: float,
) -> DiatomicSolution:
    """The diatomic solver computes gerade and ungerade molecular orbitals around two positive nuclei at `x = +-separation / 2` and classifies `1s sigma_g`, `1s sigma_u*`, `2p pi_{u,1/2}`, `2p pi_{u,3/2}`, adiabatic `2 sigma_g` and `3 sigma_g`, `2p sigma_g`, `2p pi_{g,1/2}*`, and `2p pi_{g,3/2}*` by spatial parity, `|J_x|`, and spatial aspect ratio."""
    cubical, lengths = make_torus(n_grid, length)
    positions = core.site_positions(cubical, lengths)                         # Position-[V]
    nuclei = mv(core.SpatialVector, [[-0.5 * separation, 0.0, 0.0], [0.5 * separation, 0.0, 0.0]]).dual()   # [2] Position-
    charges = np.array([charge, charge])                                      # [2]
    potential = core.nuclear_potential(nuclei, charges, radius, cubical, lengths)   # SpacetimeVector+[V]

    n_even, n_odd = 20, 12
    even_energies, even_modes, even_residuals = core.solve_bound_modes(
        nuclei, mass, potential, cubical, lengths, +1.0, n_even, 6, max_iter, tol, 7,
    )
    odd_energies, odd_modes, odd_residuals = core.solve_bound_modes(
        nuclei, mass, potential, cubical, lengths, -1.0, n_odd, 4, max_iter, tol, 13,
    )

    even_shells = classify_shells(even_energies, even_modes, cubical, lengths)
    odd_shells = classify_shells(odd_energies, odd_modes, cubical, lengths)

    # Gerade shells: 0 is 1s sigma_g; the |J_x|=3/2 shell is 2p pi_{g,3/2}*; nearest |J_x|=1/2 is 2p pi_{g,1/2}*.
    shell_1s_g = even_shells[0]
    pi_g32_index = 1 + int(stack([shell.j_max for shell in even_shells[1:]]).argmax())
    shell_2p_pi_g32 = even_shells[pi_g32_index]
    remaining_even = [even_shells[i] for i in range(1, len(even_shells)) if i != pi_g32_index]
    pi_g12_pos = int(stack([(shell.energy - shell_2p_pi_g32.energy).abs() for shell in remaining_even]).argmin())
    shell_2p_pi_g12 = remaining_even[pi_g12_pos]
    sigma_candidates = [remaining_even[i] for i in range(len(remaining_even)) if i != pi_g12_pos]

    # Track the two same-symmetry |J_x|=1/2 gerade branches in adiabatic energy order (2 sigma_g < 3 sigma_g)
    # so separation sweeps follow the true avoided crossing, while selecting axial 2p sigma_g by aspect ratio.
    shell_2sig_g, shell_3sig_g = sigma_candidates[0], sigma_candidates[1]
    x_squared = (mv.x & positions).squared()                                  # Scalar+[V]
    yz_squared = (mv.y & positions).squared() + (mv.z & positions).squared()  # Scalar+[V]
    candidate_modes = stack([shell.top_mode for shell in sigma_candidates])   # [2] Electron+[V]
    densities = (core.electron_duality(candidate_modes) & candidate_modes).select[0]   # [2] Scalar+[V]
    aspect_ratios = (
        (densities * x_squared).sites.sum()
        / (densities * yz_squared).sites.sum().clip(1e-6, None)
    )                                                                         # [2] Scalar+
    shell_2p_sig_g = sigma_candidates[int(aspect_ratios.argmax())]

    # Ungerade shells: 0 is 1s sigma_u*; the |J_x|=3/2 shell is 2p pi_{u,3/2}; remaining |J_x|=1/2 is 2p pi_{u,1/2}.
    shell_1s_u = odd_shells[0]
    pi_u32_index = 1 + int(stack([shell.j_max for shell in odd_shells[1:]]).argmax())
    shell_2p_pi_u32 = odd_shells[pi_u32_index]
    shell_2p_pi_u12 = [odd_shells[i] for i in range(1, len(odd_shells)) if i != pi_u32_index][0]

    return DiatomicSolution(
        cubical=cubical,
        lengths=lengths,
        nuclei=nuclei,
        potential=potential,
        max_residual=stack((even_residuals.max(), odd_residuals.max())).max(),
        sigma_1s_g=shell_1s_g,
        sigma_1s_u=shell_1s_u,
        pi_2p_u12=shell_2p_pi_u12,
        pi_2p_u32=shell_2p_pi_u32,
        sigma_2_g=shell_2sig_g,
        sigma_3_g=shell_3sig_g,
        sigma_2p_g=shell_2p_sig_g,
        pi_2p_g12=shell_2p_pi_g12,
        pi_2p_g32=shell_2p_pi_g32,
    )


def separation_energy_sweep(
    separations: np.ndarray,
    n_grid: int,
    length: float,
    mass: float,
    charge: float,
    radius: float,
    max_iter: int,
    tol: float,
) -> tuple[core.Scalar, core.Scalar, core.Scalar, core.Scalar, core.Scalar, core.Scalar, core.Scalar]:
    """The separation sweep computes diatomic molecular orbital energies across internuclear distances for `1s sigma_g`, `1s sigma_u*`, `2p pi_{u,1/2}`, `2p pi_{u,3/2}`, adiabatic `2 sigma_g`, adiabatic `3 sigma_g`, and `2p pi_{g,3/2}*` (`[...] Scalar+` each)."""
    branches = tuple([] for _ in range(7))
    for separation in separations:
        solution = solve_diatomic_orbitals(float(separation), n_grid, length, mass, charge, radius, max_iter, tol)
        values = (
            solution.sigma_1s_g.energy,
            solution.sigma_1s_u.energy,
            solution.pi_2p_u12.energy,
            solution.pi_2p_u32.energy,
            solution.sigma_2_g.energy,
            solution.sigma_3_g.energy,
            solution.pi_2p_g32.energy,
        )
        for branch, value in zip(branches, values):
            branch.append(value)
    return tuple(stack(branch) for branch in branches)


def leapfrog_verification(
    mode: core.Electron,
    energy: core.Scalar,
    mass: float,
    potential: core.SpacetimeVector,
    cubical: Cubical,
    lengths: tuple[float, float, float],
    n_cycles: float,
    n_samples: int,
    substeps_per_sample: int,
) -> tuple[np.ndarray, core.Scalar, core.Scalar]:
    """Fourth-order Yoshida Strang-split staggered leapfrog integration of the generator is compared against the charge-plane rotor `(-charge_plane * (energy * time)).exp() * mode`, recording cycle positions (`[n_samples]`), L2 state errors (`[n_samples] Scalar+`), and norm drifts (`[n_samples] Scalar+`)."""
    period = (2.0 * np.pi) / energy                                           # [] Scalar+
    total_time = period * n_cycles                                            # [] Scalar+
    dt_sample = total_time / (n_samples - 1)                                  # [] Scalar+
    dt_step = dt_sample / substeps_per_sample                                 # [] Scalar+

    cycles = np.linspace(0.0, n_cycles, n_samples)                            # [n_samples]
    times = dt_sample * np.arange(n_samples)                                  # [n_samples] Scalar+
    states = stack(list(core.leapfrog_evolution(
        mode, mass, potential, cubical, lengths, dt_step, substeps_per_sample, n_samples,
    )))                                                                       # [n_samples] Electron+[V]
    phase_rotors = (-core.charge_plane * (energy * times)).exp()              # [n_samples] Even+
    exact = phase_rotors * mode                                               # [n_samples] Electron+[V]
    difference = states - exact                                               # [n_samples] Electron+[V]
    errors = core.inner_product(difference, difference).square_root()         # [n_samples] Scalar+
    norm_drifts = (core.inner_product(states, states) - 1.0).abs()            # [n_samples] Scalar+
    return cycles, errors, norm_drifts


def single_mode_sequence(
    mode: core.Electron,
    energy: core.Scalar,
    times: core.Scalar,
    ideal_angle: float,
) -> Iterator[core.Electron]:
    """Each yielded state (`Electron+[V]`) rotates `mode * ideal_rotor` in the charge plane by `(-charge_plane * (energy * time)).exp()` at one sample of `times`."""
    ideal_rotor = (mv.yz * ideal_angle).exp()                                 # [] Even+
    displayed_mode = mode * ideal_rotor                                       # Electron+[V]
    for index in range(times.shape[0]):
        phase_rotor = (-core.charge_plane * (energy * times[index])).exp()    # [] Even+
        yield phase_rotor * displayed_mode


def cloverleaf_sequence(
    pi_12_modes: core.Electron,
    e_12: core.Scalar,
    pi_32_modes: core.Electron,
    e_32: core.Scalar,
    cubical: Cubical,
    lengths: tuple[float, float, float],
    times: core.Scalar,
    ideal_angle: float,
) -> Iterator[core.Electron]:
    """Each yielded state (`Electron+[V]`) advances a spin-aligned four-lobe `2p pi_g*` cloverleaf with its fine-structure levels turning in `charge_plane` at `e_32` and `e_12`."""
    mode_32, mode_12 = core.cloverleaf_superposition(pi_12_modes, pi_32_modes, cubical, lengths)
    ideal_rotor = (mv.yz * ideal_angle).exp()                                 # [] Even+
    displayed_32 = mode_32 * ideal_rotor                                      # Electron+[V]
    displayed_12 = mode_12 * ideal_rotor                                      # Electron+[V]
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    for index in range(times.shape[0]):
        rotor_32 = (-core.charge_plane * (e_32 * times[index])).exp()         # [] Even+
        rotor_12 = (-core.charge_plane * (e_12 * times[index])).exp()         # [] Even+
        yield (rotor_32 * displayed_32 + rotor_12 * displayed_12) * inv_sqrt2


# --- plumbing -------------------------------------------------------------------------
def save_spectrum_chart(cinema: bool, solution: DiatomicSolution) -> None:
    """This helper computes the single-nucleus fine-structure sweep, adiabatic diatomic separation sweep, and staggered leapfrog check, verifies the ordering checks, and writes `molecular_orbitals_spectrum.png` to `plots/`."""
    from examples.standard_model.molecular_orbitals import render
    from examples.util.animation import save_figure

    n_sweep = n_cinema_sweep if cinema else n_local_sweep
    max_iter = 65 if cinema else 45
    tol = 1e-8 if cinema else 1e-6
    radii = cinema_nuclear_radii if cinema else local_nuclear_radii           # [...]
    separations = cinema_separations if cinema else local_separations         # [...]
    single_1s, single_2p12, single_2s12, single_2p32 = single_nucleus_shells(
        radii, n_sweep, single_box_length, electron_mass, single_nuclear_charge, max_iter, tol,
    )
    mol_1sg, mol_1su, mol_piu12, mol_piu32, mol_2sigg, mol_3sigg, mol_pig = separation_energy_sweep(
        separations, n_sweep, box_length, electron_mass, diatomic_nuclear_charge, sweep_nuclear_radius, max_iter, tol,
    )
    leap_cycles, leap_errors, leap_norms = leapfrog_verification(
        solution.pi_2p_u32.top_mode, solution.pi_2p_u32.energy,
        electron_mass, solution.potential, solution.cubical, solution.lengths, 1.0, 25, 24 if cinema else 16,
    )
    figure = render.spectrum_figure(
        electron_mass, radii, single_2p12, single_2s12, single_2p32,
        separations, mol_1sg, mol_1su, mol_piu12, mol_piu32, mol_2sigg, mol_3sigg, mol_pig,
        render_separation, leap_cycles, leap_errors, leap_norms,
    )
    save_figure(figure, "molecular_orbitals_spectrum")

    # checks
    assert solution.max_residual < 1e-5
    assert (single_1s < single_2p12).all()
    assert (single_2p32 > single_2p12).all()
    assert (single_2s12 > single_2p12).all()
    assert (single_2p32 < electron_mass).all()
    assert (mol_1sg < mol_1su).all()
    assert (mol_piu12 < mol_piu32).all()
    assert (mol_piu32 < mol_pig).all()
    assert (mol_2sigg < mol_3sigg).all()
    assert leap_errors.max() < 1e-5
    assert leap_norms.max() < 1e-6


def run_all(cinema: bool) -> None:
    """This runner executes the single-nucleus fine-structure sweep, diatomic orbital energy sweep, staggered leapfrog check, 2x2 molecular-orbital gallery, and `2p` closeup, saving all animations and charts to `plots/`."""
    from examples.standard_model.molecular_orbitals import render
    from examples.util.animation import save_animation

    n_grid = n_cinema_grid if cinema else n_local_grid
    n_frames = n_cinema_frames if cinema else n_local_frames
    max_iter = 65 if cinema else 45
    tol = 1e-8 if cinema else 1e-6

    solution = solve_diatomic_orbitals(
        render_separation, n_grid, box_length, electron_mass, diatomic_nuclear_charge,
        nuclear_radius, max_iter, tol,
    )
    cubical = solution.cubical
    lengths = solution.lengths
    nuclei = solution.nuclei                                                  # [2] Position-
    rgb_planes = core.rgb_phase_planes                                        # [3] Bivector+

    # Construct exact real-time trajectories over two full relativistic cycles of 2p pi_u.
    t_span = (4.0 * np.pi) / solution.pi_2p_u32.energy                        # [] Scalar+
    times = t_span * np.linspace(0.0, 1.0, n_frames, endpoint=False)          # [n_frames] Scalar+
    sample_times = t_span * np.linspace(0.0, 1.0, 8, endpoint=False)          # [8] Scalar+

    def gallery_sequences(time_samples: core.Scalar) -> tuple[Iterator[core.Electron], ...]:
        return (
            single_mode_sequence(solution.sigma_1s_g.top_mode, solution.sigma_1s_g.energy, time_samples, ideal_display_angle),
            single_mode_sequence(solution.sigma_2p_g.top_mode, solution.sigma_2p_g.energy, time_samples, ideal_display_angle),
            single_mode_sequence(solution.pi_2p_u32.top_mode, solution.pi_2p_u32.energy, time_samples, ideal_display_angle),
            cloverleaf_sequence(
                solution.pi_2p_g12.modes, solution.pi_2p_g12.energy,
                solution.pi_2p_g32.modes, solution.pi_2p_g32.energy,
                cubical, lengths, time_samples, ideal_display_angle,
            ),
        )

    gallery_gif_panel = render.cinema_gallery_gif_panel if cinema else render.local_gallery_panel
    save_animation(
        render.animate_gallery(
            gallery_sequences(times), gallery_sequences(sample_times), rgb_planes, cubical, lengths, nuclei,
            n_frames, panel_size=gallery_gif_panel, surface_mode=False,
        ),
        "molecular_orbitals_2p_gallery", duration_ms=frame_duration_ms, colors=n_animation_colours,
    )
    if cinema:
        mp4_width = 2 * render.cinema_gallery_mp4_panel[0] + render.panel_gap
        mp4_height = 2 * render.cinema_gallery_mp4_panel[1] + render.panel_gap
        render.save_mp4(
            render.animate_gallery(
                gallery_sequences(times), gallery_sequences(sample_times), rgb_planes, cubical, lengths, nuclei,
                n_frames, panel_size=render.cinema_gallery_mp4_panel, surface_mode=False,
            ),
            "molecular_orbitals_2p_gallery", mp4_width, mp4_height, fps=25, crf=16,
        )

    # Render the circulating 2p pi_g* twin rings as a volume beside the surface of their density.
    closeup_energy = solution.pi_2p_g32.energy                                # [] Scalar+
    closeup_span = (4.0 * np.pi) / closeup_energy                             # [] Scalar+
    closeup_times = closeup_span * np.linspace(0.0, 1.0, n_frames, endpoint=False)   # [n_frames] Scalar+
    closeup_samples = closeup_span * np.linspace(0.0, 1.0, 8, endpoint=False)        # [8] Scalar+

    def closeup_sequence(time_samples: core.Scalar) -> Iterator[core.Electron]:
        return single_mode_sequence(solution.pi_2p_g32.top_mode, closeup_energy, time_samples, ideal_display_angle)

    closeup_gif_panel = render.cinema_closeup_gif_panel if cinema else render.local_closeup_panel
    save_animation(
        render.animate_closeup(
            closeup_sequence(closeup_times), closeup_sequence(closeup_samples), rgb_planes, cubical, lengths, nuclei,
            n_frames, panel_size=closeup_gif_panel,
        ),
        "molecular_orbitals_2p_closeup", duration_ms=frame_duration_ms, colors=n_animation_colours,
    )
    if cinema:
        mp4_width = 2 * render.cinema_closeup_mp4_panel[0] + render.panel_gap
        mp4_height = render.cinema_closeup_mp4_panel[1]
        render.save_mp4(
            render.animate_closeup(
                closeup_sequence(closeup_times), closeup_sequence(closeup_samples), rgb_planes, cubical, lengths, nuclei,
                n_frames, panel_size=render.cinema_closeup_mp4_panel,
            ),
            "molecular_orbitals_2p_closeup", mp4_width, mp4_height, fps=25, crf=16,
        )

    save_spectrum_chart(cinema, solution)


def main() -> None:
    """This entry point runs the relativistic molecular-orbital scenarios locally or in `--cinema` GPU mode."""
    run_all(cinema="--cinema" in sys.argv[1:])


if __name__ == "__main__":
    main()
