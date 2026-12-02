"""Coverage tests for relativistic molecular orbitals of an electron held on the cells of a cubical torus."""

from __future__ import annotations

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest

from examples.standard_model.molecular_orbitals import core, numerical, render, scenarios
from examples.util import staggered
from numga import stack
from numga.chains import MultiChain
from numga.topology import Cubical

pytestmark = pytest.mark.memory(gb=4)

mv = core.mv


def test_duality_skew_spatial_operator_and_lattice_dispersion():
    """The duality `(t >> Electron).dual_inverse()` is unit positive definite on the four internal
    blades, the spatial operator is skew-adjoint and the Hamiltonian symmetric under it, and a
    plane wave on the vertices of an empty torus has the lattice's dispersion
    `E^2 = (2 sin(k h / 2) / h)^2 + m^2`."""
    blades = core.ctx.extensor(core.Electron, jnp.eye(4, dtype=jnp.float64))  # [4] Electron+
    assert ((core.electron_duality(blades) & blades).select[0] - 1.0).abs().max() < 1e-14

    n_grid, spacing, mass = 6, 1.5, 1.2
    cubical = Cubical.torus((n_grid, n_grid, n_grid))
    centres = scenarios.cell_centres(cubical, spacing)
    nucleus = core.smv.vector([[0.0, 0.0, 0.0]]).dual()                       # [1] Position-
    well = scenarios.nuclear_well(centres, nucleus, np.array([0.7]), 0.9)
    dirac = core.dirac_operator(cubical, spacing)
    hamiltonian = core.orbital_hamiltonian(cubical, spacing, mass, well)
    seeds = scenarios.seed_block(centres, nucleus, 3.0, 2, 3)                 # [2] MultiChain
    first, second = seeds.map(lambda chain: chain[0]), seeds.map(lambda chain: chain[1])
    duality = core.electron_duality
    assert ((duality(first) & dirac(second)) + (duality(dirac(first)) & second)).select[0].abs() < 1e-12
    assert ((duality(first) & hamiltonian(second)) - (duality(hamiltonian(first)) & second)).select[0].abs() < 1e-12

    # One wave along x on the vertices alone, at rest in its internal components.
    wavenumber = 2.0 * np.pi / (n_grid * spacing)
    profile = core.ctx.include_from_algebra(((core.smv.x & centres[0]) * wavenumber).cos())   # Scalar+[V]
    empty = MultiChain.zeros(core.ctx, cubical.n_elements, core.Electron)
    plane_wave = MultiChain((profile * (mv.scalar() + mv.ta)).retyped(core.Electron).field(), empty[1], empty[2], empty[3])
    free = core.orbital_hamiltonian(cubical, spacing, mass, 0.0 * well)
    squared = free(free(plane_wave))
    rayleigh = (duality(plane_wave) & squared).select[0] / (duality(plane_wave) & plane_wave).select[0]
    assert (rayleigh - ((2.0 * np.sin(0.5 * wavenumber * spacing) / spacing) ** 2 + mass ** 2)).abs() < 1e-12


def test_mirrors_and_rest_parity_commute_with_the_hamiltonian():
    """The mirror of the torus in each axis and the electron's own parity commute with the
    Hamiltonian of two nuclei and square to one, and the Hamiltonian keeps every block of their
    signs."""
    placed = scenarios.molecule(3.0, (7, 5, 5), 1.5)
    hamiltonian, cubical = placed.hamiltonian, placed.cubical
    electron = scenarios.seed_block(placed.centres, placed.nuclei, 3.0, 1, 3).map(lambda chain: chain[0])
    size = (core.electron_duality(electron) & electron).select[0].square_root()
    symmetries = [numerical.reflection_pullback(cubical, (axis,)) for axis in range(3)] + [core.rest_parity]
    for symmetry in symmetries:
        commutator = symmetry(hamiltonian(electron)) - hamiltonian(symmetry(electron))
        assert (core.electron_duality(commutator) & commutator).select[0].square_root() < 1e-12 * size
        twice = symmetry(symmetry(electron)) - electron
        assert (core.electron_duality(twice) & twice).select[0].square_root() < 1e-12 * size
    signs = jnp.asarray(core.block_signs[5])
    part = core.block_part(electron, cubical, signs)
    leak = core.block_part(hamiltonian(part), cubical, signs) - hamiltonian(part)
    assert (core.electron_duality(leak) & leak).select[0].square_root() < 1e-12 * size


def test_block_solve_readouts_displayed_state_and_rendering(monkeypatch, tmp_path):
    """Two nuclei bind states below the mass in every block of both parities; a level's copies are
    read, stored and read back, one of its states is picked, stepped by the leapfrog and drawn as
    a volume and as the surface of its density in native-pixel RGB arrays without saving pictures."""
    monkeypatch.setattr(scenarios, "max_iter", 25)
    monkeypatch.setattr(scenarios, "tol", 1e-4)
    placed = scenarios.molecule(3.0, (7, 5, 5), 2.0)
    gerade_energies, gerade_states, _ = scenarios.solve_levels(placed, +1.0, 1, 4, 7)
    ungerade_energies, ungerade_states, _ = scenarios.solve_levels(placed, -1.0, 1, 4, 13)
    assert (gerade_energies < scenarios.electron_mass).all() and (ungerade_energies < scenarios.electron_mass).all()

    numerical.store(tmp_path / "levels.npz", energies=gerade_energies, states=gerade_states, radii=np.arange(2.0))
    stored_energies = numerical.stored(tmp_path / "levels.npz", "energies", core.ctx, core.Scalar)
    assert stored_energies.shape == (1, 8) and numerical.stored_array(tmp_path / "levels.npz", "radii").shape == (2,)
    copies = scenarios.level_copies(numerical.stored_chain(tmp_path / "levels.npz", "states", core.ctx, core.Electron))
    momenta, orbitals, elongations = scenarios.level_readouts(placed, copies)
    assert momenta.shape == orbitals.shape == elongations.shape == (1,)

    level = copies.map(lambda chain: chain[0])                                # [n_copies] MultiChain
    cubical = placed.cubical
    shown = staggered.displayed_state(level, mv.sa, lambda electron: render.edge_readings(electron, cubical, 1), cubical, True)
    assert ((core.electron_duality(shown) & shown).select[0] - 1.0).abs() < 1e-5
    partner = core.cloverleaf_partner(shown, scenarios.level_copies(ungerade_states).map(lambda chain: chain[0]), placed.centres)
    kept = []
    states = list(scenarios.handed_back(
        scenarios.turning_states(placed, gerade_energies[0].mean(), (shown + partner) / np.sqrt(2.0), 3, 20), kept,
    ))
    assert len(kept) == 3 and ((core.electron_duality(states[-1]) & states[-1]).select[0] - 1.0).abs() < 0.1

    exposure, density_peak = render.per_mode_exposure([shown], cubical, 99.0)
    n_px = 48
    for surface_mode in (False, True):
        image = render.render_state_panel(
            shown, cubical, placed.spacing, placed.nuclei, exposure, density_peak,
            panel_size=(n_px, n_px), surface_mode=surface_mode, camera_distance=9.0, half_angle=0.44, lift=0.3,
            opacity=0.65, iso_fraction=0.25, azimuth=1.2, elevation=-0.3, nuclear_radius=0.35,
        )                                                                     # [n_px, n_px, 3]
        assert image.shape == (n_px, n_px, 3) and image.dtype == np.uint8 and image.max() > 0
    frame = next(render.animate_closeup(
        iter(states), scenarios.turned_copies(shown), cubical, placed.spacing, placed.nuclei, render.ring_frame, render.ring_lift,
        panel_size=(n_px, n_px),
    ))
    assert frame.shape == (n_px, 2 * n_px + render.panel_gap, 3)


def test_shell_names_and_charts():
    """Levels are named from their readouts, here those of the example's own molecule, and the
    charts are built from energies in every symmetry block without saving pictures."""
    gerade_momenta, gerade_orbitals, gerade_elongations, ungerade_momenta, ungerade_orbitals = (
        mv.scalar(np.array(readout)[:, None]) for readout in (
            [0.5, 0.4998, 0.4992, 0.49, 1.48], [0.034, 0.041, 0.094, 0.954, 1.156], [1.23, 2.05, 0.22, 0.95, 0.87],
            [0.5, 0.496, 1.495], [0.035, 0.976, 1.111],
        )
    )
    shells = scenarios.name_shells(gerade_momenta, gerade_orbitals, gerade_elongations, ungerade_momenta, ungerade_orbitals)
    assert shells == scenarios.MoleculeShells(0, 1, 2, 1, 3, 4, 0, 1, 2)

    blocks = np.linspace(-1e-5, 1e-5, 8)                                      # [8]
    levels = mv.scalar((np.array([1.2, 1.38, 1.39])[:, None] + blocks)[..., None])   # [3, 8] Scalar+
    sweep = stack([levels, levels + 0.01])                                    # [2, 3, 8] Scalar+
    figure = render.spread_figure(np.array([0.9, 1.35]), sweep, sweep)
    assert len(figure.axes) == 1
    plt.close(figure)
    turns = np.linspace(0.0, 1.0, 4)                                          # [4]
    figure = render.spectrum_figure(
        1.6, np.array([0.55, 0.75]), sweep[:, 2], sweep[:, 0], sweep[:, 1], np.array([3.0, 4.0]),
        *(sweep[:, 0] + shift for shift in np.arange(7) * 0.01), 4.2, turns,
        mv.scalar(1e-3 * (1.0 + turns)[:, None]), mv.scalar(1e-6 * (1.0 + turns)[:, None]),
    )
    assert len(figure.axes) == 3
    plt.close(figure)
