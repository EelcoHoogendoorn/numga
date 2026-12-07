"""Tests of the fine-structure electron's real algebra: its duality, its skew-adjoint generator and its
current."""

from __future__ import annotations

import numpy as np

from examples.standard_model.fine_structure import core


def test_real_algebra_duality_current_and_skew_adjoint_generator():
    """The complementary duality map `electron_duality = (t >> Electron).dual_inverse()` is unit
    positive definite on all 32 even basis blades, `dirac_generator` is skew-adjoint with `sa * G`
    symmetric, spin projectors partition probability density identically, and `probability_current`
    pairs with `t` and spatial planes."""
    n_basis = 32
    basis = core.context.extensor(core.Electron, np.eye(n_basis, dtype=np.float64))   # [n_basis] Electron+
    gram = (core.electron_duality(basis)[:, None] & basis[None, :]).select[0] # [n_basis, n_basis] Scalar+
    assert (gram - np.eye(n_basis)).abs().max() < 1e-13

    # Pointwise mass, electrostatic voltage, and symmetric-gauge magnetic potential are skew-adjoint.
    pos = (core.mv.x + 2.0 * core.mv.y - 0.5 * core.mv.z).dual()              # [] Point-
    pot = 0.4 * core.mv.t + core.magnetic_potential(pos, 0.7 * core.spin_plane)   # [] SpacetimeVector+
    zero_deriv = 0.0 * core.mv.x * basis                                      # [n_basis] OddElectron+
    gen = core.dirac_generator(basis, zero_deriv, core.mv.scalar(), pot)      # [n_basis] Electron+
    ham = core.dirac_hamiltonian(basis, zero_deriv, core.mv.scalar(), pot)    # [n_basis] Electron+
    g_left = (core.electron_duality(basis)[:, None] & gen[None, :]).select[0] # [n_basis, n_basis] Scalar+
    g_right = (core.electron_duality(gen)[:, None] & basis[None, :]).select[0]   # [n_basis, n_basis] Scalar+
    h_left = (core.electron_duality(basis)[:, None] & ham[None, :]).select[0] # [n_basis, n_basis] Scalar+
    h_right = (core.electron_duality(ham)[:, None] & basis[None, :]).select[0]   # [n_basis, n_basis] Scalar+
    assert (g_left + g_right).abs().max() < 1e-13
    assert (h_left - h_right).abs().max() < 1e-13

    # Spin-up and spin-down densities sum identically to total density, and four-current pairs cleanly.
    electron = basis[0] + 0.6 * basis[2] - 0.4 * basis[5]                     # [] Electron+
    rho = core.probability_density(electron)                                  # [] Scalar+
    rho_up, rho_dn = core.spin_densities(electron)                            # [] Scalar+, [] Scalar+
    assert ((rho_up + rho_dn) - rho).abs() < 1e-14
    curr = core.probability_current(electron)                                 # [] Current-
    assert ((core.mv.t & curr) - rho).abs() < 1e-13
    flux_direct = (core.electron_duality(electron)[..., None] & ((-core.mv.t * core.space_axes) * electron[..., None])).select[0]   # [3] Scalar+
    assert ((core.space_axes & curr[..., None]) - flux_direct).abs().max() < 1e-13


def test_planar_double_well_parity_sectors_decouple():
    """On a planar cubical torus with two equal mass wells and a perpendicular magnetic field, both
    `planar.rest_parity` and the half turn commute with the Hamiltonian, decoupling the `gerade`
    and `ungerade` sectors of the single `rest_parity == +1` copy identically; reflection across the
    wells' axis (`mirror_y`) commutes at zero field and is broken by the magnetic field; and on the
    leapfrog step, `rest_parity` after the first half-kick is its exact square root."""
    from examples.standard_model.compactified_mass import numerical as chain_numerical
    from examples.standard_model.fine_structure import double_well_scenarios as dw, planar
    from examples.util import staggered
    from numga.chains import ChainMap, MultiChain
    from numga.topology import Cubical

    cubical = Cubical.torus((6, 4))
    spacing = 2.0
    middle = (np.array(cubical.shape) // 2) * spacing
    box = planar.smv.vector(np.array(cubical.shape) * spacing).dual()
    positions = planar.smv.vector(cubical.coordinates * spacing - middle).dual().field()
    centres = planar.cell_centres(cubical, positions, box)
    masses = dw.double_well_masses(cubical, centres, 4.0)
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)
    bases = dw.sector_bases(cubical, template)
    mirror_y = chain_numerical._chainmap_to_csc(staggered.reflection_pullback(cubical, (1,)), template).astype(np.float64)

    for flux_value, mirror_broken in ((0.0, False), (1.0, True)):
        angles = planar.tapered_field_angles(cubical, positions, spacing, box, np.array([flux_value]), 0.45, 0.1)[0]
        covariant = planar.half_link_coboundary(cubical, angles)
        hamiltonian = planar.mass_well_hamiltonian(cubical, spacing, masses, covariant)
        h_csc = chain_numerical._chainmap_to_csc(hamiltonian, template).astype(np.float64)
        # Gerade (+1) and ungerade (-1) of the rest_parity == +1 copy decouple to float32 round-off.
        assert abs(bases[1.0].T @ h_csc @ bases[-1.0]).max() < 1e-6
        mirror_comm = abs(h_csc @ mirror_y - mirror_y @ h_csc).max()
        if mirror_broken:
            assert mirror_comm > 1e-3
        else:
            assert mirror_comm < 1e-6

    # On the leapfrog step L, S = rest_parity after the first half-kick satisfies S^2 == L and [L, S] == 0.
    split = ChainMap.parity(cubical.n_elements) * (planar.mv.t * planar.Electron * planar.mv.t.inverse())
    no_well = MultiChain(*(planar.mv.scalar(np.zeros((count, 1))).field() for count in cubical.n_elements))
    dt = 0.2
    rng = np.random.default_rng(0)
    probe = template.unpack(planar.ctx.xp.asarray(rng.standard_normal(int(template.pack().shape[0])), dtype=planar.ctx.xp.float32))
    stepped = planar.leapfrog_step(hamiltonian, no_well, split, probe, dt)
    rest = dw.rest_parity_map(cubical)

    def half_step_root(state: MultiChain) -> MultiChain:
        resting = 0.5 * (state + split(state))
        moving = 0.5 * (state - split(state))
        return rest(resting + dt * (-planar.mv.sa * hamiltonian)(moving) + moving)

    squared = half_step_root(half_step_root(probe))
    comm = half_step_root(stepped) - planar.leapfrog_step(hamiltonian, no_well, split, half_step_root(probe), dt)
    norm = float(np.linalg.norm(np.asarray(stepped.pack())))
    assert float(np.linalg.norm(np.asarray((squared - stepped).pack()))) / norm < 1e-6
    assert float(np.linalg.norm(np.asarray(comm.pack()))) / norm < 1e-6


def test_uniform_field_half_and_quarter_turn_symmetries():
    """On a periodic cubical torus carrying integer magnetic flux quanta in the half-step periodic symmetric
    gauge (`planar.uniform_field_coboundary`), the magnetic half turn (`planar.uniform_half_turn`) squares to
    the identity and commutes with the 2D Hamiltonian, and in 3D the magnetic quarter turn
    (`planar.uniform_quarter_turn`) has order four and commutes with the periodic-well leapfrog step alongside
    reflection across the midplane."""
    from examples.standard_model.fine_structure import planar, spatial
    from examples.util import staggered
    from numga import where
    from numga.chains import MultiChain
    from numga.topology import Cubical

    rng = np.random.default_rng(1)
    cubical_2d = Cubical.torus((6, 4))
    masses_2d = MultiChain(*(planar.mv.scalar(np.ones((count, 1))).field() for count in cubical_2d.n_elements))
    template_2d = MultiChain.zeros(planar.ctx, cubical_2d.n_elements, planar.Electron)
    probe_2d = template_2d.unpack(planar.ctx.xp.asarray(rng.standard_normal(template_2d.pack().shape), dtype=planar.ctx.xp.float32))
    for flux in (1, 2):
        hamiltonian = planar.mass_well_hamiltonian(cubical_2d, 2.0, masses_2d, planar.uniform_field_coboundary(cubical_2d, (0, 1), float(flux)))
        half_turn = planar.uniform_half_turn(cubical_2d, (0, 1), float(flux))
        assert np.abs(np.asarray((half_turn(half_turn(probe_2d)) - probe_2d).pack())).max() < 1e-5
        assert np.abs(np.asarray((hamiltonian(half_turn(probe_2d)) - half_turn(hamiltonian(probe_2d))).pack())).max() < 1e-5

    cubical_3d = Cubical.torus((4, 4, 4))
    spacing = 2.0
    box = spatial.smv.vector(np.array(cubical_3d.shape) * spacing).dual()
    middles = spatial.cell_middles(cubical_3d, spacing)
    centres = spatial.smv.vector([[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]]).dual()
    potential = MultiChain(*(
        planar.ctx.include_from_algebra(
            0.05 * where(
                spatial.periodic_displacements(middle - centres[1], box).antinorm().squared()
                < spatial.periodic_displacements(middle - centres[0], box).antinorm().squared(),
                spatial.periodic_displacements(middle - centres[1], box).antinorm().squared(),
                spatial.periodic_displacements(middle - centres[0], box).antinorm().squared(),
            )
        )
        for middle in middles
    ))
    template_3d = MultiChain.zeros(planar.ctx, cubical_3d.n_elements, spatial.Electron)
    probe_3d = template_3d.unpack(planar.ctx.xp.asarray(rng.standard_normal(template_3d.pack().shape), dtype=planar.ctx.xp.float32))
    mirror_x = staggered.reflection_pullback(cubical_3d, (0,))
    for flux in (1, 2):
        _, step_of = spatial.leapfrog(cubical_3d, spacing, planar.uniform_field_coboundary(cubical_3d, (1, 2), float(flux)), 1.0)
        quarter = planar.uniform_quarter_turn(cubical_3d, (1, 2), float(flux))
        turned = quarter(quarter(quarter(quarter(probe_3d))))
        assert np.abs(np.asarray((turned - probe_3d).pack())).max() < 1e-5
        for operator in (quarter, mirror_x):
            comm = step_of(operator(probe_3d), (potential, 0.2)) - operator(step_of(probe_3d, (potential, 0.2)))
            assert np.abs(np.asarray(comm.pack())).max() < 1e-5
