"""Fast coverage tests for the 14D Standard Model spectrometer algebra, gauged barriers, and renderers."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from examples.standard_model.spectrometer import core, render
from numga import stack


def test_14d_generation_and_algebra_invariants():
    spectrum = core.generation_spectrum()
    assert len(spectrum.names) == 16 and spectrum.residuals.max() < 1e-12
    assert stack(core.algebraic_invariants()).max() < 1e-12
    conj = core.charge_conjugation_and_leptoquarks()
    assert conj.fock_vacuum_match < 1e-12
    assert core.baez_huerta_intersection()[:4] == (25, 24, 21, 12)
    assert core.z6_kernel_check().product_minus_one < 1e-12
    assert (core.electroweak_mixing_weights().sin2_theta_w - 3.0 / 8.0).abs() < 1e-12
    assert stack(core.spacetime_chirality_lock()).max() < 1e-12


def test_gauged_operators_single_step_and_render_smoke():
    chamber = core.planar_chamber(5, 4, 4.0, 3.0)
    edge_rotors = core.magnetic_edge_rotors(chamber, 0.4, 2.0)
    ops_higgs = core.gauged_fermion_operators(chamber, edge_rotors, 0.4)
    ops_chiral = core.gauged_fermion_operators(chamber, edge_rotors, 0.0)
    jax_higgs = (core.lower_chain_map(ops_higgs.dirac), core.lower_chain_map(ops_higgs.dirac_star))
    jax_chiral = (core.lower_chain_map(ops_chiral.dirac), core.lower_chain_map(ops_chiral.dirac_star))
    profile = core.barrier_profile(chamber, 2.0, 0.6)
    step = 0.05
    weak_rot = (0.25 * (-0.5 * step * 2.0) * profile * core.mv.sd).exp() * (-0.25 * (-0.5 * step * 2.0) * profile * core.mv.ae).exp()
    gluon_rot = (0.5 * (-0.5 * step * 1.0) * profile * core.mv.rg).exp() * (0.5 * (-0.5 * step * 1.0) * profile * core.mv.uv).exp()

    def launch(ops_map, species, sector):
        return core.fermion_packet(chamber, ops_map, species, sector, 1.0, 0.0, 1.6, 0.5, 0.4, 2.0)

    u_states = list(core.evolve_magnetic_chamber(chamber, jax_higgs, *launch(ops_higgs, core.u_red_left, core.u_red_dirac), step, 2, 1))
    dl_states = list(core.evolve_with_temporal_barrier(chamber, jax_chiral, weak_rot, *launch(ops_chiral, core.d_red_left, core.weak_doublet_sector), step, 2, 1))
    ug_states = list(core.evolve_with_temporal_barrier(chamber, jax_higgs, gluon_rot, *launch(ops_higgs, core.u_red_left, core.colour_rg_sector), step, 2, 1))

    inv0 = core.symplectic_invariant(ops_higgs, step, *u_states[0])
    inv1 = core.symplectic_invariant(ops_higgs, step, *u_states[-1])
    assert (inv1 / inv0 - 1).abs() < 1e-10

    dens = [core.total_density_vertices(chamber, a, b) for a, b in u_states]
    path = stack([core.centroid_point(chamber, a, b) for a, b in u_states])
    occ = stack([core.species_occupancy(chamber, a, b, core.u_red_left) for a, b in dl_states])
    w_dens = [core.species_density_vertices(chamber, a, b, core.u_red_left) for a, b in dl_states]
    g_dens = [core.species_density_vertices(chamber, a, b, core.u_green_left) for a, b in ug_states]

    frame = next(render.animate_spectrometer(
        chamber, 1.0, 0.0, profile,
        (dens, dens, dens, dens), (path, path, path, path),
        (w_dens, w_dens), dens, (path, path), occ,
        (g_dens, g_dens), dens, (path, path), occ,
        width_px=32, height_px=24,
    ))
    assert frame.dtype == np.uint8

    spectrum = core.generation_spectrum()
    max_inv = stack(core.algebraic_invariants()).max()
    z6 = core.z6_kernel_check()
    mixing = core.electroweak_mixing_weights()
    launch_pt = core.smv.vector([1.0, 0.0]).dual()
    kappas = (core.arc_curvature(launch_pt, path[-1]),) * 4
    symp_drift = (inv1 / inv0 - 1).abs()
    for fig in (
        render.spectrum_figure(
            spectrum.baryon_minus_lepton, spectrum.weak_isospin_left, spectrum.weak_isospin_right,
            spectrum.electric_charge, max_inv, 12, mixing.sin2_theta_w, z6.product_minus_one, max_inv,
        ),
        render.paths_figure(
            launch_pt, (path,) * 4, kappas, 2.0, 0.6,
            path, path, occ, occ, occ, path, path, occ, occ, occ, symp_drift,
        ),
        render.diagnostics_figure(
            spectrum.baryon_minus_lepton, spectrum.weak_isospin_left, spectrum.weak_isospin_right,
            spectrum.electric_charge, max_inv, launch_pt, (path,) * 4, kappas, 2.0, 0.6,
            path, path, occ, occ, occ, path, path, occ, occ, occ, symp_drift,
            12, mixing.sin2_theta_w, z6.product_minus_one, max_inv,
        ),
        render.bivector_atlas_figure(),
        render.sectors_and_slices_figure(),
    ):
        plt.close(fig)
