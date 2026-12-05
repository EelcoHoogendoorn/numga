"""Nuclear Skyrmion binding, attractive and repulsive two-nucleon channels, and gauged charged-nucleus
electromagnetic dynamics on the closed three-sphere."""

from __future__ import annotations

import gc
import sys
from time import perf_counter

import jax
import numpy as np

from numga import stack
from examples.standard_model.nuclear_skyrmions import core, gauged, plumbing
from examples.standard_model.nuclear_skyrmions.numerics import equilibrium_profile

mv = core.mv

# Shared radial profile solver settings and generic target rotor for exact degree counting.
n_profile_nodes, profile_tolerance = 256, 0.002
target = (mv.ad * 0.71 + mv.de * 0.31 + mv.ea * 0.19).exp()          # [] Chiral+

# Scene 1: Light nuclei B = 1, 2, 3, 4 on a focused cubical three-sphere (544 vertices, 3072 tetrahedra).
nuclei_baryons = np.array([1, 2, 3, 4])
nuclei_names = ("¹H", "²H", "³He", "⁴He")
nuclei_radius, nuclei_pion_mass = 2.6, 0.5
nuclei_n_axis, nuclei_focus = 5, 0.48
nuclei_relax_dt, nuclei_relax_steps = 0.03, 140
nuclei_eye_distance, nuclei_fov = 1.48, np.radians(122)

# Scene 2: Two-nucleon attractive (pi-twist) and repulsive (0-twist) channels on the three-sphere.
channel_radius, channel_pion_mass = 2.2, 0.55
channel_n_axis, channel_focus = 5, 0.58
channel_offset, channel_speed = 0.50, 0.14
channel_dt, channel_substeps, channel_n_frames = 0.055, 1, 60
channel_eye_distance, channel_fov = 1.45, np.radians(136)

# Scene 3: Charged nuclei (Q = I_3 + B/2), discrete Gauss law, Coulomb scaling, and live photon emission.
# The emitting nucleus is a proton relaxed on the sphere of scene 1, which is fine enough around it to hold its winding.
charged_radius, charged_pion_mass = nuclei_radius, nuclei_pion_mass
charged_dt, charged_substeps, charged_n_frames = 0.03, 3, 100
charged_eye_distance, charged_fov = nuclei_eye_distance, nuclei_fov
# Steps of relaxing before the proton is set turning; its rate of turning in the charge's plane at its middle, and how
# much that rate differs across it along `y`.
emission_relax_steps = 60
emission_spin, emission_twist = 0.45, 0.4
# The strength of the emitting nucleus's coupling to the field, as a share of the charges'. At the full strength the
# nucleus pours its energy into the field within a few units of time and unwinds; at a fifth it keeps its winding.
emission_coupling = 0.2
# The same scene filmed on a sphere about three times finer, its steps finer in proportion, run on a remote machine.
film_n_axis = 14
film_relax_dt, film_relax_steps = nuclei_relax_dt * nuclei_n_axis / film_n_axis, emission_relax_steps * film_n_axis // nuclei_n_axis
film_dt, film_substeps = charged_dt * nuclei_n_axis / film_n_axis, charged_substeps * film_n_axis // nuclei_n_axis
film_eye_distance, film_fov = charged_eye_distance, charged_fov
alpha_values = np.array([0.0, 0.02, 0.05, 0.10, 0.15])
n_cg_iterations = 24


def conformal_hedgehog(vertices: core.Point, scale: float) -> core.Chiral:
    """A smooth rational map of the three-sphere onto `Spin(3)` creates a compact positive-winding nucleon."""
    rotor = core.rotor_of(vertices)                                  # Chiral+[V]
    height, plane = rotor.select[0], rotor.restrict[2]               # Scalar+[V], Rate+[V]
    near = (1 + height).squared()                                    # Scalar+[V]
    far = scale ** 4 * (1 - height).squared()                        # Scalar+[V]
    return ((far - near - 2 * scale ** 2 * plane.norm() * plane) / (near + far)).normalized().reverse()   # Chiral+[V]


def nuclei_seeds(n_axis: int):
    """Focused cubical three-sphere geometry, `n_axis` cubes along each side of its hypercube, and rational-map
    seeds of baryon number one through four."""
    nodes, angles, slopes = equilibrium_profile(
        core.radial_equation, core.ga, nuclei_radius, nuclei_pion_mass, n_profile_nodes, profile_tolerance,
    )
    topology, vertices = plumbing.cubical_universe(n_axis, nuclei_focus, mv, core.Plane)
    seeds = [
        core.rational_map_skyrmion(vertices, nuclei_radius, nodes, angles, slopes, int(baryon_number))
        for baryon_number in nuclei_baryons
    ]
    return topology, vertices, seeds


def relax_light_nuclei():
    """Relaxing rational-map seeds of baryon number one through four measures their binding energies and multipole moments."""
    topology, vertices, seeds = nuclei_seeds(nuclei_n_axis)
    coframe, volumes, cells, radial_scales = core.tetrahedra(topology, vertices, nuclei_radius)

    fields, densities, energies, windings, moments = [], [], [], [], []
    for baryon_number, seed in zip(nuclei_baryons, seeds):
        relaxed, energy = core.relax_skyrmion(
            topology, coframe, volumes, radial_scales, nuclei_radius, nuclei_pion_mass,
            seed, nuclei_relax_dt, nuclei_relax_steps,
        )                                                            # Chiral+[V], [] Scalar+
        jax.block_until_ready((relaxed, energy))
        degree = core.winding(topology, relaxed, target)             # [] Scalar+
        density = core.baryon_density(topology, coframe, vertices, nuclei_radius, relaxed)   # [4] SpatialVolume4+[T]
        shape_moments = core.baryon_shape_moments(topology, coframe, vertices, volumes, cells, nuclei_radius, relaxed)
        fields.append(relaxed)
        densities.append(density)
        energies.append(energy / (12 * np.pi ** 2 * int(baryon_number)))
        windings.append(degree)
        moments.append(shape_moments)
    return topology, vertices, coframe, volumes, cells, fields, densities, stack(energies), stack(windings), moments


def channel_nucleons():
    """Focused three-sphere geometry together with two incoming displaced hedgehogs and their turning rates."""
    nodes, angles, slopes = equilibrium_profile(
        core.radial_equation, core.ga, channel_radius, channel_pion_mass, n_profile_nodes, profile_tolerance,
    )
    topology, vertices = plumbing.cubical_universe(channel_n_axis, channel_focus, mv, core.Plane)
    offsets = np.array([-channel_offset, channel_offset])
    speeds = np.array([channel_speed, -channel_speed])
    placements = (mv.yw * (offsets / 2)).exp()                       # [2] Motor+
    places = placements << vertices                                  # [2] Point-[V]
    velocities = places.commutator(mv.yw * (speeds / channel_radius))   # [2] Point-[V]
    parts = core.nucleon(places, channel_radius, nodes, angles, slopes)   # [2] Chiral+[V]
    rates = core.nucleon_rate(places, velocities, channel_radius, nodes, angles, slopes)   # [2] Rate+[V]
    return topology, vertices, parts, rates


def channel_initial_states():
    """Two displaced hedgehogs with zero or half-turn internal relative rotation prepare the repulsive and attractive scattering channels."""
    topology, vertices, parts, rates = channel_nucleons()
    coframe, volumes, cells, radial_scales = core.tetrahedra(topology, vertices, channel_radius)

    states = []
    for twist in (0.0, np.pi):
        orientation = (mv.ad * (twist / 2)).exp()                    # [] Chiral+
        field = parts[0] * (orientation >> parts[1])                 # Chiral+[V]
        rate = rates[0] + (parts[0] >> (orientation >> rates[1]))    # Rate+[V]
        momentum = core.inertia(topology, coframe, volumes, channel_radius, field)(rate)   # Momentum-[V]
        states.append((field, momentum))
    return topology, vertices, coframe, volumes, cells, radial_scales, states[0], states[1]


def charged_nuclei_seeds(n_axis: int, relax_dt: float, n_relax_steps: int):
    """Proton (`B = +1`) and alpha (`B = +4`) Skyrmion configurations supply the scene seeds for charge and Coulomb studies."""
    topology, vertices, seeds = nuclei_seeds(n_axis)
    proton_field, alpha_field = seeds[0], seeds[3]                   # Chiral+[V], Chiral+[V]
    if n_relax_steps > 0:
        coframe, volumes, _, radial_scales = core.tetrahedra(topology, vertices, nuclei_radius)
        proton_field, _ = core.relax_skyrmion(
            topology, coframe, volumes, radial_scales, nuclei_radius, nuclei_pion_mass,
            proton_field, relax_dt, n_relax_steps,
        )                                                            # Chiral+[V], [] Scalar+
        alpha_field, _ = core.relax_skyrmion(
            topology, coframe, volumes, radial_scales, nuclei_radius, nuclei_pion_mass,
            alpha_field, relax_dt, n_relax_steps,
        )                                                            # Chiral+[V], [] Scalar+
        if core.winding(topology, proton_field, target) < 0:
            proton_field = proton_field.reverse()                    # Chiral+[V]
        if core.winding(topology, alpha_field, target) < 0:
            alpha_field = alpha_field.reverse()                      # Chiral+[V]
    return topology, vertices, proton_field, alpha_field


def charged_nuclei_benchmark(topology, vertices, fields):
    """Electric charges, mirror transformations, discrete Gauss residuals, and Coulomb scaling are measured on proton, neutron, and alpha nuclei."""
    geometry = gauged.maxwell_operators(topology, vertices, nuclei_radius, mv.t)
    V, E, F, T = topology.n_elements
    zero_potential = (mv.scalar() * np.zeros(E)).field()             # Scalar+[E]
    charge_unit = 0.5 * mv.ad                                        # [] Rate+
    chiral_unit = 0.5 * core.chiral_unit                             # [] SpacetimeHanded-

    # Keep positive baryon winding B = +1 for the proton and B = +4 for the alpha particle.
    proton_field = fields[0]                                         # Chiral+[V]
    if core.winding(topology, proton_field, target) < 0:
        proton_field = proton_field.reverse()                        # Chiral+[V]
    alpha_field = fields[3]                                          # Chiral+[V]
    if core.winding(topology, alpha_field, target) < 0:
        alpha_field = alpha_field.reverse()                          # Chiral+[V]

    _, proton_momentum = gauged.isospin_momentum(geometry, proton_field, zero_potential, charge_unit, +0.5)   # Rate+[V], Momentum-[V]
    proton_charge = gauged.total_charge_density(geometry, proton_field, proton_momentum, charge_unit, chiral_unit, mv.t)   # Antiscalar-[V]

    # Reflecting the proton across internal plane `mv.a` keeps B = +1 while flipping I_3 to -1/2 (neutron, Q = 0).
    neutron_field = mv.a >> proton_field                             # Chiral+[V]
    neutron_momentum = mv.a >> proton_momentum                       # Momentum-[V]
    neutron_charge = gauged.total_charge_density(geometry, neutron_field, neutron_momentum, charge_unit, chiral_unit, mv.t)   # Antiscalar-[V]

    # Reflecting the proton across spatial plane `mv.x` keeps I_3 = +1/2 while flipping B to -1 (Q = 0).
    mirror_geometry = gauged.maxwell_operators(topology, mv.x >> vertices, nuclei_radius, mv.t)
    spatial_mirror_charge = gauged.total_charge_density(
        mirror_geometry, mv.x >> proton_field, mv.x >> proton_momentum, charge_unit, chiral_unit, mv.t,
    )                                                                # Antiscalar-[V]

    alpha_momentum = (alpha_field * 0).restrict[2].dual()            # Momentum-[V]
    alpha_charge = gauged.total_charge_density(geometry, alpha_field, alpha_momentum, charge_unit, chiral_unit, mv.t)   # Antiscalar-[V]

    charges = (
        proton_charge.sites.sum().dual_inverse(),
        neutron_charge.sites.sum().dual_inverse(),
        alpha_charge.sites.sum().dual_inverse(),
        spatial_mirror_charge.sites.sum().dual_inverse(),
    )

    # Electrostatic energy scales linearly with 4 pi alpha_em from the unit-coupling discrete Gauss solve.
    gauss_residuals = []
    unit_coulomb = []
    for charge_density in (proton_charge, neutron_charge, alpha_charge):
        _, electric_momentum, _ = gauged.solve_gauss_initial(geometry, charge_density, True, 240)
        residual = gauged.gauss_residual(geometry, electric_momentum, charge_density - charge_density.sites.mean())   # Antiscalar-[V]
        gauss_residuals.append(residual.dual_inverse().abs().batch().max())
        electric_energy, _ = gauged.em_energy(geometry, zero_potential, electric_momentum, True, n_cg_iterations)
        unit_coulomb.append(electric_energy)
    return charges, stack(gauss_residuals), stack(unit_coulomb)


def charged_emission_seed(n_axis: int, relax_dt: float, n_relax_steps: int):
    """A relaxed proton given a spatially varying turning rate in the charge plane `ad`, so one side along `y`
    turns faster than the other and the charge oscillates back and forth."""
    topology, vertices, field, _ = charged_nuclei_seeds(n_axis, relax_dt, n_relax_steps)
    envelope = (1 - field.select[0]) / 2                             # Scalar+[V]
    rate = mv.ad * ((emission_spin + emission_twist * (mv.y & vertices)) * envelope)   # Rate+[V]
    return topology, vertices, field, rate


def charged_emission_setup(n_axis: int, relax_dt: float, n_relax_steps: int):
    """The emitting proton, the electromagnetic maps of its sphere, its charge and the electric field that encloses it."""
    topology, vertices, field, rate = charged_emission_seed(n_axis, relax_dt, n_relax_steps)
    geometry = gauged.maxwell_operators(topology, vertices, charged_radius, mv.t)
    V, E, F, T = topology.n_elements
    charge = emission_coupling * 0.5 * mv.ad                         # [] Rate+
    chiral = emission_coupling * 0.5 * core.chiral_unit              # [] SpacetimeHanded-
    zero_potential = (mv.scalar() * np.zeros(E)).field()             # Scalar+[E]
    initial_momentum = gauged.skyrme_inertia(geometry, field, zero_potential, charge)(rate)   # Momentum-[V]
    initial_charge = gauged.total_charge_density(geometry, field, initial_momentum, charge, chiral, mv.t)   # Antiscalar-[V]
    _, initial_electric, _ = gauged.solve_gauss_initial(geometry, initial_charge, True, 180)
    return topology, vertices, geometry, charge, chiral, field, initial_momentum, zero_potential, initial_electric, initial_charge


def emitting_nucleus(
    name: str, n_axis: int, relax_dt: float, n_relax_steps: int, step_dt: float, n_substeps: int, n_frames: int,
    eye_distance: float, field_of_view: float,
):
    """Steps the charged nucleus and its electromagnetic field together on a sphere of `n_axis` cubes a side, writes
    the animation to the shared `plots/` under `name`, and returns its path with the energy in all, the magnetic
    energy and the nucleus's winding at every frame (`[n_frames] Scalar+` each)."""
    from examples.standard_model.nuclear_skyrmions import render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation

    (
        charged_topology, _, charged_geometry, charge, chiral,
        initial_field, initial_momentum, zero_potential, initial_electric, _,
    ) = charged_emission_setup(n_axis, relax_dt, n_relax_steps)

    em_states = list(gauged.coupled_dynamics(
        charged_geometry, charged_pion_mass, initial_field, initial_momentum, zero_potential, initial_electric,
        step_dt, n_substeps, n_frames, charge, chiral, mv.t, True, n_cg_iterations,
    ))

    em_render_frames = []
    hamiltonian_history, magnetic_history = [], []
    for field, canonical_momentum, edge_potential, electric_momentum in em_states:
        kinetic, potential, electric, magnetic = gauged.total_energy(
            charged_geometry, charged_pion_mass, field, canonical_momentum, edge_potential, electric_momentum,
            charge, chiral, mv.t, True, n_cg_iterations,
        )
        hamiltonian_history.append(kinetic + potential + electric + magnetic)
        magnetic_history.append(magnetic)
        anomaly_momentum = gauged.cw_momentum_shift(charged_geometry, field, edge_potential, chiral, mv.t)   # Momentum-[V]
        rate = gauged.skyrme_inertia(charged_geometry, field, edge_potential, charge).batch().solve(
            (canonical_momentum - anomaly_momentum).batch()
        ).field()                                                    # Rate+[V]
        skyrme_density = core.energy_density(
            charged_topology, charged_geometry.coframe, charged_geometry.radial_scales,
            charged_radius, charged_pion_mass, field, rate,
        )                                                            # Scalar+[T]
        electric_density, magnetic_density = gauged.electric_magnetic_densities(
            charged_geometry, edge_potential, electric_momentum, True, n_cg_iterations,
        )                                                            # Scalar+[V], Scalar+[V]
        em_render_frames.append((field, skyrme_density, electric_density, magnetic_density))

    charged_anim = save_animation(
        render.animate_skyrme_maxwell(
            charged_topology, charged_geometry.coframe, charged_geometry.volumes, charged_geometry.cells,
            eye_distance, field_of_view, em_render_frames,
        ),
        name,
        SMOOTH_DURATION_MS,
        colors=256,
    )
    windings = stack([core.winding(charged_topology, field, target) for field, *_ in em_states])   # [charged_n_frames] Scalar+
    return charged_anim, stack(hamiltonian_history), stack(magnetic_history), windings


def main() -> None:
    """Runs all three nuclear Skyrmion scenarios, writes figures and animations to shared `plots/`, and verifies
    every quantitative nuclear-physics benchmark."""
    from examples.standard_model.nuclear_skyrmions import render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    started = perf_counter()

    # 1. Relax B = 1, 2, 3, 4 nuclei, verify Faddeev bound, binding curve, and multipole symmetries.
    (
        nuclei_topology, nuclei_vertices, nuclei_coframe, nuclei_volumes, nuclei_cells,
        nuclei_fields, nuclei_densities, nuclei_epb, nuclei_windings, nuclei_moments,
    ) = relax_light_nuclei()

    nuclei_figure = save_figure(
        render.draw_nuclei_gallery(
            nuclei_topology, nuclei_coframe, nuclei_volumes, nuclei_cells,
            nuclei_baryons, nuclei_fields, nuclei_densities,
            nuclei_eye_distance, nuclei_fov,
        ),
        "particles_nuclear_skyrmions_nuclei",
    )

    # Charged static benchmark (proton, neutron via mv.a >>, spatial mirror mv.x >>, alpha ^4He) on the relaxed nuclei.
    charges, gauss_residuals, unit_coulomb = charged_nuclei_benchmark(nuclei_topology, nuclei_vertices, nuclei_fields)
    proton_charge, neutron_charge, alpha_charge, mirror_charge = charges
    gauss_residual_max = gauss_residuals.max()                       # [] Scalar+
    coulomb_scale = 4 * np.pi * alpha_values
    coulomb_proton = coulomb_scale * unit_coulomb[0]                 # [5] Scalar+
    coulomb_neutron = coulomb_scale * unit_coulomb[1]                # [5] Scalar+
    coulomb_alpha = coulomb_scale * unit_coulomb[2]                  # [5] Scalar+

    # Release relaxation JIT caches before stepping channels so peak memory stays modest.
    jax.clear_caches()
    gc.collect()

    # 2. Two-nucleon attractive (pi-twist) vs repulsive (0-twist) channels side-by-side live animation.
    (
        channel_topology, channel_vertices, channel_coframe, channel_volumes, channel_cells, channel_scales,
        (repulsive_field, repulsive_momentum), (attractive_field, attractive_momentum),
    ) = channel_initial_states()

    run_repulsive = core.dynamics(
        channel_topology, channel_coframe, channel_volumes, channel_scales, channel_radius, channel_pion_mass,
        repulsive_field, repulsive_momentum, channel_dt, channel_substeps, channel_n_frames,
    )
    run_attractive = core.dynamics(
        channel_topology, channel_coframe, channel_volumes, channel_scales, channel_radius, channel_pion_mass,
        attractive_field, attractive_momentum, channel_dt, channel_substeps, channel_n_frames,
    )

    repulsive_states, attractive_states = [], []

    def channel_frames():
        for (rep_field, rep_mom), (att_field, att_mom) in zip(run_repulsive, run_attractive):
            repulsive_states.append((rep_field, rep_mom))
            attractive_states.append((att_field, att_mom))
            yield (
                rep_field, core.baryon_density(channel_topology, channel_coframe, channel_vertices, channel_radius, rep_field),
                att_field, core.baryon_density(channel_topology, channel_coframe, channel_vertices, channel_radius, att_field),
            )

    channels_anim = save_animation(
        render.animate_pair(
            channel_topology, channel_coframe, channel_volumes, channel_cells,
            channel_eye_distance, channel_fov, channel_frames(),
        ),
        "particles_nuclear_skyrmions_channels",
        SMOOTH_DURATION_MS,
        colors=256,
    )

    channel_times = np.linspace(0.0, (len(repulsive_states) - 1) * channel_dt * channel_substeps, len(repulsive_states))
    separation_repulsive = stack([
        core.two_nucleon_separation(channel_topology, channel_coframe, channel_vertices, channel_volumes, channel_radius, mv.y, field)
        for field, _ in repulsive_states
    ])                                                               # [channel_n_frames] Scalar+
    separation_attractive = stack([
        core.two_nucleon_separation(channel_topology, channel_coframe, channel_vertices, channel_volumes, channel_radius, mv.y, field)
        for field, _ in attractive_states
    ])                                                               # [channel_n_frames] Scalar+
    potential_attractive = stack([
        core.potential_energy(channel_topology, channel_coframe, channel_volumes, channel_scales, channel_radius, channel_pion_mass, field)
        for field, _ in attractive_states
    ]) / (24 * np.pi ** 2)                                           # [channel_n_frames] Scalar+
    winding_repulsive_end = core.winding(channel_topology, repulsive_states[-1][0], target)
    winding_attractive_end = core.winding(channel_topology, attractive_states[-1][0], target)

    jax.clear_caches()
    gc.collect()

    # 3. A charged nucleus on the 600-cell and the electromagnetic field it makes.
    charged_anim, hamiltonian_stack, magnetic_stack, emission_windings = emitting_nucleus(
        "particles_nuclear_skyrmions_charged", nuclei_n_axis, nuclei_relax_dt, emission_relax_steps,
        charged_dt, charged_substeps, charged_n_frames, charged_eye_distance, charged_fov,
    )

    # Save the three-panel physics benchmark chart.
    tests_chart = save_figure(
        render.draw_physics_tests(
            nuclei_baryons, nuclei_epb, nuclei_names,
            channel_times, separation_repulsive, separation_attractive,
            alpha_values, coulomb_proton, coulomb_neutron, coulomb_alpha,
            (proton_charge, neutron_charge, alpha_charge), gauss_residual_max,
        ),
        "particles_nuclear_skyrmions_physics_tests",
    )

    # Report summary metrics.
    em_drift = (hamiltonian_stack / hamiltonian_stack[0] - 1.0).abs().max()   # [] Scalar+
    print(f"Finished in {perf_counter() - started:.1f}s")
    print(f"Animations: {channels_anim}, {charged_anim}")
    print(f"Figures: {nuclei_figure}, {tests_chart}")
    print(f"E/(12pi^2 B) for B=1..4: {np.round(nuclei_epb.to_array(), 4)} (windings {nuclei_windings.to_array()})")
    print(
        f"Channels: sep_rep {float(separation_repulsive[0].to_array()):.3f}->{float(separation_repulsive[-1].to_array()):.3f}, "
        f"sep_att {float(separation_attractive[0].to_array()):.3f}->{float(separation_attractive[-1].to_array()):.3f} "
        f"(min {float(separation_attractive.min().to_array()):.3f})"
    )
    print(
        f"Charges: p={float(proton_charge.to_array()):+.4f}, n={float(neutron_charge.to_array()):+.4f}, "
        f"alpha={float(alpha_charge.to_array()):+.4f}, spatial_mirror={float(mirror_charge.to_array()):+.4f}, "
        f"Gauss_res={float(gauss_residual_max.to_array()):.2e}"
    )
    print(f"Coupled EM: dH/H={float(em_drift.to_array()):.2e}, max E_mag={float(magnetic_stack.max().to_array()):.3f}")
    print(f"Winding of the emitting nucleus at every tenth frame: {np.asarray(emission_windings.to_array())[::10].astype(int)}")

    # checks
    epb_array = nuclei_epb.to_array()
    assert np.all(epb_array > 1.0)
    assert epb_array[3] < epb_array[2] < epb_array[1] < epb_array[0]
    assert np.all(np.abs(nuclei_windings.to_array()) == nuclei_baryons)
    assert nuclei_moments[0][1] > 0.7
    assert nuclei_moments[3][1] < 0.2
    quadrupole_b2 = nuclei_moments[1][0].to_array()
    assert (quadrupole_b2[-1] - quadrupole_b2[0]) / quadrupole_b2.sum() > 0.12
    assert nuclei_moments[2][2] > 0.08
    assert nuclei_moments[3][3] > 0.05
    assert separation_repulsive[-1] > separation_repulsive[0] + 0.15
    assert separation_attractive.min() < separation_attractive[0] - 0.08
    assert potential_attractive.min() < potential_attractive[0] - 0.04
    assert (winding_repulsive_end.abs() - 2).abs() < 1e-6 and (winding_attractive_end.abs() - 2).abs() < 1e-6
    assert (proton_charge - 1.0).abs() < 0.03 and neutron_charge.abs() < 0.03 and (alpha_charge - 2.0).abs() < 0.05 and mirror_charge.abs() < 0.03
    assert gauss_residual_max < 1e-13
    assert coulomb_proton[-1] > coulomb_proton[1] and coulomb_proton[1] > coulomb_proton[0] and coulomb_proton[0].abs() < 1e-15
    assert coulomb_proton[-1] > 4 * coulomb_neutron[-1]
    assert em_drift < 1e-4 and magnetic_stack.max() > 0.05
    assert ((emission_windings.abs() - 1).abs() < 1e-9).all()


def film() -> None:
    """Films the emitting nucleus on a fine sphere, `python -m examples.standard_model.nuclear_skyrmions.scenarios film`,
    and checks that it keeps its winding and its energy."""
    _, energies, _, windings = emitting_nucleus(
        "nuclear_skyrmions_emission_film", film_n_axis, film_relax_dt, film_relax_steps,
        film_dt, film_substeps, charged_n_frames, film_eye_distance, film_fov,
    )

    # checks
    assert ((windings.abs() - 1).abs() < 1e-9).all()
    assert ((energies - energies[0]).abs() < 1e-3 * energies[0].abs()).all()


if __name__ == "__main__":
    if sys.argv[1:] == ["film"]:
        film()
    else:
        main()
