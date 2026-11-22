"""Exercises one solve step and one rendered frame for the p-n junction, the planar MOSFET, and the front-contact solar
cell."""

from functools import partial
from itertools import islice

import numpy as np

from examples.thermodynamics.semiconductor_devices import render, scenarios
from numga import dim


def test_diode():
    """Solves one formation step and one zero-bias steady state on the p-n bar, checks non-negative entropy production,
    and renders one frame of each animation."""
    diode = scenarios.diode
    mv = diode.mv
    scales = scenarios.silicon_scales(diode)
    topology, vertices, dopants, ends, slab, wired_contacts = scenarios.junction()
    V = topology.n_elements[0]
    volumes, gradient = diode.simplex_maps(topology, vertices, scenarios.Spatial)
    _, semiconductor = scenarios.silicon(topology)
    bands_of = partial(diode.band_energies, gap=scales["gap"])
    densities_of = partial(diode.carrier_densities, intrinsic=scales["intrinsic"],
                           thermal_energy=scales["thermal_energy"])
    terminal_of = partial(diode.terminal_readings, topology, volumes, gradient, semiconductor, ends[:1], ends[1:],
                          intrinsic=scales["intrinsic"], thermal_energy=scales["thermal_energy"],
                          mobilities=scales["mobilities"])
    energy_limits = mv.scalar(np.array(scenarios.energy_window)[:, None], unit=dim.energy)
    voltage_limits = mv.scalar(np.array([scenarios.reverse_bias, scenarios.forward_bias])[:, None],
                               unit=diode.voltage_dim)
    current_limits = mv.scalar(np.array(scenarios.current_window)[:, None], unit=scenarios.current_1d_dim)
    formation_states = list(islice(scenarios.junction_formation(topology, vertices, dopants, ends, slab,
                                                                wired_contacts), 2))
    next(render.formation_animation(vertices, bands_of, densities_of, scales["intrinsic"], energy_limits,
                                    formation_states[1:]))
    states = list(scenarios.biased_states(topology, vertices, dopants, ends, wired_contacts, formation_states[-1],
                                          mv.scalar(np.zeros((1, 1)), unit=diode.voltage_dim),
                                          mv.scalar(np.zeros((1, 1)), unit=diode.generation_dim)))
    zero_generation = mv.scalar(np.zeros((V, 1)), unit=diode.generation_dim).field()   # Scalar+[V]
    transport_s, recomb_s, absorb_s = diode.entropy_production(
        topology, volumes, gradient, semiconductor, states[-1], zero_generation, scales["intrinsic"],
        scales["thermal_energy"], scales["mobilities"], scales["rate_constant"], scales["gap"],
        scales["temperature"], scales["solar_temperature"])
    entropy_rate_tol = mv.scalar(1e-12, unit=dim.energy / (dim.temperature * dim.time * dim.length**2))
    assert (transport_s.batch() >= -entropy_rate_tol).all()
    assert (recomb_s.batch() >= -entropy_rate_tol).all()
    assert (absorb_s.batch().abs() < entropy_rate_tol).all()
    next(render.sweep_animation(vertices, bands_of, densities_of, scales["intrinsic"], terminal_of, energy_limits,
                                voltage_limits, current_limits, scales["volt"], render.dark_colour, [], states[1:]))


def test_mosfet():
    """Solves the first MOSFET steady state and renders its cross-section beside its output-curve panel."""
    planar = scenarios.planar
    mv = planar.mv
    scales = scenarios.silicon_scales(planar)
    topology, vertices, permittivities, semiconductor, dopants, neutral, contacts = scenarios.transistor()
    gates, drains, curves = scenarios.gate_drain_schedule()
    areas, gradient = planar.simplex_maps(topology, vertices, scenarios.Upright)
    source, drain, _, _ = contacts
    terminal_of = partial(planar.terminal_readings, topology, areas, gradient, semiconductor, drain, source,
                          intrinsic=scales["intrinsic"], thermal_energy=scales["thermal_energy"],
                          mobilities=scales["mobilities"])
    full = mv.scalar(scenarios.full_densities[:, None], unit=planar.density_dim)
    drain_max = mv.scalar(scenarios.largest_drain, unit=planar.voltage_dim)
    current_limits = mv.scalar(np.array(scenarios.drain_current_window)[:, None], unit=scenarios.current_2d_dim)
    states = scenarios.transistor_states(topology, vertices, permittivities, semiconductor, dopants, neutral, contacts,
                                         gates[:1], drains[:1])
    next(render.transistor_animation(topology, vertices, semiconductor, contacts,
                                     partial(planar.carrier_densities, intrinsic=scales["intrinsic"],
                                             thermal_energy=scales["thermal_energy"]),
                                     terminal_of, full, curves[:1], drain_max, current_limits, scales["volt"], states))


def test_solar_cell():
    """Solves the dark zero-bias solar-cell period at the first finger spacing and renders one lighting-sweep frame."""
    planar = scenarios.planar
    mv = planar.mv
    scales = scenarios.silicon_scales(planar)
    finger_spacing = scenarios.finger_spacings[0]
    topology, vertices, dopants, neutral, contacts, generation = scenarios.solar_period(finger_spacing)
    F = topology.n_elements[2]
    areas, gradient = planar.simplex_maps(topology, vertices, scenarios.Upright)
    all_silicon = mv.scalar(np.ones((F, 1))).field()                          # Scalar+[F]
    biases, shares = scenarios.lighting_biases()
    states = scenarios.solar_steady(topology, dopants, neutral, contacts, areas, gradient, neutral, biases[:1],
                                    shares[:1] * generation)
    dual_areas = topology.incidence[-1, 0].mean(axis=0).adjugate() * areas    # Scalar+[V]

    def holes_of(potentials):
        return planar.carrier_flows(topology, gradient, all_silicon, potentials, scales["intrinsic"],
                                    scales["thermal_energy"], scales["mobilities"])[1]

    next(render.lighting_animation(topology, vertices, dopants, contacts, generation, holes_of,
                                   partial(scenarios.cell_terminal, topology, contacts, areas, gradient),
                                   scenarios.surface_generation * scenarios.absorption_length, finger_spacing,
                                   biases.max(), planar.e_charge * (dual_areas * generation).sites.sum(),
                                   scales["volt"], shares[:1], states))
