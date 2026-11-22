"""This module tabulates saturated superfluid helium properties and runs sound-speed, heat-pulse, and fountain-effect scenarios across a cavity divided by a porous powder wall.

Thermodynamic and two-fluid properties at saturated vapour pressure follow the reference tables of Donnelly and Barenghi (1998), covering total density (table 1.2), normal-fluid density (table 2.3), first, second, and fourth sound speeds (tables 3.3, 4.3, and 6.3), molar heat capacity (table 7.4), and specific entropy (table 8.5).
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from numga import dim, stack

from examples.fluids.superfluid import core

# Saturated liquid helium properties from 1.2 K to 1.9 K in SI units (K, kg/m^3, m/s, J/(mol K), kg/mol, J/(kg K)).
temperatures = core.mv.scalar(np.array([1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9])[:, None], unit=dim.temperature)   # [n_temperatures] Scalar+
densities = core.mv.scalar(np.array([145.1151, 145.1215, 145.1373, 145.1646, 145.2071, 145.2686, 145.3538, 145.4684])[:, None], unit=core.density_dim)  # [n_temperatures] Scalar+
normal_densities = core.mv.scalar(np.array([3.75, 6.52, 10.57, 16.17, 23.58, 33.21, 45.54, 61.03])[:, None], unit=core.density_dim)  # [n_temperatures] Scalar+
first_sounds = core.mv.scalar(np.array([237.3, 236.9, 236.3, 235.5, 234.5, 233.1, 231.3, 229.0])[:, None], unit=core.speed_dim)      # [n_temperatures] Scalar+
molar_heat_capacities = np.array([1.297, 2.057, 3.092, 4.468, 6.285, 8.678, 11.81, 15.90])
molar_mass = 4.0026e-3
entropies = core.mv.scalar(np.array([52.04, 85.21, 132.3, 196.5, 282.4, 395.0, 539.9, 725.5])[:, None], unit=core.specific_entropy_dim)  # [n_temperatures] Scalar+
second_sounds = core.mv.scalar(np.array([18.51, 19.00, 19.56, 20.03, 20.33, 20.33, 19.90, 18.83])[:, None], unit=core.speed_dim)     # [n_temperatures] Scalar+
fourth_sounds = core.mv.scalar(np.array([234.5, 231.8, 227.8, 222.2, 214.7, 205.1, 192.6, 175.7])[:, None], unit=core.speed_dim)     # [n_temperatures] Scalar+
heat_capacities = core.mv.scalar((molar_heat_capacities / molar_mass)[:, None], unit=core.specific_entropy_dim)  # [n_temperatures] Scalar+
n_temperatures = temperatures.shape[0]

# Cavity geometry in millimetres, operating index (1.8 K), and millikelvin Gaussian pulse amplitude.
width, height = 16.0, 8.0
cavity_width = core.mv.scalar([width], unit=dim.length)                       # [] Scalar+
cavity_height = core.mv.scalar([height], unit=dim.length)                     # [] Scalar+
n_columns, n_rows = 65, 33
wall_middle, wall_half_thickness = 9.0, 0.75
heater_position = np.array([4.0, 4.5])
pulse_width = 0.5
cavity_index = 6
pulse_rise = core.mv.scalar([1e-3], unit=dim.temperature)                     # [] Scalar+
# Half-Courant time-step factor, step and frame stride counts, 40 ms frame duration, and colour-saturation fractions.
courant = 0.5
n_steps, stride = 1400, 14
frame_duration_ms = 40
n_pinned_colours = 32
pulse_temperature_share, pulse_pressure_share = 0.2, 0.1
warming_rate = core.mv.scalar([1e-3], unit=dim.temperature / dim.time)        # [] Scalar+
heater_share = 1.5
density_unit = core.mv.scalar([1.0], unit=core.density_dim)                   # [] Scalar+


def fluid_components() -> tuple[core.State, core.Scalar]:
    """Tabulated densities and specific entropies define the superfluid and normal-fluid parcels per unit volume and component densities."""
    masses = stack([densities - normal_densities, normal_densities], axis=-1)            # [n_temperatures, 2] Scalar+
    held_entropies = stack([0 * densities * entropies, densities * entropies], axis=-1)  # [n_temperatures, 2] Scalar+
    return masses * core.mass + held_entropies * core.entropy, masses


def liquid_stiffnesses() -> core.Stiffness:
    """Tabulated densities, first-sound speeds, temperatures, entropies, and heat capacities determine the liquid's thermodynamic stiffness."""
    return core.thermodynamic_stiffness(densities, first_sounds, temperatures, entropies, heat_capacities)


def sound_curves() -> tuple[core.Scalar, core.Scalar]:
    """Two-fluid eigenmodes give the squared sound speeds in open liquid and with the normal fluid clamped."""
    parcels, masses = fluid_components()
    stiffnesses = liquid_stiffnesses()
    return (
        core.sound_speeds(stiffnesses, parcels, masses),
        core.sound_speeds(stiffnesses, parcels[:, :1], masses[:, :1]),
    )


def cavity_scene(n_columns: int, n_rows: int) -> tuple[core.Topology, np.ndarray, np.ndarray, core.Scalar]:
    """An `n_columns` by `n_rows` cavity grid defines the triangulation, vertex coordinates, porous-wall triangle mask, and Gaussian temperature-pulse profile."""
    topology, coordinates = core.cavity(n_columns, n_rows, width, height)
    triangle_centres_x = coordinates[topology.elements[2], 0].mean(axis=-1)
    distances_squared = ((coordinates - heater_position) ** 2).sum(axis=-1)
    powder_triangles = np.abs(triangle_centres_x - wall_middle) < wall_half_thickness
    pulse_profile = pulse_rise * np.exp(-distances_squared / (2 * pulse_width ** 2))  # [V] Scalar+
    return topology, coordinates, powder_triangles, pulse_profile


def heat_pulse(
    topology: core.Topology,
    vertices: core.Point,
    powder_triangles: np.ndarray,
    pulse_profile: core.Scalar,
) -> Iterator[core.State]:
    """Yields the cavity states evolving from an isochoric Gaussian entropy pulse with the normal fluid clamped inside the porous wall."""
    parcels, masses = fluid_components()
    stiffness = liquid_stiffnesses()[cavity_index]
    # Entropy per unit volume that raises the initial temperature by pulse_profile at fixed density.
    pulse_entropy = pulse_profile * densities[cavity_index] * heat_capacities[cavity_index] / temperatures[cavity_index]  # [V] Scalar+
    dt = courant * (cavity_width / (n_columns - 1)) / first_sounds[cavity_index]  # [] Scalar+
    normal_clamp = core.mv.scalar(powder_triangles[:, None] * 1.0).field()    # Scalar+[F]
    initial_state = (0 * density_unit * core.mass + core.entropy * pulse_entropy).field()  # State-[V]
    zero_supply = 0 * initial_state / dt                                      # State-[V]
    return core.cavity_states(
        topology,
        vertices,
        stiffness,
        parcels[cavity_index],
        masses[cavity_index],
        normal_clamp,
        initial_state,
        zero_supply,
        dt,
        n_steps,
        stride,
    )


def steady_heater(
    topology: core.Topology,
    vertices: core.Point,
    powder_triangles: np.ndarray,
    pulse_profile: core.Scalar,
) -> Iterator[core.State]:
    """Yields the cavity states from rest under a steady isochoric entropy supply warming the heated chamber at `warming_rate` on average."""
    parcels, masses = fluid_components()
    stiffness = liquid_stiffnesses()[cavity_index]
    # Steady entropy supply per unit volume and time shaped like the Gaussian pulse.
    chamber_area = (wall_middle - wall_half_thickness) * height
    cell_area = (width / (n_columns - 1)) * (height / (n_rows - 1))
    heating_rate = (pulse_profile / pulse_profile.sum(axis=0)) * (warming_rate * chamber_area / cell_area)  # [V] Scalar+
    entropy_supply = heating_rate * densities[cavity_index] * heat_capacities[cavity_index] / temperatures[cavity_index]  # [V] Scalar+
    dt = courant * (cavity_width / (n_columns - 1)) / first_sounds[cavity_index]  # [] Scalar+
    normal_clamp = core.mv.scalar(powder_triangles[:, None] * 1.0).field()    # Scalar+[F]
    supply = (0 * (density_unit / dt) * core.mass + core.entropy * entropy_supply).field()  # State-[V]
    initial_state = 0 * supply * dt                                           # State-[V]
    return core.cavity_states(
        topology,
        vertices,
        stiffness,
        parcels[cavity_index],
        masses[cavity_index],
        normal_clamp,
        initial_state,
        supply,
        dt,
        n_steps,
        stride,
    )


def chamber_weights(coordinates: np.ndarray, dual_areas: core.Scalar) -> core.Scalar:
    """Area-weighted vertex masks form the linear functional measuring the mean difference between the heated chamber and the far chamber."""
    hot_mask = coordinates[:, 0] < wall_middle - wall_half_thickness
    cold_mask = coordinates[:, 0] > wall_middle + wall_half_thickness
    hot_areas = dual_areas * core.mv.scalar(hot_mask[:, None] * 1.0).field()   # Scalar+[V]
    cold_areas = dual_areas * core.mv.scalar(cold_mask[:, None] * 1.0).field() # Scalar+[V]
    return hot_areas / hot_areas.sites.sum() - cold_areas / cold_areas.sites.sum()


def pinned() -> None:
    """Writes the gallery animation of a heat pulse propagating as second sound and driving pressure across the porous wall."""
    from examples.fluids.superfluid import render
    from examples.util.animation import pin_animation

    topology, coordinates, powder_triangles, pulse_profile = cavity_scene(n_columns, n_rows)
    vertices = (core.origin + core.mv(core.Upright, coordinates, unit=dim.length).dual()).field()  # Point-[V]
    stiffness = liquid_stiffnesses()[cavity_index]
    parcels, masses = fluid_components()
    thermometer = stiffness(core.entropy)                                     # [] Potential+
    barometer = stiffness(parcels[cavity_index].sum(axis=-1))                 # [] Potential+
    fountain_per_kelvin = densities[cavity_index] * entropies[cavity_index]   # [] Scalar+
    states = heat_pulse(topology, vertices, powder_triangles, pulse_profile)
    pin_animation(
        render.cavity_animation(
            topology,
            vertices,
            powder_triangles,
            thermometer,
            barometer,
            pulse_temperature_share * pulse_rise,
            pulse_pressure_share * fountain_per_kelvin * pulse_rise,
            render.n_bands,
            states,
        ),
        "superfluid",
        frame_duration_ms,
        colors=n_pinned_colours,
    )


def main() -> None:
    """Writes the sound-speed comparison, cavity triangulation, heat-pulse animation, steady-heater animation, and fountain-pressure chart."""
    from examples.fluids.superfluid import render
    from examples.util.animation import save_animation, save_figure

    bulk_sounds, powder_sounds = sound_curves()
    save_figure(
        render.sounds_figure(temperatures, bulk_sounds, powder_sounds, first_sounds, second_sounds, fourth_sounds),
        "superfluid_sounds",
    )
    topology, coordinates, powder_triangles, pulse_profile = cavity_scene(n_columns, n_rows)
    vertices = (core.origin + core.mv(core.Upright, coordinates, unit=dim.length).dual()).field()  # Point-[V]
    save_figure(render.cavity_figure(topology, vertices, powder_triangles), "superfluid_cavity")
    stiffness = liquid_stiffnesses()[cavity_index]
    parcels, masses = fluid_components()
    areas, gradients, dual_areas = core.triangle_geometry(topology, vertices)
    # Maxwell symmetry lets stiffness applied to unit entropy or the total liquid parcel read temperature or Gibbs-Duhem pressure by pairing.
    thermometer = stiffness(core.entropy)                                     # [] Potential+
    barometer = stiffness(parcels[cavity_index].sum(axis=-1))                 # [] Potential+
    fountain_per_kelvin = densities[cavity_index] * entropies[cavity_index]   # [] Scalar+
    pulse_states = list(heat_pulse(topology, vertices, powder_triangles, pulse_profile))
    save_animation(
        render.cavity_animation(
            topology,
            vertices,
            powder_triangles,
            thermometer,
            barometer,
            pulse_temperature_share * pulse_rise,
            pulse_pressure_share * fountain_per_kelvin * pulse_rise,
            render.n_bands,
            pulse_states,
        ),
        "superfluid_pulse",
        frame_duration_ms,
    )
    heater_states = list(steady_heater(topology, vertices, powder_triangles, pulse_profile))
    n_frames = len(heater_states)
    dt = courant * (cavity_width / (n_columns - 1)) / first_sounds[cavity_index]  # [] Scalar+
    times = np.arange(n_frames) * stride * dt                                 # [n_frames] Scalar+
    temperature_scale = heater_share * warming_rate * times[-1]               # [] Scalar+
    save_animation(
        render.cavity_animation(
            topology,
            vertices,
            powder_triangles,
            thermometer,
            barometer,
            temperature_scale,
            fountain_per_kelvin * temperature_scale,
            None,
            heater_states,
        ),
        "superfluid_heater",
        frame_duration_ms,
    )
    difference = chamber_weights(coordinates, dual_areas)
    pressures = stack([(difference * (barometer & state)).sites.sum() for state in heater_states])   # [n_frames] Scalar+
    fountain = fountain_per_kelvin * stack(
        [(difference * (thermometer & state)).sites.sum() for state in heater_states]
    )                                                                         # [n_frames] Scalar+
    save_figure(render.fountain_figure(times, pressures, fountain), "superfluid_fountain")

    # checks
    assert ((bulk_sounds[:, 1] - first_sounds.squared()).abs() < 1e-8 * first_sounds.squared()).all()
    assert ((bulk_sounds[:, 0] - second_sounds.squared()).abs() < 0.12 * second_sounds.squared()).all()
    assert ((powder_sounds[:, 1] - fourth_sounds.squared()).abs() < 0.02 * fourth_sounds.squared()).all()
    initial_total = (dual_areas * pulse_states[0]).sites.sum()                # [] State-
    final_total = (dual_areas * pulse_states[-1]).sites.sum()                 # [] State-
    assert (core.mv.m & (final_total - initial_total)).abs() < core.mv.scalar([1e-10], unit=dim.mass / dim.length)
    assert (core.mv.s & (final_total - initial_total)).abs() < core.mv.scalar([1e-10], unit=core.entropy_dim / dim.length)
    half_frame = n_frames // 2
    assert ((pressures[half_frame:].mean() - fountain[half_frame:].mean()).abs() < 0.15 * fountain[half_frame:].mean()).all()


if __name__ == "__main__":
    main()
