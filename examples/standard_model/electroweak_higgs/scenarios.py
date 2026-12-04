"""Scene parameters, coupled gauge-Higgs initial states, chiral barrier setup, and entry points
build the boson-mass pulse animation, the mirror-asymmetric weak barrier animation, the Higgs line
animation, the neutral-current drift animation, the massive-neutrino animation, and the physics
verification charts."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.standard_model.electroweak_higgs import core
from examples.util import staggered
from numga import Extensor, stack
from numga.chains import ChainMap, MultiChain
from numga.topology import Cubical

# Physical Standard Model couplings in 100 GeV units: v = 246.22 GeV, m_W = 80.39 GeV, m_Z = 91.69 GeV, m_H = 125.06 GeV.
g_weak = 0.6530
sin2_theta_w = 0.2312
g_hyper = g_weak * np.sqrt(sin2_theta_w / (1.0 - sin2_theta_w))
higgs_vev = 2.4622
lambda_higgs = 0.1290
y_neutrino = 0.0
y_electron = 0.85

# Weinberg angle sweep for the mass-ratio and custodial-symmetry scan, plus exact check tolerance.
n_angles = 35
sin2_sweep = np.linspace(0.02, 0.65, n_angles)
tolerance = 1e-12

# Coupled gauge-Higgs 1D periodic torus parameters, impulse width, and smooth 25 fps animation pacing.
n_boson_sites = 256
boson_domain = 38.0
boson_spacing = boson_domain / n_boson_sites
boson_sigma = 0.62
boson_pulse = 0.03
boson_dt = 0.044
boson_substeps = 5
n_frames = 75
boson_frame_dt = boson_substeps * boson_dt
n_dispersion_modes = 16

# The Higgs field on a periodic line, rippled along each of its four directions, without the forces and with them.
line_strengths = np.array([0.0, 1.0])
line_sigma = 1.2
n_line_modes = 12
line_slope_scale = 0.02
w_mass = g_weak * higgs_vev / 2
z_mass = np.sqrt(g_weak ** 2 + g_hyper ** 2) * higgs_vev / 2
higgs_mass = np.sqrt(2 * lambda_higgs) * higgs_vev

# A neutrino, an electron, an up quark, and a down quark at rest on the flank of a Z boson hill, all of one mass.
n_rest_sites = 200
rest_spacing = 0.2
fermion_mass = 8.0
rest_sigma = 2.0
rest_start = 6.0
hill_width = 6.0
hill_peak = 1.6
rest_dt = 0.05
rest_substeps = 8
n_rest_frames = 100
rest_view = (-2.0, 14.0)
half_baryon_minus_lepton = np.array([-1 / 2, -1 / 2, 1 / 6, 1 / 6])
weak_isospins = np.array([1 / 2, -1 / 2, 1 / 2, -1 / 2])
electric_charges = np.array([0, -1, 2 / 3, -1 / 3])

# Neutrinos of three masses moving along a periodic line at one momentum.
n_moving_sites = 800
moving_spacing = 0.05
neutrino_masses = np.array([0.0, 2.0, 4.0])
neutrino_momentum = 2.0
moving_sigma = 2.0
moving_start = -10.0
# The leapfrog is stable while the fastest wave the cells hold, at `sqrt((2 / spacing) ** 2 + mass ** 2)`, turns less than two radians a step.
moving_dt = 0.025
moving_substeps = 8
n_moving_frames = 100
moving_view = (-16.0, 16.0)

# Chiral barrier 1D periodic torus parameters, Gaussian packet launch, and exact pi/2 W-barrier area.
n_chiral_sites = 240
chiral_domain = 24.0
chiral_spacing = chiral_domain / n_chiral_sites
packet_center = -6.0
packet_sigma = 1.0
barrier_sigma = 1.4
chiral_dt = 0.04
chiral_substeps = 4
frame_duration_ms = 40
n_animation_colours = 240


# --- plumbing -------------------------------------------------------------------------
def boson_pulse_initial_state(
    topology: Cubical,
    spacing: float,
    modes: core.MassPlane,
    vev: float,
    sigma: float,
    pulse_height: float,
) -> tuple[core.MassPlane, core.MassVector]:
    """A localized Gaussian impulse at the origin excites the photon, `W`, `Z`, and radial Higgs
    channels at equal canonical initial height (`MassPlane+[V]`, `MassVector+[V]`)."""
    z_coords = core.mv.z & core.site_positions(topology, spacing)             # Scalar+[V]
    envelope = pulse_height * (-0.5 * (z_coords / sigma).squared()).exp()     # Scalar+[V]
    initial_boson = envelope * (modes[0] + modes[1] + modes[3])               # MassPlane+[V]
    initial_higgs = (vev + envelope) * core.vacuum_axis                       # MassVector+[V]
    return initial_boson, initial_higgs


def rippled_higgs(topology: Cubical, spacing: float, directions: core.MassVector) -> core.MassVector:
    """The Higgs field starts at rest along `s` with a narrow ripple at the middle of the line
    along each direction in `directions`, once for each strength of the forces
    (`[2, 4] MassVector+[V]`)."""
    z_coords = core.mv.z & core.site_positions(topology, spacing)             # Scalar+[V]
    envelope = boson_pulse * (-0.5 * (z_coords / line_sigma).squared()).exp() # Scalar+[V]
    higgs = higgs_vev * core.vacuum_axis + directions * envelope              # [4] MassVector+[V]
    return stack([higgs] * len(line_strengths))


def unturned_links(topology: Cubical) -> core.MassRotor:
    """Identity edge rotors carry the Higgs field between neighbouring sites unrotated
    (`[2, 4] MassRotor+[E]`)."""
    n_edges = topology.n_elements[1]
    return (core.mv.scalar() * np.ones((len(line_strengths), 4, n_edges))).retyped(core.MassRotor).field()


def left_handed_seeds() -> core.Fermion:
    """Unit-weight left-handed seeds for the neutrino, electron, up quark, and down quark stack
    the upper and lower doublet states twice, once for leptons and once for quarks
    (`[4] Fermion+`)."""
    down_left = core.down_doublet_seed()                                      # [] Fermion+
    up_left = down_left * core.left_planes[0]                                 # [] Fermion+
    return stack((up_left, down_left, up_left, down_left))


def rest_envelope(places: core.Position) -> core.Scalar:
    """A Gaussian packet envelope centred at `rest_start`, read at `places` (`Scalar+[...]`)."""
    z_coords = core.mv.z & places                                             # Scalar+[...]
    return (-0.5 * ((z_coords - rest_start) / rest_sigma).squared()).exp()


def z_hill(places: core.Position) -> core.Scalar:
    """The static `Z` boson profile, a Gaussian hill whose steepest flank lies at `rest_start`,
    read at `places` (`Scalar+[...]`)."""
    z_coords = core.mv.z & places                                             # Scalar+[...]
    return hill_peak * (-0.5 * (z_coords / hill_width).squared()).exp()


def moving_carrier(places: core.Position) -> core.Fermion:
    """A Gaussian packet envelope at `moving_start` turning at `neutrino_momentum` along the line
    in the baryon-minus-lepton phase plane `de`, read at `places` (`Fermion+[...]`). On a
    left-handed state of the doublet the turn `de * fermion` is `-xyzt * fermion`."""
    z_coords = core.mv.z & places                                             # Scalar+[...]
    envelope = (-0.5 * ((z_coords - moving_start) / moving_sigma).squared()).exp()  # Scalar+[...]
    turns = (core.charge_plane * (neutrino_momentum * z_coords)).exp()        # Fermion+[...]
    return envelope * turns


def chiral_barrier_setup(
    topology: Cubical,
    middles: tuple[core.Position, core.Position],
    g_coupling: float,
    launch_z: float,
    sigma_packet: float,
    sigma_barrier: float,
) -> tuple[MultiChain, MultiChain, MultiChain]:
    """Initial conditions on the cells of `topology` pair a right-moving left-handed down-type
    packet with its spatial mirror `spatial_mirror(left)` (`[2] MultiChain(CellFermion+)`), beside a
    central `W` boson barrier of integrated weak rotation angle `pi / 2` (`MultiChain(MassPlane+)`)
    and its scalar profile (`MultiChain(Scalar+)`), all read at the `middles` of the vertices and
    the edges."""
    down_left = core.down_doublet_seed()                                      # [] Fermion+
    pair = stack((down_left, core.spatial_mirror(down_left)))                 # [2] Fermion+
    packets = tuple(
        (-0.5 * (((core.mv.z & places) - launch_z) / sigma_packet).squared()).exp() * pair
        for places in middles
    )                                                                         # [2] Fermion+[V], [2] Fermion+[E]
    initial = staggered.on_cells(packets, topology, core.line_axes, core.mv.t, core.CellFermion)   # [2] MultiChain
    # Integrate (g / 2) * W_1(z) dz = pi / 2 so a left-handed packet undergoes complete d_L -> u_L conversion.
    w_peak = np.pi / (g_coupling * np.sqrt(2 * np.pi) * sigma_barrier)
    w_profile = MultiChain(*(
        w_peak * (-0.5 * ((core.mv.z & places) / sigma_barrier).squared()).exp() for places in middles
    ))                                                                        # MultiChain
    w_boson = g_coupling * w_profile * core.left_planes[0]                    # MultiChain
    return initial, w_boson, w_profile


def measure_dispersion(
    channel_history: Extensor,
    positions: Extensor,
    wavenumbers: np.ndarray,
    frame_dt: float,
) -> Extensor:
    """Oscillation rates `omega(k)` (`[..., n_modes] Scalar+`) read from three successive frames of spatial cosine projections of `channel_history` (`[..., n_frames] Scalar+[V]`)."""
    mv = positions.context.multivector
    cosines = (wavenumbers * (mv.z & positions)).cos()                        # [n_modes] Scalar+[V]
    modes = (channel_history[..., None] * cosines).sites.sum()                # [..., n_frames, n_modes] Scalar+
    middle = modes[..., 1:-1, :]                                              # [..., n_frames - 2, n_modes] Scalar+
    average_neighbours = 0.5 * (modes[..., 2:, :] + modes[..., :-2, :])       # [..., n_frames - 2, n_modes] Scalar+
    cos_step = (middle * average_neighbours).sum(axis=-2) / (middle * middle).sum(axis=-2)   # [..., n_modes] Scalar+
    return cos_step.clip(-1.0, 1.0).arccos() / frame_dt


# --- math -----------------------------------------------------------------------------
def weinberg_angle_sweep(
    sin2_values: np.ndarray,
    g_coupling: float,
    vev: float,
) -> tuple[core.Scalar, core.Scalar]:
    """Evaluating the electroweak gauge-boson duality eigenproblem across `sin2_values` collects
    all four boson masses (`[n_angles, 4] Scalar+`) and custodial symmetry ratios `rho`
    (`[n_angles] Scalar+`)."""
    mass_rows = []
    rho_rows = []
    for sin2_val in sin2_values:
        gp_val = g_coupling * np.sqrt(sin2_val / (1.0 - sin2_val))
        masses, _, rho = core.gauge_boson_spectrum(g_coupling, gp_val, vev)   # [4] Scalar+, [4] MassPlane+, [] Scalar+
        mass_rows.append(masses)
        rho_rows.append(rho)
    return stack(mass_rows), stack(rho_rows)


def standard_model_z_couplings(
    modes: core.MassPlane,
    g_coupling: float,
    gp_coupling: float,
) -> tuple[core.Scalar, core.Scalar, core.Scalar, core.Scalar]:
    """Evaluating `chiral_couplings` on the four chiral flavour states `(u_L, d_L, u_R, d_R)` across
    lepton (`y_bl = -1/2`) and quark (`y_bl = +1/6`) doublets returns electric charges (`[4] Scalar+`),
    left-handed `Z^0` couplings (`[4] Scalar+`), right-handed `Z^0` couplings (`[4] Scalar+`), and
    left-versus-right `W_1` couplings (`[2] Scalar+`) ordered as `(nu, e, u, d)`."""
    down_left = core.down_doublet_seed()                                      # [] Fermion+
    up_left = down_left * core.left_planes[0]                                 # [] Fermion+
    down_right = core.spatial_mirror(down_left)                               # [] Fermion+
    up_right = core.spatial_mirror(up_left)                                   # [] Fermion+

    charges = []
    g_left_list = []
    g_right_list = []
    w_left_list = []
    w_right_list = []
    for y_bl in (-0.5, 1.0 / 6.0):
        for left_fermion, right_fermion in ((up_left, up_right), (down_left, down_right)):
            q_l, gl, wl = core.chiral_couplings(left_fermion, modes, g_coupling, gp_coupling, y_bl)
            _, gr, wr = core.chiral_couplings(right_fermion, modes, g_coupling, gp_coupling, y_bl)
            charges.append(q_l)
            g_left_list.append(gl)
            g_right_list.append(gr)
            w_left_list.append(wl)
            w_right_list.append(wr)
    return stack(charges), stack(g_left_list), stack(g_right_list), stack((w_left_list[0], w_right_list[0]))


def main() -> None:
    """Computes the electroweak gauge-boson spectrum and custodial symmetry sweep, streams the five
    simulations (coupled gauge-Higgs mass pulses, chiral weak barrier scattering, a ripple along
    each of the Higgs field's four directions on a periodic line, fermions at rest beside a Z boson
    hill, and neutrinos of three masses) into animations in the shared plots folder, writes the
    physics charts, and checks every electroweak invariant."""
    from examples.standard_model.electroweak_higgs import render
    from examples.util.animation import save_animation, save_figure

    # 1. Internal Hodge split and electroweak Higgs mechanism across sin^2(theta_W).
    sd_values, su2_r, su2_l = core.so4_chiral_split()                         # [6] Scalar+, [3] MassPlane+, [3] MassPlane+
    masses_exp, modes_exp, rho_exp = core.gauge_boson_spectrum(g_weak, g_hyper, higgs_vev)
    mass_sweep, rho_sweep = weinberg_angle_sweep(sin2_sweep, g_weak, higgs_vev)

    # 2. Live nonlinear coupled gauge-Higgs evolution (single run feeding animation and dispersion).
    boson_topology = Cubical.torus((n_boson_sites,))
    boson_positions = core.site_positions(boson_topology, boson_spacing)      # Position-[V]
    ew_metric = core.vacuum_gauge_metric(g_weak, g_hyper)                     # [] MassCharge- <- MassPlane+
    compliance = core.vacuum_gauge_compliance(g_weak, g_hyper)                # [] MassPlane+ <- MassCharge-
    initial_boson, initial_higgs = boson_pulse_initial_state(
        boson_topology, boson_spacing, modes_exp, higgs_vev, boson_sigma, boson_pulse,
    )
    boson_history: list[tuple[core.MassPlane, core.MassVector]] = []

    def recorded_bosons() -> Iterator[tuple[core.MassPlane, core.MassVector]]:
        for state in core.gauge_higgs_evolution(
            initial_boson, initial_higgs, compliance, lambda_higgs, higgs_vev,
            boson_topology, boson_spacing, boson_dt, boson_substeps, n_frames,
        ):
            boson_history.append(state)
            yield state

    save_animation(
        render.boson_pulses_frames(
            boson_positions, modes_exp, ew_metric, higgs_vev, boson_frame_dt, boson_pulse, recorded_bosons(),
        ),
        "electroweak_higgs_boson_pulses",
        frame_duration_ms,
        colors=n_animation_colours,
    )

    boson_all = stack([pair[0] for pair in boson_history])                    # [n_frames] MassPlane+[V]
    higgs_all = stack([pair[1] for pair in boson_history])                    # [n_frames] MassVector+[V]
    mode_charges = ew_metric(modes_exp)                                       # [4] MassCharge-
    channel_histories = stack((
        boson_all & mode_charges[0],
        boson_all & mode_charges[1],
        boson_all & mode_charges[3],
        (higgs_all - higgs_vev * core.vacuum_axis) & core.vacuum_axis.dual(),
    ))                                                                        # [4, n_frames] Scalar+[V]
    wavenumbers = 2 * np.pi * np.arange(n_dispersion_modes) / boson_domain    # [n_dispersion_modes]
    seen_wavenumbers = 2 * np.sin(wavenumbers * boson_spacing / 2) / boson_spacing  # [n_dispersion_modes]
    measured_omegas = stack([
        core.measure_dispersion(channel_histories[ch], boson_positions, wavenumbers, boson_frame_dt)
        for ch in range(4)
    ])                                                                        # [4, n_dispersion_modes] Scalar+
    m_higgs_exact = np.sqrt(2 * lambda_higgs) * higgs_vev
    exact_masses = stack((masses_exp[0], masses_exp[1], masses_exp[3], core.mv.scalar() * m_higgs_exact))  # [4] Scalar+

    # 3. Live mirror-asymmetric weak barrier experiment (single run feeding animation and flip readouts).
    chiral_topology = Cubical.torus((n_chiral_sites,))
    chiral_positions = core.site_positions(chiral_topology, chiral_spacing)   # Position-[V]
    chiral_middles = core.cell_positions(chiral_topology, chiral_spacing)     # Position-[V], Position-[E]
    initial_pair, w_barrier, w_profile = chiral_barrier_setup(
        chiral_topology, chiral_middles, g_weak, packet_center, packet_sigma, barrier_sigma,
    )
    chiral_history: list[core.Fermion] = []

    def recorded_chiral() -> Iterator[core.Fermion]:
        for pair in core.chiral_barrier_evolution(
            initial_pair, w_barrier, chiral_topology, chiral_spacing, chiral_dt, chiral_substeps, n_frames,
        ):
            # The packets brought from the cells to the vertices by half-cell shifts.
            chiral_history.append(staggered.colocated(pair, chiral_topology, core.line_axes, core.mv.t))
            yield chiral_history[-1]

    save_animation(
        render.chirality_barrier_frames(chiral_positions, w_profile[0], recorded_chiral()),
        "electroweak_higgs_chirality",
        frame_duration_ms,
        colors=n_animation_colours,
    )

    up_final, down_final = core.flavor_densities(chiral_history[-1])          # [2] Scalar+[V], [2] Scalar+[V]
    flip_probabilities = up_final.sites.sum() / (up_final + down_final).sites.sum()   # [2] Scalar+
    flip_left, flip_right = flip_probabilities[0], flip_probabilities[1]      # [] Scalar+, [] Scalar+

    # 4. Standard Model chiral Z^0 couplings and three-panel verification chart.
    charges, g_left, g_right, w_couplings = standard_model_z_couplings(modes_exp, g_weak, g_hyper)
    save_figure(
        render.physics_tests_figure(
            sin2_sweep, mass_sweep, rho_sweep, sin2_theta_w,
            seen_wavenumbers, measured_omegas, exact_masses,
            g_left, g_right, flip_probabilities,
        ),
        "electroweak_higgs_physics_tests",
    )

    # 5. The Higgs field on a periodic line: a ripple along each of its four directions, without the forces and with them.
    line_topology = Cubical.torus((n_boson_sites,))
    line_tail, line_head = line_topology.incidence[1, 0]                      # Scalar+[E <- V], Scalar+[E <- V]
    line_positions = core.site_positions(line_topology, boson_spacing)        # Position-[V]
    edge_positions = line_tail * line_positions                               # Position-[E]
    directions = stack((core.mv.s, core.mv.a, core.mv.d, core.mv.e))          # [4] MassVector+
    line_compliance = (line_strengths ** 2)[:, None] * compliance             # [2, 1] MassPlane+ <- MassCharge-
    line_history: list[tuple[core.MassVector, core.MassVector, core.MassRotor, core.MassCharge]] = []

    def recorded_line() -> Iterator[core.MassVector]:
        for state in core.higgs_line_evolution(
            rippled_higgs(line_topology, boson_spacing, directions), unturned_links(line_topology),
            line_compliance, line_topology, boson_spacing, lambda_higgs, higgs_vev, boson_dt, boson_substeps, n_frames,
        ):
            line_history.append(state)
            higgs, _, links, _ = state
            yield ((links >> (line_head * higgs)) - (line_tail * higgs)) / boson_spacing

    save_animation(
        render.higgs_line_frames(edge_positions, directions, boson_frame_dt, line_slope_scale, recorded_line()),
        "electroweak_higgs_higgs_boson",
        frame_duration_ms,
        colors=n_animation_colours,
    )
    line_wavenumbers = 2 * np.pi * np.arange(1, n_line_modes + 1) / boson_domain   # [n_line_modes]
    seen_line_wavenumbers = 2 * np.sin(line_wavenumbers * boson_spacing / 2) / boson_spacing  # [n_line_modes]
    slopes = stack([
        (((links >> (line_head * higgs)) - (line_tail * higgs)) / boson_spacing) & directions.dual()
        for higgs, _, links, _ in line_history
    ])                                                                        # [n_frames, 2, 4] Scalar+[E]
    line_cosines = (line_wavenumbers * (core.mv.z & edge_positions)).cos()    # [n_line_modes] Scalar+[E]
    line_modes = (slopes[..., None] * line_cosines).sites.sum()               # [n_frames, 2, 4, n_line_modes] Scalar+
    middle = line_modes[1:-1]                                                 # [n_frames - 2, 2, 4, n_line_modes] Scalar+
    neighbours = (line_modes[2:] + line_modes[:-2]) / 2                       # [n_frames - 2, 2, 4, n_line_modes] Scalar+
    line_rates = ((middle * neighbours).sum(axis=0) / (middle * middle).sum(axis=0)).clip(-1.0, 1.0).arccos() / boson_frame_dt  # [2, 4, n_line_modes] Scalar+
    line_masses = np.array([0.0, w_mass, z_mass, higgs_mass])
    save_figure(render.higgs_masses_figure(seen_line_wavenumbers, line_rates, line_masses), "electroweak_higgs_higgs_boson_masses")

    # 6. A neutrino, an electron, an up quark, and a down quark at rest beside a hill of Z boson field.
    rest_topology = Cubical.torus((n_rest_sites,))
    rest_positions = core.site_positions(rest_topology, rest_spacing)         # Position-[V]
    rest_middles = core.cell_positions(rest_topology, rest_spacing)           # Position-[V], Position-[E]
    hill = MultiChain(*(z_hill(middles) for middles in rest_middles))         # MultiChain
    z_plane = (1 - sin2_theta_w) * core.left_planes[2] - sin2_theta_w * core.right_planes[2]  # [] MassPlane+
    z_boson = np.sqrt(g_weak ** 2 + g_hyper ** 2) * hill * z_plane            # MultiChain
    # Each seed's spin turned across the line, placed on the cells at the middle of each.
    seeds = (core.mv.zx * (np.pi / 4)).exp() * left_handed_seeds()            # [4] Fermion+
    placed = staggered.on_cells(
        tuple(rest_envelope(middles) * seeds for middles in rest_middles), rest_topology, core.line_axes, core.mv.t, core.CellFermion,
    )                                                                         # [4] MultiChain
    # At rest a packet's rate is its mass term alone, and its positive-energy part turns forward at the mass.
    rest_mass_term = fermion_mass * ChainMap.parity(rest_topology.n_elements)(core.mass_coupling(placed))   # [4] MultiChain
    at_rest = core.positive_energy(placed, rest_mass_term, fermion_mass)     # [4] MultiChain
    rest_history: list[core.Fermion] = []

    def recorded_rest() -> Iterator[core.Scalar]:
        for fermion in core.neutral_current_evolution(
            at_rest, z_boson, half_baryon_minus_lepton, fermion_mass, rest_topology, rest_spacing, rest_dt, rest_substeps, n_rest_frames,
        ):
            # The packets brought from the cells to the vertices by half-cell shifts.
            rest_history.append(staggered.colocated(fermion, rest_topology, core.line_axes, core.mv.t))
            yield core.observer_density(rest_history[-1])

    save_animation(
        render.neutral_current_frames(rest_positions, rest_view, hill[0], recorded_rest()),
        "electroweak_higgs_neutral_currents",
        frame_duration_ms,
        colors=n_animation_colours,
    )
    vector_couplings = weak_isospins / 2 - electric_charges * sin2_theta_w    # [4]
    rest_places = core.mv.z & rest_positions                                  # Scalar+[V]
    rest_densities = stack([core.observer_density(fermion) for fermion in rest_history])  # [n_rest_frames, 4] Scalar+[V]
    rest_centres = (rest_densities * rest_places).sites.sum() / rest_densities.sites.sum()  # [n_rest_frames, 4] Scalar+
    drifts = rest_centres[-1] - rest_centres[0]                               # [4] Scalar+
    save_figure(render.neutral_drift_figure(vector_couplings, drifts), "electroweak_higgs_neutral_drifts")

    # 7. Neutrinos of three masses moving along a periodic line at one momentum.
    moving_topology = Cubical.torus((n_moving_sites,))
    moving_positions = core.site_positions(moving_topology, moving_spacing)   # Position-[V]
    moving_middles = core.cell_positions(moving_topology, moving_spacing)     # Position-[V], Position-[E]
    moving_dirac = core.dirac_operator(moving_topology, moving_spacing)
    moving_parity = ChainMap.parity(moving_topology.n_elements)
    # On the cells a wave of `neutrino_momentum` moves as the difference across one edge reads it, at `2 sin(k h / 2) / h`.
    seen_momentum = 2 * np.sin(neutrino_momentum * moving_spacing / 2) / moving_spacing
    energies = np.sqrt(seen_momentum ** 2 + neutrino_masses ** 2)             # [3]
    neutrino_seed = left_handed_seeds()[0]                                    # [] Fermion+
    launched = staggered.on_cells(
        tuple(moving_carrier(middles) * neutrino_seed for middles in moving_middles),
        moving_topology, core.line_axes, core.mv.t, core.CellFermion,
    )                                                                         # MultiChain
    moving = core.positive_energy(
        launched, core.free_rate(launched, neutrino_masses, moving_dirac, moving_parity), energies,
    )                                                                         # [3] MultiChain
    moving_history: list[core.Fermion] = []

    def recorded_moving() -> Iterator[tuple[core.Scalar, core.Scalar]]:
        for neutrino in core.massive_neutrino_evolution(
            moving, neutrino_masses, moving_dirac, moving_parity, moving_dt, moving_substeps, n_moving_frames,
        ):
            # The packets brought from the cells to the vertices by half-cell shifts.
            moving_history.append(staggered.colocated(neutrino, moving_topology, core.line_axes, core.mv.t))
            left_half, right_half = core.chiral_halves(moving_history[-1])
            yield core.observer_density(left_half), core.observer_density(right_half)

    save_animation(
        render.massive_neutrino_frames(
            moving_positions, moving_view, moving_start, moving_dt * moving_substeps, recorded_moving(),
        ),
        "electroweak_higgs_neutrino_mass",
        frame_duration_ms,
        colors=n_animation_colours,
    )
    moving_totals = stack([core.observer_density(neutrino) for neutrino in moving_history])  # [n_moving_frames, 3] Scalar+[V]
    _, last_right = core.chiral_halves(moving_history[-1])                    # [3] Fermion+[V]
    right_shares = core.observer_density(last_right).sites.sum() / moving_totals[-1].sites.sum()  # [3] Scalar+
    moving_places = core.mv.z & moving_positions                              # Scalar+[V]
    moving_centres = (moving_totals * moving_places).sites.sum() / moving_totals.sites.sum()  # [n_moving_frames, 3] Scalar+
    speeds = (moving_centres[-1] - moving_centres[0]) / ((n_moving_frames - 1) * moving_dt * moving_substeps)  # [3] Scalar+
    save_figure(render.right_share_figure(speeds, right_shares), "electroweak_higgs_neutrino_shares")

    # checks
    # Internal s+a+d+e+ planes split into 3 anti-self-dual (-1) and 3 self-dual (+1) mutually commuting triples.
    assert ((sd_values[:3] + 1).abs() < tolerance).all()
    assert ((sd_values[3:] - 1).abs() < tolerance).all()
    assert (su2_l[:, None].commutator(su2_r[None, :]).scalar_norm_squared() < tolerance).all()

    # Exact Higgs mechanism at sin^2(theta_W) = 0.2312 and across the full angle sweep: m_gamma = 0, rho = 1.
    m_w_exact = g_weak * higgs_vev / 2
    m_z_exact = np.sqrt(g_weak ** 2 + g_hyper ** 2) * higgs_vev / 2
    assert masses_exp[0] < 1e-14
    assert (masses_exp[1] - m_w_exact).abs() < 1e-14
    assert (masses_exp[2] - m_w_exact).abs() < 1e-14
    assert (masses_exp[3] - m_z_exact).abs() < 1e-14
    assert (rho_exp - 1).abs() < 1e-14
    assert (mass_sweep[:, 0] < 1e-14).all()
    assert ((rho_sweep - 1).abs() < 1e-14).all()

    # Photon connection eigenmode lies directly along charge_plane = mv.de and commutes with the Higgs vacuum.
    assert modes_exp[0].commutator(higgs_vev * core.vacuum_axis).scalar_norm_squared() < 1e-28
    assert ((modes_exp[0].normalized() & core.charge_plane.dual()).abs() - 1).abs() < 1e-14

    # Live coupled dispersion omega(k) matches sqrt(k_eff^2 + m^2) across photon, W, Z, and radial Higgs.
    for ch in range(4):
        expected_omega = (seen_wavenumbers ** 2 + exact_masses[ch].squared()).square_root()  # [n_dispersion_modes] Scalar+
        assert ((measured_omegas[ch] - expected_omega).abs() < 0.01).all()

    # Chiral Z^0 couplings and weak parity violation match exact Standard Model predictions.
    expected_q = np.array([0.0, -1.0, 2.0 / 3.0, -1.0 / 3.0])
    expected_t3l = np.array([0.5, -0.5, 0.5, -0.5])
    assert ((charges - expected_q).abs() < 1e-14).all()
    assert ((g_left - (expected_t3l - expected_q * sin2_theta_w)).abs() < 1e-14).all()
    assert ((g_right - (-expected_q * sin2_theta_w)).abs() < 1e-14).all()
    assert (w_couplings[0] - 1).abs() < 1e-14
    assert w_couplings[1] < 1e-14
    assert flip_left > 0.995
    assert flip_right < 1e-14

    # Without the forces the three turns of the Higgs field travel without mass; with them as the Z and the W.
    expected_line_masses = np.array([[higgs_mass, 0.0, 0.0, 0.0], [higgs_mass, z_mass, w_mass, w_mass]])  # [2, 4]
    expected_line_rates = np.sqrt(seen_line_wavenumbers ** 2 + expected_line_masses[..., None] ** 2)      # [2, 4, n_line_modes]
    assert ((line_rates - expected_line_rates).abs() < 0.01).all()

    # Each fermion at rest drifts in proportion to the Z boson's average pull on its two halves.
    assert ((drifts - (drifts[0] / vector_couplings[0]) * vector_couplings).abs() < 0.05 * drifts[0].abs()).all()

    # A neutrino's right-handed share is (1 - v) / 2 at its speed, and nothing without a mass.
    assert ((right_shares - (1 - speeds) / 2).abs() < 0.01).all()
    assert right_shares[0] < 1e-9

    # On every seed the baryon-minus-lepton phase `de * fermion` is the chiral phase, and on a left-handed one it is
    # `-xyzt * fermion`, so the positive energy and the carrier taken in `de` are those of the chiral phase.
    assert (core.observer_density(core.charge_plane * seeds - core.chiral_phase(seeds)) < 1e-28).all()
    assert (core.observer_density(core.charge_plane * seeds + core.spacetime_volume * seeds) < 1e-28).all()


if __name__ == "__main__":
    main()
