"""This module defines scenarios, field constructors, and entry points for a fermion whose mass is a direction on a compact sphere.

Running `python -m examples.standard_model.compactified_mass.scenarios` draws the energy of a free
fermion against its momentum for several directions of the mass (`plots/compactified_mass_relation.png`)
and the levels of a quark as a Skyrmion wound into the mass's direction grows, for windings of one,
minus one, and none, alongside the seven-dimensional chiral-quark benchmark
(`plots/compactified_mass_spectral_flow.png`). Running it with `film` steps an electron bound in a
well of potential, its mass along `s`, beside a quark bound by a doubly wound mass direction
(`plots/compactified_mass_electron_to_baryon.gif`).
"""

from __future__ import annotations

from collections.abc import Iterator

import jax.numpy as jnp
import numpy as np

from examples.standard_model.compactified_mass import core, numerical
from numga import concatenate, stack, where
from numga.topology import Cubical

# Torus grid, fermion mass, and spectral-flow sweep parameters.
n_grid = 11
box_length = 6.6
box_half = box_length / 2
box_lengths = (box_length, box_length, box_length)
fermion_mass = 1.6
n_mr_points = 9
sweep_radii = np.linspace(0.35, 1.85, n_mr_points)                            # [n_mr_points]

# The mass and momenta of the free fermions whose energies are drawn, and the direction they travel in.
relation_mass = 1.0
relation_momenta = np.linspace(0.0, 2.0, 9)                                   # [n_momenta]
travel = (2 * core.mv.x - core.mv.y + 2 * core.mv.z) / 3                      # [] SpacetimeVector+
# Directions of the mass on the compact sphere: its four axes and one between them all.
mass_directions = stack((
    core.mv.s, core.mv.a, core.mv.d, core.mv.e, (core.mv.s + core.mv.a + core.mv.d + core.mv.e) / 2,
))                                                                            # [n_directions] MassVector+

# Electron U(1) well parameters (uniform compact mass axis n = s, zero baryon winding).
electron_well_depth = 1.45
electron_well_radius = 1.95
electron_magnetic_field = 0.90
electron_taper_radius = 2.50

# Baryon B = +2 deuteron torus parameters (wound compact three-sphere, zero electromagnetic potential).
baryon_torus_radius = 1.50
baryon_number_scene = 2

# Animation pacing: 75 frames at 40 ms/frame (3.0 s smooth 25 fps forward loop) at 604x300 px.
n_frames = 75
total_time = 17.7
n_substeps = 4
panel_px = 300
n_animation_colours = 240

zero_potential = 0.0 * core.mv.t                                              # [] SpacetimeVector+


# --- plumbing -------------------------------------------------------------------------
def skyrmion_mass_field(
    baryon: int,
    cubical: Cubical,
    lengths: tuple[float, ...],
    radius: float,
    profile_peak: float,
) -> core.MassVector:
    """The unit compact mass direction `cos(f) s + sin(f) (n_x a + n_y d + n_z e)` on the vertices
    of `cubical` uses the real rational-map profile for topological charge `baryon` in
    `{-1, 0, 1, 2}` (`MassVector+[V]`)."""
    coords = core.site_coordinates(cubical, lengths)                          # [V, 3]
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]                        # [V], [V], [V]
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    profile = profile_peak * np.exp(-((r / radius) ** 2))
    degree = abs(baryon)

    if degree == 0:
        nx = np.zeros_like(x)
        ny = np.zeros_like(x)
        nz = np.ones_like(x)
    else:
        rho = np.hypot(x, y)
        phi = np.arctan2(y, x)
        north = z >= 0.0
        t_val = np.where(north, rho ** degree, (r - z) ** degree)
        u_val = np.where(north, (r + z) ** degree, rho ** degree)
        denom = t_val ** 2 + u_val ** 2
        safe = denom > 1e-24
        denom_safe = np.where(safe, denom, 1.0)
        sin_theta = np.where(safe, 2.0 * t_val * u_val / denom_safe, 0.0)
        nx = sin_theta * np.cos(degree * phi)
        ny = sin_theta * np.sin(degree * phi)
        nz = np.where(safe, (u_val ** 2 - t_val ** 2) / denom_safe, 1.0)
        if baryon < 0:
            # Spatial x-mirror reverses topological baryon charge B -> -B.
            nx = -nx

    sin_f, cos_f = np.sin(profile), np.cos(profile)
    components = np.stack((cos_f, sin_f * nx, sin_f * ny, sin_f * nz), axis=-1)  # [V, 4]
    return core.mass_vector(components)


def uniform_mass_field(cubical: Cubical) -> core.MassVector:
    """The uniform compact mass direction along `s` describes an electron on `cubical` (`MassVector+[V]`)."""
    components = np.zeros((cubical.n_vertices, 4), dtype=np.float64)          # [V, 4]
    components[:, 0] = 1.0
    return core.mass_vector(components)


def vortex_mass_field_2d(cubical: Cubical, lengths: tuple[float, ...], core_scale: float) -> core.MassVector:
    """This doubly periodic planar four-vortex mass field winds inside `(s, a)` (`MassVector+[V]`)."""
    coords = core.site_coordinates(cubical, lengths)                          # [V, 2]
    comp_s = np.sin(2.0 * np.pi * coords[:, 0] / lengths[0])
    comp_a = np.sin(2.0 * np.pi * coords[:, 1] / lengths[1])
    mag = np.hypot(comp_s, comp_a)
    safe = mag > 1e-12
    profile = np.where(safe, np.tanh(mag / core_scale) / np.where(safe, mag, 1.0), 1.0 / core_scale)
    zeros = np.zeros_like(comp_s)
    components = np.stack((profile * comp_s, profile * comp_a, zeros, zeros), axis=-1)  # [V, 4]
    return core.mass_vector(components)


def gauge_probe_scene(
    cubical: Cubical,
    lengths: tuple[float, ...],
    radius: float,
    seed: int,
) -> tuple[core.MassVector, core.Fermion, core.SpacetimeVector, core.Scalar, core.SpacetimeVector]:
    """The returned tuple supplies a wound `B = +1` Skyrmion mass field, a canonical-sector fermion
    probe, a smooth electromagnetic four-potential, a periodic electromagnetic gauge phase, and its
    analytic phase gradient on `cubical`."""
    skyrmion = skyrmion_mass_field(1, cubical, lengths, radius, np.pi)        # MassVector+[V]
    coords = core.site_coordinates(cubical, lengths)                          # [V, 3]
    gx, gy, gz = coords[:, 0], coords[:, 1], coords[:, 2]
    rng = np.random.default_rng(seed)
    c_re = jnp.asarray(rng.normal(size=(cubical.n_vertices, 8)), dtype=jnp.float64)
    c_im = jnp.asarray(rng.normal(size=(cubical.n_vertices, 8)), dtype=jnp.float64)
    probe = (core.sector_basis * c_re + core.sector_basis_i * c_im).sum(axis=-1).field()  # Fermion+[V]
    scalar_pot = -0.3 * np.exp(-(gx ** 2 + gy ** 2 + gz ** 2) / 4.0)          # [V]
    vector_pot = np.stack((-0.2 * gy, 0.2 * gx, 0.1 * gz), axis=-1)           # [V, 3]
    potential = core.spacetime_potential(vector_pot, scalar_pot)              # SpacetimeVector+[V]
    k0 = 2.0 * np.pi / lengths[0]
    phase_values = 0.4 * np.sin(k0 * gx) * np.cos(k0 * gy)                    # [V]
    gauge_phase = core.mv.scalar(jnp.asarray(phase_values[:, None], dtype=jnp.float64)).field()  # Scalar+[V]
    grad_vec = np.stack(
        (0.4 * k0 * np.cos(k0 * gx) * np.cos(k0 * gy), -0.4 * k0 * np.sin(k0 * gx) * np.sin(k0 * gy), np.zeros_like(gx)),
        axis=-1,
    )                                                                         # [V, 3]
    grad_phase = core.spacetime_potential(grad_vec, np.zeros_like(gx))        # SpacetimeVector+[V]
    return skyrmion, probe, potential, gauge_phase, grad_phase


def sector_seed_modes(
    cubical: Cubical,
    n_modes: int,
    seed: int,
    single_flavour: bool,
) -> core.Fermion:
    """This deterministic initial mode block (`[n_modes] Fermion+[V]`) is closed under
    `chiral_phase` on `cubical` and spans either one single-flavour electron sector or the
    two-flavour canonical sector."""
    rng = np.random.default_rng(seed)
    n_pairs = n_modes // 2
    if single_flavour:
        basis_re, basis_im = core.electron_basis[:4], core.electron_basis[4:]  # [4] Fermion+, [4] Fermion+
        n_comp = 4
    else:
        basis_re, basis_im = core.sector_basis, core.sector_basis_i           # [8] Fermion+, [8] Fermion+
        n_comp = 8
    c_re = jnp.asarray(rng.normal(size=(n_pairs, cubical.n_vertices, n_comp)), dtype=jnp.float64)
    c_im = jnp.asarray(rng.normal(size=(n_pairs, cubical.n_vertices, n_comp)), dtype=jnp.float64)
    pairs = (basis_re * c_re + basis_im * c_im).sum(axis=-1).field()          # [n_pairs] Fermion+[V]
    return concatenate((pairs, core.chiral_phase(pairs)), axis=0)


def reference_seed_modes(cubical: Cubical, n_modes: int, seed: int) -> core.RefQuark:
    """This deterministic initial mode block (`[n_modes] RefQuark+[V]`) is closed under right `xy`
    multiplication in the seven-dimensional chiral-quark algebra on `cubical`."""
    rng = np.random.default_rng(seed)
    n_pairs = n_modes // 2
    c_re = jnp.asarray(rng.normal(size=(n_pairs, cubical.n_vertices, 8)), dtype=jnp.float64)
    c_im = jnp.asarray(rng.normal(size=(n_pairs, cubical.n_vertices, 8)), dtype=jnp.float64)
    pairs = (core.ref_basis * c_re + core.ref_basis_i * c_im).sum(axis=-1).field()
    return concatenate((pairs, pairs * core.rmv.xy), axis=0)


def localized_electron_seeds(cubical: Cubical, lengths: tuple[float, ...], n_modes: int, seed: int) -> core.Fermion:
    """This localized Gaussian 1s and 2p single-flavour seed block (`[n_modes] Fermion+[V]`) is
    closed under `chiral_phase`."""
    coords = core.site_coordinates(cubical, lengths)                          # [V, 3]
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    envelope = np.exp(-0.5 * (x ** 2 + y ** 2 + z ** 2) / (electron_well_radius ** 2))  # [V]
    harmonics = [envelope, x * envelope, y * envelope, z * envelope, (x ** 2 - y ** 2) * envelope, (x * y) * envelope]
    rng = np.random.default_rng(seed)
    f0_re, f0_im = core.electron_basis[:4], core.electron_basis[4:]           # [4] Fermion+, [4] Fermion+
    seeded = []
    for index in range(n_modes // 2):
        harmonic = harmonics[index % len(harmonics)]
        spin_weights = rng.normal(size=(4,))
        w_re = jnp.asarray(
            harmonic[:, None] * spin_weights[None, :] + 0.05 * rng.normal(size=(cubical.n_vertices, 4)),
            dtype=jnp.float64,
        )
        w_im = jnp.asarray(0.05 * rng.normal(size=(cubical.n_vertices, 4)), dtype=jnp.float64)
        state = (f0_re * w_re + f0_im * w_im).sum(axis=-1).field()            # Fermion+[V]
        seeded.append(state)
        seeded.append(core.chiral_phase(state))
    return stack(seeded, axis=0)


def electron_well_potential(cubical: Cubical, lengths: tuple[float, ...]) -> tuple[core.MassVector, core.SpacetimeVector]:
    """The returned pair holds a uniform mass field along `s` together with a smooth electrostatic
    well and tapered axial magnetic four-potential on `cubical`."""
    positions = core.site_positions(cubical, lengths)                         # Current-[V]
    r_squared = positions.dual() & positions                                  # Scalar+[V]
    mass_field = uniform_mass_field(cubical)                                  # MassVector+[V]
    scalar_pot = -electron_well_depth * (-(r_squared / (electron_well_radius ** 2))).exp()
    taper = (-((r_squared / (electron_taper_radius ** 2)).squared())).exp()
    vector_pot = 0.5 * taper * ((electron_magnetic_field * core.mv.xy) & positions)
    return mass_field, vector_pot - scalar_pot * core.mv.t


# --- math -----------------------------------------------------------------------------
def electron_well_scene(
    cubical: Cubical,
    lengths: tuple[float, ...],
    mass: float,
) -> tuple[core.MassVector, core.SpacetimeVector, core.Fermion]:
    """The returned triple holds a uniform mass field along `s`, a smooth electrostatic well with
    an axial magnetic four-potential, and a bound orbiting 1s + 2p relativistic electron state."""
    n_seed = 12
    mass_field, potential = electron_well_potential(cubical, lengths)
    init_modes = localized_electron_seeds(cubical, lengths, n_seed, 7)        # [n_seed] Fermion+[V]
    energies, modes, residuals, mode_norms = core.solve_compactified_modes(
        mass_field, mass, cubical, lengths, potential, init_modes, 0.55 * mass, 10, 5e-4, 80, True, (1, 1, 1),
    )
    valid = (mode_norms > 0.5) & (residuals < 5e-3) & (energies > 0.0)        # [...]
    e_pos = energies[valid]                                                   # [...] Scalar+
    m_pos = modes[valid]                                                      # [...] Fermion+[V]
    e_min = e_pos.min()                                                       # [] Scalar+
    ground_mask = e_pos < e_min + 0.05 * mass                                 # [...]
    exc_mask = (e_pos >= e_min + 0.12 * mass) & (e_pos < 0.96 * mass)         # [...]
    ground_shell = m_pos[ground_mask]                                         # [...] Fermion+[V]
    exc_energies = e_pos[exc_mask]                                            # [...] Scalar+
    exc_modes = m_pos[exc_mask]                                               # [...] Fermion+[V]

    # Pick the circular equatorial 2p shell (both senses) with strongest dipole coupling to the 1s shell.
    best_sigma = -1.0 * core.mv.scalar()                                      # [] Scalar+
    initial_electron = ground_shell[0]                                        # Fermion+[V]
    for anchor in range(len(exc_energies)):
        shell_mask = (exc_energies - exc_energies[anchor]).abs() < 0.02 * mass
        shell_modes = exc_modes[shell_mask]
        for chirality in (1, -1):
            candidate, sigma_max = core.align_orbiting_superposition(
                ground_shell, shell_modes, cubical, lengths, chirality, 0.72, 0.69,
            )
            if sigma_max > best_sigma:
                best_sigma = sigma_max
                initial_electron = candidate
    return mass_field, potential, initial_electron


def baryon_torus_scene(
    cubical: Cubical,
    lengths: tuple[float, ...],
    mass: float,
) -> tuple[core.MassVector, core.Scalar, core.Fermion]:
    """The returned triple holds a wound `B = +2` toroidal compact mass field, its topological
    baryon density, and a bound circulating chiral quark superposition."""
    n_seed = 12
    mass_field = skyrmion_mass_field(baryon_number_scene, cubical, lengths, baryon_torus_radius, np.pi)
    grad_mass = numerical.spectral_gradient(mass_field, cubical, lengths)     # [3] MassVector+[V]
    b_density = core.baryon_density(mass_field, grad_mass)                    # Scalar+[V]

    init_modes = sector_seed_modes(cubical, n_seed, 7, single_flavour=False)  # [n_seed] Fermion+[V]
    energies, modes, residuals, mode_norms = core.solve_compactified_modes(
        mass_field, mass, cubical, lengths, zero_potential, init_modes, 0.0, 10, 5e-4, 80, False, (1, 1, 1),
    )
    valid = (mode_norms > 0.5) & (residuals < 5e-3)                           # [...]
    e_valid = energies[valid]                                                 # [...] Scalar+
    m_valid = modes[valid]                                                    # [...] Fermion+[V]
    val_anchor = int(e_valid.abs().argmin())
    val_mask = (e_valid - e_valid[val_anchor]).abs() < 0.03 * mass            # [...]
    exc_mask = ((e_valid - e_valid[val_anchor]).abs() > 0.25 * mass) & (e_valid.abs() < 0.85 * mass)
    exc_energies = e_valid[exc_mask]                                          # [...] Scalar+
    exc_modes = m_valid[exc_mask]                                             # [...] Fermion+[V]
    exc_anchor = int(exc_energies.abs().argmin())
    exc_shell = exc_modes[(exc_energies - exc_energies[exc_anchor]).abs() < 0.03 * mass]
    initial_quark, _ = core.align_orbiting_superposition(
        m_valid[val_mask], exc_shell, cubical, lengths, 1, 0.76, 0.65,
    )                                                                         # Fermion+[V]
    return mass_field, b_density, initial_quark


def spectral_flow_sweep(
    cubical: Cubical,
    lengths: tuple[float, ...],
    mass: float,
    radii: np.ndarray,
) -> tuple[np.ndarray, core.Scalar, core.Scalar, core.Scalar, core.Scalar, core.Scalar, core.Scalar, core.Scalar]:
    """This radius sweep evaluates bound levels across `M R` for `B = +1`, its `B = -1` spatial
    mirror, a topologically trivial `B = 0` pion lump, and the seven-dimensional chiral-quark benchmark."""
    n_b1_modes = 12
    mr_values = mass * radii                                                  # [n_radii]
    # Sweep one topological branch at a time so each compiled XLA solver graph is reused across all radii.
    n_b1_fields = [skyrmion_mass_field(1, cubical, lengths, float(radius), np.pi) for radius in radii]

    warm_b1 = sector_seed_modes(cubical, n_b1_modes, 7, single_flavour=False)  # [n_b1_modes] Fermion+[V]
    b1_valence, b1_excited = [], []
    for n_b1 in n_b1_fields:
        e1_raw, m1_raw, r1, mn1 = core.solve_compactified_modes(
            n_b1, mass, cubical, lengths, zero_potential, warm_b1, 0.0, 8, 5e-4, 80, False, (1, 1, 1),
        )
        valid1 = (mn1 > 0.5) & (r1 < 5e-3)                                    # [...]
        ord1 = where(valid1, e1_raw.abs(), 1e9 * core.mv.scalar()).argsort()  # [...]
        warm_b1 = m1_raw[ord1[:n_b1_modes]]                                   # [n_b1_modes] Fermion+[V]
        e1 = e1_raw[valid1] / mass                                            # [...] Scalar+
        e1 = e1[e1.argsort()]                                                 # [...] Scalar+
        gaps = (e1[1:] - e1[:-1]).abs() > 0.03                                # [...]
        splits = np.concatenate(([0], np.flatnonzero(gaps) + 1, [len(e1)]))
        # Each quantum state spans a two-real-dimensional (u, chiral_phase(u)) phase plane.
        singlets = [
            e1[s:e].mean() for s, e in zip(splits[:-1], splits[1:])
            if (e - s) == 2 and e1[s:e].mean().abs() < 0.99
        ]
        if singlets:
            singlet_vals = stack(singlets)                                    # [...] Scalar+
            val = singlet_vals[int(singlet_vals.abs().argmin())]              # [] Scalar+
        else:
            val = e1[int(e1.abs().argmin())]                                  # [] Scalar+
        multiplets = [
            e1[s:e].mean() for s, e in zip(splits[:-1], splits[1:])
            if (e - s) >= 4 and e1[s:e].mean().abs() < 0.99
        ]
        below = [ev for ev in multiplets if ev < val - 0.04]
        exc = below[-1] if below else -1.0 * core.mv.scalar()
        b1_valence.append(val)
        b1_excited.append(exc)

    # Spatial x-mirror B = -1 Skyrmion and topologically trivial B = 0 lump share one 4-mode solver graph.
    warm_bm1 = sector_seed_modes(cubical, 4, 7, single_flavour=False)         # [4] Fermion+[V]
    bm1_valence = []
    for radius in radii:
        n_bm1 = skyrmion_mass_field(-1, cubical, lengths, float(radius), np.pi)
        em1_raw, mm1_raw, rm1, mnm1 = core.solve_compactified_modes(
            n_bm1, mass, cubical, lengths, zero_potential, warm_bm1, 0.0, 2, 5e-4, 80, False, (1, 1, 1),
        )
        valid_m1 = (mnm1 > 0.5) & (rm1 < 5e-3)
        ord_m1 = where(valid_m1, em1_raw.abs(), 1e9 * core.mv.scalar()).argsort()
        warm_bm1 = mm1_raw[ord_m1[:4]]
        em1 = em1_raw[valid_m1] / mass
        bm1_valence.append(em1[int(em1.abs().argmin())])

    warm_b0 = sector_seed_modes(cubical, 4, 7, single_flavour=False)          # [4] Fermion+[V]
    b0_upper, b0_lower = [], []
    for radius in radii:
        n_b0 = skyrmion_mass_field(0, cubical, lengths, float(radius), np.pi)
        e0_raw, m0_raw, r0_res, mn0 = core.solve_compactified_modes(
            n_b0, mass, cubical, lengths, zero_potential, warm_b0, 0.0, 2, 5e-4, 80, False, (1, 1, 1),
        )
        valid_0 = (mn0 > 0.5) & (r0_res < 5e-3)
        ord_0 = where(valid_0, e0_raw.abs(), 1e9 * core.mv.scalar()).argsort()
        warm_b0 = m0_raw[ord_0[:4]]
        e0 = e0_raw[valid_0] / mass
        pos0 = e0 > 0.0
        neg0 = e0 < 0.0
        b0_upper.append(e0[pos0].min() if np.any(pos0) else 1.0 * core.mv.scalar())
        b0_lower.append(e0[neg0].max() if np.any(neg0) else -1.0 * core.mv.scalar())

    # Independent 7D classic two-flavour chiral-quark reference on the same B = +1 fields.
    warm_ref = reference_seed_modes(cubical, 4, 7)                            # [4] RefQuark+[V]
    ref_b1_valence = []
    for n_b1, val in zip(n_b1_fields, b1_valence):
        ref_raw, m_ref, r_ref, mn_ref = core.solve_reference_chiral_quarks(
            n_b1, mass, cubical, lengths, warm_ref, 2, 5e-4, 80,
        )
        valid_r = (mn_ref > 0.5) & (r_ref < 5e-3)
        ord_r = where(valid_r, ref_raw.abs(), 1e9 * core.mv.scalar()).argsort()
        warm_ref = m_ref[ord_r[:4]]
        e_ref = ref_raw[valid_r] / mass
        ref_b1_valence.append(e_ref[int((e_ref - val).abs().argmin())])

    b1_arr = stack(b1_valence)                                                # [n_radii] Scalar+
    cross_idx = int(np.flatnonzero((b1_arr[:-1] * b1_arr[1:]) <= 0.0)[0])
    y0, y1 = b1_arr[cross_idx], b1_arr[cross_idx + 1]                         # [] Scalar+, [] Scalar+
    mr_crossing = mr_values[cross_idx] + (-y0) * (mr_values[cross_idx + 1] - mr_values[cross_idx]) / (y1 - y0)
    return (
        mr_values,
        b1_arr,
        stack(b1_excited),
        stack(bm1_valence),
        stack(b0_upper),
        stack(b0_lower),
        stack(ref_b1_valence),
        mr_crossing,
    )


def unitary_comparison_run(
    cubical: Cubical,
    lengths: tuple[float, ...],
    mass: float,
    electron_mass_field: core.MassVector,
    electron_potential: core.SpacetimeVector,
    initial_electron: core.Fermion,
    baryon_mass_field: core.MassVector,
    initial_quark: core.Fermion,
    n_steps: int,
    duration: float,
    n_substeps: int,
) -> Iterator[core.Fermion]:
    """Yields batched `[2] Fermion+[V]` states evolved side by side through the compactified-mass
    staggered leapfrog propagator for the bound electron (`n = s`) and the `B = +2` chiral quark."""
    zero_pot_3d = 0.0 * electron_potential                                    # SpacetimeVector+[V]
    paired_states = stack((initial_electron, initial_quark), axis=0)          # [2] Fermion+[V]
    paired_mass = stack((electron_mass_field, baryon_mass_field), axis=0)     # [2] MassVector+[V]
    paired_potential = stack((electron_potential, zero_pot_3d), axis=0)       # [2] SpacetimeVector+[V]
    return core.evolve_states(
        paired_states, paired_mass, mass, paired_potential, cubical, lengths, n_steps, duration, n_substeps,
    )


def dispersion_relation() -> core.Scalar:
    """The free fermion energy is evaluated for each momentum in `relation_momenta` along `travel`
    and each direction in `mass_directions` (`[n_directions, n_momenta] Scalar+`)."""
    momenta = relation_momenta * travel                                       # [n_momenta] SpacetimeVector+
    fermion = core.mv.scalar() * np.ones((len(mass_directions), len(relation_momenta)))  # [n_directions, n_momenta] Fermion+
    for _ in range(2):
        # A free fermion's phase turns in the charge plane from the left by its momentum per unit length.
        derivative = momenta * (core.charge_plane * fermion)                  # [n_directions, n_momenta] OddFermion+
        fermion = core.compactified_generator(mass_directions[:, None], relation_mass, fermion, derivative, zero_potential)
    return (-fermion.select[0]).square_root()


def main() -> None:
    import matplotlib.pyplot as plt

    from examples.standard_model.compactified_mass import render
    from examples.util.animation import save_figure

    energies = dispersion_relation()                                          # [n_directions, n_momenta] Scalar+
    relation_fig = render.relation_figure(relation_momenta, energies, relation_mass)
    save_figure(relation_fig, "compactified_mass_relation")
    plt.close(relation_fig)

    # The levels of a quark as a Skyrmion in the mass's direction grows, against the classic seven-dimensional model.
    cubical = Cubical.torus((n_grid, n_grid, n_grid))
    mr_values, b1_val, b1_exc, bm1_val, b0_up, b0_lo, ref_val, mr_cross = spectral_flow_sweep(
        cubical, box_lengths, fermion_mass, sweep_radii,
    )
    flow_fig = render.spectral_flow_figure(mr_values, b1_val, b1_exc, bm1_val, b0_up, b0_lo, ref_val, mr_cross)
    save_figure(flow_fig, "compactified_mass_spectral_flow")
    plt.close(flow_fig)

    # checks
    # Whatever the direction of the mass, a free fermion's squared energy equals its squared momentum plus squared mass.
    assert ((energies ** 2 - relation_momenta ** 2 - relation_mass ** 2).abs() < 1e-12).all()
    assert ((b1_val - ref_val).abs().max()) < 1e-4
    assert ((b1_val + bm1_val).abs().max()) < 1e-4
    assert (b0_up > 0.7).all() and (b0_lo < -0.7).all()
    assert 1.80 < mr_cross < 2.05


def film() -> None:
    from examples.standard_model.compactified_mass import render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation

    # An electron in a well and a quark in a wound mass direction, stepped side by side by one operator.
    cubical = Cubical.torus((n_grid, n_grid, n_grid))
    volume = core.cell_volume(cubical, box_lengths)
    e_mass, e_pot, e_init = electron_well_scene(cubical, box_lengths, fermion_mass)
    b_mass, b_dens, q_init = baryon_torus_scene(cubical, box_lengths, fermion_mass)
    drawn = []

    def recorded() -> Iterator[core.Fermion]:
        for pair in unitary_comparison_run(
            cubical, box_lengths, fermion_mass, e_mass, e_pot, e_init, b_mass, q_init,
            n_frames, total_time, n_substeps,
        ):
            drawn.append(pair)
            yield pair

    frames = render.electron_to_baryon_frames(cubical, stack((e_mass, b_mass), axis=0), recorded(), box_half, panel_px)
    save_animation(frames, "compactified_mass_electron_to_baryon", SMOOTH_DURATION_MS, colors=n_animation_colours)

    # checks
    b_charge = b_dens.sites.sum() * volume                                    # [] Scalar+
    assert (b_charge - baryon_number_scene).abs() < 0.15
    # Both the electron and the quark preserve their probability norm over the run.
    rho_first = (core.fermion_duality(drawn[0]) & drawn[0]).select[0]         # [2] Scalar+[V]
    rho_last = (core.fermion_duality(drawn[-1]) & drawn[-1]).select[0]        # [2] Scalar+[V]
    assert ((rho_last[0].sites.sum() - rho_first[0].sites.sum()) * volume).abs() < 1e-4
    assert ((rho_last[1].sites.sum() - rho_first[1].sites.sum()) * volume).abs() < 1e-4


if __name__ == "__main__":
    import sys

    film() if sys.argv[1:] == ["film"] else main()
