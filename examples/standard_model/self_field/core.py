"""Three-dimensional staggered Dirac electron in an external well coupled to its own dynamical electromagnetic
field on a periodic cubical torus, strictly in `float32` on GPU.

The electron is modelled as a graded `MultiChain` of even elements of `t- s+ a+` over all four cell grades
(vertices, edges, faces, cubes) of a three-dimensional `Cubical` torus. Charge turns states in the internal plane
`sa`, so the edge vector potential `A` enters the coboundary as per-edge phase rotors `(charge * spacing * A * sa).exp()`.
Subtracting the metric adjugate gives the skew-adjoint spatial Dirac operator, and the variational derivative of the
electron energy with respect to `A` yields the exact discrete Noether edge current.

Because `d[1] * d[0] == 0` on the three-dimensional cubical complex, stepping Maxwell's edge electric field `E` and
face magnetic field `B` by a symplectic Strang-split Yee leapfrog coupled to a unitary Cayley implicit-midpoint step
for the electron conserves electron norm, preserves discrete three-dimensional Gauss's law at every vertex after a
single initial Poisson solve, and conserves total electron plus electromagnetic energy in a closed cavity. Static
self-consistent equilibria `(psi, phi_self, A_self)` solve the coupled Hartree–Dirac and magnetostatic Poisson
equations, separating electrostatic self-repulsion (`+alpha / R`) from magnetic current self-pinch
(`-alpha * (v/c)^2 / R`), while open-rim dynamical runs isolate Larmor radiation reaction and reactive self-field
frequency shifts in both full-field and transverse-only (radiation gauge) modes.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from examples.standard_model.self_field import numerical
from examples.util import staggered
from numga import Algebra, where
from numga.backend.jax import JaxContext
from numga.chains import ChainMap, MultiChain
from numga.topology import Cubical

# Three-dimensional space for cell middles and radial wells, strictly float32.
space = Algebra("x+y+z+")
smv = JaxContext(space, np.float32).multivector
SpacePoint = space.gatype.antivector()                                        # Antivector-

# Internal time-and-mass algebra `t- s+ a+` strictly in float32: mass multiplies by `s`, charge turns in `sa`.
ga = Algebra("t-s+a+")
ctx = JaxContext(ga, np.float32)
mv = ctx.multivector
Scalar = ga.gatype.scalar()                                                   # Scalar+
Electron = ga.gatype.even()                                                   # Even+

# Positive-definite internal metric pairing `(electron_metric(e) & e).select[0] == ||e||^2`.
electron_metric = (mv.t >> Electron).dual_inverse()                           # [] Electron- <- Electron+
electron_metric_inv = electron_metric.inverse()                               # [] Electron+ <- Electron-
# Internal parity separating the two identical staggered copies on the cubical torus.
rest_parity = -(mv.tsa * Electron * mv.s)                                     # [] Electron+ <- Electron+

State = tuple[MultiChain, Scalar, Scalar]


# --- geometry and wells ---------------------------------------------------------------
def periodic_displacements(displacements: SpacePoint, box: SpacePoint) -> SpacePoint:
    """Periodic displacements on the 3D torus spanned by `box`, wrapped into `[-L/2, L/2)` along each axis."""
    for axis in (smv.x, smv.y, smv.z):
        side = axis & box                                                     # [] Scalar+
        across = 0 * displacements + side * axis.dual()                       # [...] SpacePoint-
        displacements = displacements + where((axis & displacements) < -0.5 * side, across, 0 * displacements)
        displacements = displacements - where((axis & displacements) >= 0.5 * side, across, 0 * displacements)
    return displacements


def cell_middles(cubical: Cubical, spacing: float) -> tuple[SpacePoint, ...]:
    """Midpoint positions (`SpacePoint-[N[k]]` per grade) of vertices, edges, faces, and cubes on `cubical`."""
    middles = []
    for grade, count in enumerate(cubical.n_elements):
        spans = staggered.cell_kinds(cubical, grade)[np.arange(count) // cubical.n_vertices]   # [N[grade], 3]
        steps = cubical.coordinates[cubical.anchors[grade]] + 0.5 * spans - np.asarray(cubical.shape) // 2
        middles.append(smv.vector((spacing * steps).astype(np.float32)).dual().field())
    return tuple(middles)


def harmonic_well(
    cubical: Cubical,
    spacing: float,
    mass: float,
    omega: float,
    voltage_cap: float,
) -> MultiChain:
    """Capped 3D harmonic electric potential well `min(0.5 * mass * omega^2 * r^2, voltage_cap * mass)` on all cell grades."""
    middles = cell_middles(cubical, spacing)
    box = smv.vector((np.asarray(cubical.shape, dtype=np.float32) * np.float32(spacing))).dual()
    cap = float(voltage_cap * mass)
    k_half = float(0.5 * mass * omega * omega)

    def dip(middle: SpacePoint) -> Scalar:
        v = k_half * periodic_displacements(middle, box).antinorm().squared()
        return ctx.include_from_algebra(where(v < cap, v, 0 * v + cap))

    return MultiChain(*(dip(middle) for middle in middles))


def double_well(
    cubical: Cubical,
    spacing: float,
    mass: float,
    omega: float,
    half_sep: float,
    voltage_cap: float,
) -> MultiChain:
    """Symmetric 3D double harmonic potential well `min(V(r + d*x), V(r - d*x), cap)` with minima at `x = +-half_sep`."""
    middles = cell_middles(cubical, spacing)
    box = smv.vector((np.asarray(cubical.shape, dtype=np.float32) * np.float32(spacing))).dual()
    cap = float(voltage_cap * mass)
    k_half = float(0.5 * mass * omega * omega)
    offset = float(half_sep) * smv.x.dual()

    def dip(middle: SpacePoint) -> Scalar:
        v_left = k_half * periodic_displacements(middle + offset, box).antinorm().squared()
        v_right = k_half * periodic_displacements(middle - offset, box).antinorm().squared()
        v = where(v_left < v_right, v_left, v_right)
        return ctx.include_from_algebra(where(v < cap, v, 0 * v + cap))

    return MultiChain(*(dip(middle) for middle in middles))


def coulomb_well(
    cubical: Cubical,
    spacing: float,
    z_charge: float,
    r_soft: float,
) -> MultiChain:
    """Anharmonic 3D softened Coulomb potential well `Z / r_0 - Z / sqrt(r^2 + r_0^2) >= 0` whose unequal
    shell spacing detunes upward `2p -> 3d/2s` self-absorption so the `2p -> 1s` transition stays two-state."""
    middles = cell_middles(cubical, spacing)
    box = smv.vector((np.asarray(cubical.shape, dtype=np.float32) * np.float32(spacing))).dual()
    v_off = float(z_charge / r_soft)
    r0_sq = float(r_soft * r_soft)
    return MultiChain(*(
        v_off - float(z_charge) / numerical.scalar_sqrt(
            ctx.include_from_algebra(periodic_displacements(middle, box).antinorm().squared()) + r0_sq
        )
        for middle in middles
    ))


def radial_sponge(
    cubical: Cubical,
    spacing: float,
    inner_radius: float,
    strength: float,
) -> Scalar:
    """Smooth cubic outer-rim conductivity profile `Scalar+[E]` absorbing outgoing 3D electromagnetic radiation."""
    edge_middles = cell_middles(cubical, spacing)[1]
    box = smv.vector((np.asarray(cubical.shape, dtype=np.float32) * spacing).astype(np.float32)).dual()
    r = periodic_displacements(edge_middles, box).antinorm()                  # Scalar+[E]
    outer_radius = float(0.5 * min(cubical.shape) * spacing)
    ramp = (r - inner_radius) / max(outer_radius - inner_radius, 1e-4)
    clamped = where(ramp > 0.0, where(ramp < 1.0, ramp, 0 * ramp + 1.0), 0 * ramp)
    return ctx.include_from_algebra(strength * clamped * clamped * clamped)


def external_magnetic_potential(
    cubical: Cubical,
    spacing: float,
    b0: float,
    flat_radius: float = 3.5,
    outer_radius: float = 5.8,
) -> Scalar:
    """Periodic symmetric-gauge vector potential `A_ext = 0.5 * b0 * (-y dx + x dy) * env(r)` (`Scalar+[E]`)
    producing an exact uniform magnetic field `B_z = b0` throughout `r <= flat_radius` and smoothly tapering
    to zero by `outer_radius` with zero periodic seam."""
    edge_middles = cell_middles(cubical, spacing)[1]
    box = smv.vector((np.asarray(cubical.shape, dtype=np.float32) * spacing).astype(np.float32)).dual()
    disp = periodic_displacements(edge_middles, box)
    x = smv.x & disp
    y = smv.y & disp
    r = disp.antinorm()
    u = (r - flat_radius) / max(outer_radius - flat_radius, 1e-4)
    u_c = where(u > 0.0, where(u < 1.0, u, 0 * u + 1.0), 0 * u)
    # Smooth C^2 quintic Hermite taper from 1 inside `flat_radius` to 0 at `outer_radius`.
    u2 = u_c * u_c
    u3 = u2 * u_c
    env = 1.0 - u3 * (10.0 - 15.0 * u_c + 6.0 * u2)

    spans = staggered.cell_kinds(cubical, 1)[np.arange(cubical.n_elements[1]) // cubical.n_vertices]
    edge_dir = smv.vector(spans.astype(np.float32)).dual().field()
    a_sym = (0.5 * float(b0)) * (-y * (smv.x & edge_dir) + x * (smv.y & edge_dir)) * env
    return ctx.include_from_algebra(a_sym)


def antenna_patch(
    cubical: Cubical,
    spacing: float,
    z_center: float,
    sigma_z: float,
    sigma_xy: float,
) -> Scalar:
    """Divergence-free `x`-polarized 3D boundary current sheet `Scalar+[E]` centred at `z = z_center`
    for launching multi-cycle free-space electromagnetic wave packets without violating discrete 3D Gauss's law."""
    edge_middles = cell_middles(cubical, spacing)[1]
    box = smv.vector((np.asarray(cubical.shape, dtype=np.float32) * spacing).astype(np.float32)).dual()
    disp = periodic_displacements(edge_middles, box)
    disp_z = periodic_displacements(edge_middles - float(z_center) * smv.z.dual(), box)
    x = smv.x & disp
    y = smv.y & disp
    dz = smv.z & disp_z
    env = (-0.5 * ((dz / sigma_z).squared() + (x / sigma_xy).squared() + (y / sigma_xy).squared())).exp()

    spans = staggered.cell_kinds(cubical, 1)[np.arange(cubical.n_elements[1]) // cubical.n_vertices]
    edge_dir = smv.vector(spans.astype(np.float32)).dual().field()
    pol_x = smv.x & edge_dir
    raw = ctx.include_from_algebra(env * pol_x)
    return numerical.transverse_edges_3d(cubical, spacing, raw)


def transverse_wave_packet(
    cubical: Cubical,
    spacing: float,
    pulse_energy: float,
    omega_pulse: float,
    z_center: float,
    sigma_z: float,
    sigma_xy: float,
) -> tuple[Scalar, Scalar]:
    """Divergence-free `+z`-travelling, `x`-polarized 3D Gaussian electromagnetic wave packet `(A_pulse, E_pulse)`
    with exact total electromagnetic energy `pulse_energy` and carrier frequency `omega_pulse`."""
    edge_middles = cell_middles(cubical, spacing)[1]
    box = smv.vector((np.asarray(cubical.shape, dtype=np.float32) * spacing).astype(np.float32)).dual()
    disp = periodic_displacements(edge_middles, box)
    disp_z = periodic_displacements(edge_middles - float(z_center) * smv.z.dual(), box)
    x = smv.x & disp
    y = smv.y & disp
    dz = smv.z & disp_z
    env = (-0.5 * ((dz / sigma_z).squared() + (x / sigma_xy).squared() + (y / sigma_xy).squared())).exp()

    spans = staggered.cell_kinds(cubical, 1)[np.arange(cubical.n_elements[1]) // cubical.n_vertices]
    edge_dir = smv.vector(spans.astype(np.float32)).dual().field()
    pol_x = smv.x & edge_dir

    # Discrete 1D Yee dispersion `sin(k_z * h / 2) = omega_p * h / 2` and group speed `v_g = cos(k_z * h / 2)`.
    k_z = float((2.0 / spacing) * np.arcsin(np.clip(0.5 * omega_pulse * spacing, -0.995, 0.995)))
    v_g = float(np.cos(0.5 * k_z * spacing))
    phase = ctx.include_from_algebra(k_z * dz)
    rotor = (phase.batch() * mv.sa).exp()
    cos_p = rotor.select[0].field()
    sin_p = (-mv.sa * rotor).select[0].field()

    amp_env = ctx.include_from_algebra(env * pol_x)
    dz_ga = ctx.include_from_algebra(dz)
    a_raw = amp_env * cos_p
    e_raw = -amp_env * (float(omega_pulse) * sin_p + float(v_g / (sigma_z ** 2)) * dz_ga * cos_p)
    a_tr = numerical.transverse_edges_3d(cubical, spacing, a_raw)
    e_tr = numerical.transverse_edges_3d(cubical, spacing, e_raw)

    b_tr = (cubical.d[1] * a_tr) / float(spacing)
    em_energy = (0.5 * (spacing ** 3)) * (e_tr.squared().sites.sum() + b_tr.squared().sites.sum())
    scale = numerical.scalar_sqrt(mv.scalar(np.array([pulse_energy], dtype=np.float32)) / em_energy)
    return scale * a_tr, scale * e_tr


# --- algebra and operators ------------------------------------------------------------
def inner(left: MultiChain, right: MultiChain) -> Scalar:
    """Positive-definite real inner product `<left, right>` summed across all four 3D cell grades."""
    return sum(
        (electron_metric(a) & b).select[0].sites.sum()
        for (_, a), (_, b) in zip(left.items(), right.items())
    )


def normalize(electron: MultiChain) -> MultiChain:
    """Unit-norm 3D `MultiChain` electron state (`inner(e, e) == 1`)."""
    norm = numerical.scalar_sqrt(inner(electron, electron))
    return electron.map(lambda c: c / norm)


def project_copy(electron: MultiChain) -> MultiChain:
    """Projects a 3D staggered electron onto the `+1` copy of `rest_parity` (decoupled from the `-1` copy)."""
    return electron.map(lambda c: 0.5 * (c + rest_parity(c)))


def cell_densities(electron: MultiChain) -> MultiChain:
    """Per-cell probability density `||electron||^2` across vertices, edges, faces, and cubes."""
    return electron.map(lambda c: (electron_metric(c) & c).select[0])


def vertex_probability(cubical: Cubical, electron: MultiChain) -> Scalar:
    """Anchor-lumped vertex probability (`sum_V == ||electron||^2`) matching exact discrete Noether continuity."""
    return cubical.anchor.adjugate()(cell_densities(electron))[0]


def charge_density(cubical: Cubical, spacing: float, charge: float, electron: MultiChain) -> Scalar:
    """Anchor-lumped 3D vertex charge density `rho` (`sum_V rho * spacing^3 == charge * ||electron||^2`)."""
    return (charge / (spacing ** 3)) * vertex_probability(cubical, electron)


def lift_vertex_potential(cubical: Cubical, phi_vertex: Scalar) -> MultiChain:
    """Lifts a vertex scalar potential `phi_vertex` onto all four cell grades via `cubical.anchor` (exact dual of
    anchor-lumped charge density)."""
    return cubical.anchor(MultiChain(phi_vertex))


def rms_radius(cubical: Cubical, spacing: float, electron: MultiChain) -> Scalar:
    """Root-mean-square orbital radius `<r^2>^(1/2)` evaluated across all four 3D cell grades."""
    middles = cell_middles(cubical, spacing)
    box = smv.vector((np.asarray(cubical.shape, dtype=np.float32) * spacing).astype(np.float32)).dual()
    dens = cell_densities(electron)
    r2_sum = sum(
        (ctx.include_from_algebra(periodic_displacements(mid, box).antinorm().squared()) * d).sites.sum()
        for mid, (_, d) in zip(middles, dens.items())
    )
    norm2 = inner(electron, electron)
    return numerical.scalar_sqrt(r2_sum / norm2)


def dipole_x(cubical: Cubical, spacing: float, electron: MultiChain) -> Scalar:
    """Expectation value `<x>` of the 3D electron centroid along the `x` axis."""
    middles = cell_middles(cubical, spacing)
    box = smv.vector((np.asarray(cubical.shape, dtype=np.float32) * np.float32(spacing))).dual()
    dens = cell_densities(electron)
    x_sum = sum(
        (ctx.include_from_algebra(smv.x & periodic_displacements(mid, box)) * d).sites.sum()
        for mid, (_, d) in zip(middles, dens.items())
    )
    return x_sum / inner(electron, electron)


def hamiltonian_action(
    cubical: Cubical,
    spacing: float,
    mass: float,
    well: MultiChain,
    charge: float,
    potential: Scalar,
    electron: MultiChain,
) -> tuple[MultiChain, Scalar]:
    """Applies the 3D gauged staggered Dirac Hamiltonian `H(A, well)` and returns `(H(electron), J_3d)` where
    `J_3d` (`Scalar+[E]`) is the exact variational Noether current density satisfying discrete 3D continuity."""
    links = ((charge * spacing) * potential.batch() * mv.sa).exp()            # [E] Rotor+
    transport = links * Electron                                              # [E] Electron+ <- Electron+
    covariant = ChainMap.coboundary(cubical, transport)
    codifferential = electron_metric_inv(electron_metric(covariant).adjugate())
    dirac = (covariant - codifferential) / spacing
    mass_op = ChainMap.parity(cubical.n_elements) * (mv.tsa * Electron * (mass * mv.s))
    h_psi = (mv.sa * dirac - mass_op)(electron) + well * electron
    edge_flux = ChainMap.coboundary_edge_pairing(cubical, electron_metric(electron), electron, transport).select[0]
    current = (2.0 * charge / (spacing ** 3)) * edge_flux                     # Scalar+[E]
    return h_psi, current


def initial_electric(cubical: Cubical, spacing: float, charge: float, electron: MultiChain) -> Scalar:
    """Static electrostatic edge field `E = -d0 * phi / spacing` satisfying exact 3D Gauss's law for `electron`."""
    rho = charge_density(cubical, spacing, charge, electron)
    phi = numerical.vertex_poisson_3d(cubical, spacing, rho)
    return -(cubical.d[0] * phi) / spacing


def enclosed_charge(cubical: Cubical, spacing: float, electric: Scalar) -> Scalar:
    """Discrete 3D vertex charge density read from the divergence `-(d0^T * E) / spacing`."""
    return -(cubical.d[0].adjugate() * electric) / spacing


def to_coulomb_gauge(
    cubical: Cubical,
    spacing: float,
    charge: float,
    electron: MultiChain,
    potential: Scalar,
) -> MultiChain:
    """Gauge-transforms a temporal-gauge state `(electron, potential)` into Coulomb gauge (`d0^T * A == 0`)
    by unwinding the longitudinal edge potential `A_long = d0 * chi / spacing`."""
    if charge == 0.0:
        return electron
    div_a = (cubical.d[0].adjugate() * potential) / spacing
    chi = numerical.vertex_poisson_3d(cubical, spacing, div_a)
    lifted = lift_vertex_potential(cubical, chi)
    return MultiChain(*(
        ((charge * c.batch() * mv.sa).exp() * e.batch()).field()
        for (_, c), (_, e) in zip(lifted.items(), electron.items())
    ))


def energies(
    cubical: Cubical,
    spacing: float,
    mass: float,
    well: MultiChain,
    charge: float,
    state: State,
) -> tuple[Scalar, Scalar, Scalar]:
    """Returns `(electron_energy, electric_energy, magnetic_energy)` in 3D (`0.5 * spacing^3 * sum(|E|^2, |B|^2)`)."""
    electron, potential, electric = state
    h_psi, _ = hamiltonian_action(cubical, spacing, mass, well, charge, potential, electron)
    e_elec = inner(electron, h_psi)
    magnetic = (cubical.d[1] * potential) / spacing                           # Scalar+[F]
    vol = 0.5 * (spacing ** 3)
    e_e = vol * electric.squared().sites.sum()
    e_b = vol * magnetic.squared().sites.sum()
    return e_elec, e_e, e_b


# --- folded-spectrum 3D bound-state solver (float32 GPU matvecs + float64 k x k CPU eigh) ---
def make_bound_mode_solver(cubical: Cubical, spacing: float):
    """Builds a once-compiled `float32` GPU folded-spectrum LOBPCG solver for 3D bound states of `H(mass, well, A)`
    near `target_energy`, building the gauged Dirac operator once per call and keeping a fixed batch size `k` so
    XLA compiles only once."""
    parity_mass = ChainMap.parity(cubical.n_elements) * (mv.tsa * Electron * mv.s)
    inv_h = 1.0 / spacing

    def build_dirac(charge: Scalar, potential: Scalar) -> ChainMap:
        links = ((charge * spacing) * potential.batch() * mv.sa).exp()
        transport = links * Electron
        covariant = ChainMap.coboundary(cubical, transport)
        codifferential = electron_metric_inv(electron_metric(covariant).adjugate())
        return (covariant - codifferential) * inv_h

    @jax.jit
    def batch_h(block: MultiChain, mass_s: Scalar, well: MultiChain, charge: Scalar, potential: Scalar) -> MultiChain:
        dirac = build_dirac(charge, potential)
        return jax.vmap(lambda psi: project_copy(mv.sa * dirac(psi) - mass_s * parity_mass(psi) + well * psi))(block)

    @jax.jit
    def batch_folded(
        block: MultiChain,
        mass_s: Scalar,
        well: MultiChain,
        charge: Scalar,
        potential: Scalar,
        shift: Scalar,
    ) -> MultiChain:
        dirac = build_dirac(charge, potential)

        def apply_one(psi: MultiChain) -> MultiChain:
            h1 = project_copy(mv.sa * dirac(psi) - mass_s * parity_mass(psi) + well * psi) - shift * psi
            return project_copy(mv.sa * dirac(h1) - mass_s * parity_mass(h1) + well * h1) - shift * h1

        return jax.vmap(apply_one)(block)

    @jax.jit
    def combine_block(block: MultiChain, coeffs: jax.Array) -> MultiChain:
        combined = numerical.mix_block(block, coeffs)
        norms = jax.vmap(lambda x: numerical.scalar_sqrt(inner(x, x)))(combined)
        inv_norms = where(norms > 1e-7, 1.0 / norms, 0.0 * norms)
        return numerical.scale_block(combined, inv_norms)

    middles = cell_middles(cubical, spacing)
    box = smv.vector((np.asarray(cubical.shape, dtype=np.float32) * spacing).astype(np.float32)).dual()
    sigma = 0.22 * min(cubical.shape) * spacing
    envelopes = [
        ctx.include_from_algebra((-0.5 * (periodic_displacements(mid, box).antinorm() / sigma).squared()).exp())
        for mid in middles
    ]

    @jax.jit
    def batch_current(psi: MultiChain, charge: Scalar, potential: Scalar) -> Scalar:
        links = ((charge * spacing) * potential.batch() * mv.sa).exp()
        transport = links * Electron
        edge_flux = ChainMap.coboundary_edge_pairing(cubical, electron_metric(psi), psi, transport).select[0]
        return (2.0 * charge / (spacing ** 3)) * edge_flux

    @jax.jit
    def single_h(psi: MultiChain, mass_s: Scalar, well: MultiChain, charge: Scalar, potential: Scalar) -> MultiChain:
        dirac = build_dirac(charge, potential)
        return project_copy(mv.sa * dirac(psi) - mass_s * parity_mass(psi) + well * psi)

    def solve(
        mass: float,
        well: MultiChain,
        charge: float,
        potential: Scalar,
        target_energy: float,
        n_modes: int,
        n_iters: int,
        seed: int,
        initial_basis: list[MultiChain] | None,
        block_size: int,
    ) -> tuple[np.ndarray, list[MultiChain]]:
        k = max(block_size, n_modes + 4)
        rng = np.random.default_rng(seed)

        def random_state() -> MultiChain:
            chains = []
            for env, count in zip(envelopes, cubical.n_elements):
                raw = rng.standard_normal((count, 4)).astype(np.float32)
                chains.append(env * mv(Electron, raw).field())
            return normalize(project_copy(MultiChain(*chains)))

        if initial_basis is not None:
            basis_list = [normalize(project_copy(s)) for s in initial_basis[:k]]
            while len(basis_list) < k:
                basis_list.append(random_state())
        else:
            basis_list = [random_state() for _ in range(k)]

        m_arr = mv.scalar(np.array([mass], dtype=np.float32))
        q_arr = mv.scalar(np.array([charge], dtype=np.float32))
        shift_arr = mv.scalar(np.array([target_energy], dtype=np.float32))
        basis = numerical.stack_chains(basis_list)
        prev_p: MultiChain | None = None

        for _ in range(n_iters):
            a_basis = batch_folded(basis, m_arr, well, q_arr, potential, shift_arr)
            lams = jax.vmap(inner)(basis, a_basis)
            resid = a_basis - numerical.scale_block(basis, lams)
            r_norms = jax.vmap(lambda x: numerical.scalar_sqrt(inner(x, x)))(resid)
            inv_r = where(r_norms > 1e-7, 1.0 / r_norms, 0.0 * r_norms)
            resid = numerical.scale_block(resid, inv_r)
            a_resid = batch_folded(resid, m_arr, well, q_arr, potential, shift_arr)

            if prev_p is not None:
                a_prev = batch_folded(prev_p, m_arr, well, q_arr, potential, shift_arr)
                trial = numerical.concat_chains([basis, resid, prev_p])
                a_trial = numerical.concat_chains([a_basis, a_resid, a_prev])
            else:
                trial = numerical.concat_chains([basis, resid])
                a_trial = numerical.concat_chains([a_basis, a_resid])

            g_mat = np.asarray(numerical.block_gram(trial, trial), dtype=np.float64)
            a_mat = np.asarray(numerical.block_gram(trial, a_trial), dtype=np.float64)
            _, vecs = numerical.subspace_eigh(a_mat, g_mat)
            c_keep = vecs[:, :k].astype(np.float32)
            # Keep fixed block size `k` for `prev_p` so `batch_folded` compiles only once.
            c_p = c_keep.copy()
            c_p[:k, :] = 0.0
            basis = combine_block(trial, jnp.asarray(c_keep))
            prev_p = combine_block(trial, jnp.asarray(c_p))

        # Final Rayleigh–Ritz directly on H to sort positive-energy bound modes cleanly above `mass`.
        h_basis = batch_h(basis, m_arr, well, q_arr, potential)
        g_mat = np.asarray(numerical.block_gram(basis, basis), dtype=np.float64)
        h_mat = np.asarray(numerical.block_gram(basis, h_basis), dtype=np.float64)
        eigs, vecs = numerical.subspace_eigh(h_mat, g_mat)
        pos = np.flatnonzero(eigs > 0.9 * mass)
        pick = pos[:n_modes]
        final_block = combine_block(basis, jnp.asarray(vecs[:, pick].astype(np.float32)))
        return eigs[pick], numerical.unstack_chains(final_block, len(pick))

    solve.current = batch_current
    solve.apply_h = single_h
    return solve


def find_bound_modes(
    cubical: Cubical,
    spacing: float,
    mass: float,
    well: MultiChain,
    charge: float,
    potential: Scalar,
    target_energy: float,
    n_modes: int,
    n_iters: int,
    seed: int,
    initial_basis: list[MultiChain] | None,
    block_size: int,
) -> tuple[np.ndarray, list[MultiChain]]:
    """The lowest `n_modes` positive-energy bound eigenstates near `target_energy`."""
    solver = make_bound_mode_solver(cubical, spacing)
    return solver(mass, well, charge, potential, target_energy, n_modes, n_iters, seed, initial_basis, block_size)


# --- static self-consistent 3D Hartree-Dirac + magnetostatic solver -------------------
def solve_self_consistent(
    cubical: Cubical,
    spacing: float,
    mass: float,
    well: MultiChain,
    alpha: float,
    target_energy: float,
    mode_index: int,
    n_outer: int,
    mixing: float,
    include_electric: bool,
    include_magnetic: bool,
    seed_modes: list[MultiChain] | None,
    solver,
) -> dict:
    """Self-consistent 3D stationary Maxwell-Dirac equilibrium `(psi, phi_self, A_self)` at coupling
    `alpha = charge^2 / (4 * pi)` for bound eigenmode `mode_index`."""
    if solver is None:
        solver = make_bound_mode_solver(cubical, spacing)
    charge = float(np.sqrt(4.0 * np.pi * alpha))
    V, E = cubical.n_elements[0], cubical.n_elements[1]
    phi_self = mv.scalar(np.zeros((V, 1), dtype=np.float32)).field()
    a_self = mv.scalar(np.zeros((E, 1), dtype=np.float32)).field()
    zero_e = mv.scalar(np.zeros((E, 1), dtype=np.float32)).field()
    n_modes = max(mode_index + 2, 12)

    basis = seed_modes
    e_mode = 0.0
    psi = None
    for outer in range(n_outer):
        total_well = well
        if include_electric and alpha > 0.0:
            total_well = well + charge * lift_vertex_potential(cubical, phi_self)
        pot = a_self if (include_magnetic and alpha > 0.0) else zero_e
        iters = 10 if (outer == 0 and basis is not None) else 6
        eigs, modes = solver(
            mass, total_well, charge, pot, target_energy, n_modes, iters, 11, basis, 24,
        )
        basis = modes
        psi = modes[mode_index]
        e_mode = float(eigs[mode_index])

        if alpha == 0.0:
            break
        rho = charge_density(cubical, spacing, charge, psi)
        phi_new = numerical.vertex_poisson_3d(cubical, spacing, rho)
        q_s = mv.scalar(np.array([charge], dtype=np.float32))
        current = solver.current(psi, q_s, pot)
        current_trans = numerical.transverse_edges_3d(cubical, spacing, current)
        a_new = numerical.edge_poisson_3d(cubical, spacing, current_trans)
        w = float(mixing)
        phi_self = (1.0 - w) * phi_self + w * phi_new
        a_self = (1.0 - w) * a_self + w * a_new

    assert psi is not None
    e_field = -(cubical.d[0] * phi_self) / spacing
    b_field = (cubical.d[1] * a_self) / spacing
    vol = 0.5 * (spacing ** 3)
    zero_s = mv.scalar(np.array([0.0], dtype=np.float32))
    e_elec_self = vol * e_field.squared().sites.sum() if include_electric else zero_s
    e_mag_self = -(vol * b_field.squared().sites.sum()) if include_magnetic else zero_s
    m_s = mv.scalar(np.array([mass], dtype=np.float32))
    q_s = mv.scalar(np.array([charge], dtype=np.float32))
    h0_psi = solver.apply_h(psi, m_s, well, q_s, a_self if include_magnetic else zero_e)
    e_total = inner(psi, h0_psi) + e_elec_self - e_mag_self
    return dict(
        alpha=alpha,
        charge=charge,
        psi=psi,
        basis=basis,
        phi_self=phi_self,
        a_self=a_self,
        electric=e_field,
        magnetic=b_field,
        eigenvalue=e_mode,
        total_energy=e_total,
        electric_self_energy=e_elec_self,
        magnetic_self_energy=e_mag_self,
        rms_radius=rms_radius(cubical, spacing, psi),
    )


# --- live 3D symplectic Maxwell–Dirac time evolution ----------------------------------
def make_evolver(cubical: Cubical, spacing: float, mass: float, step: float, n_passes: int):
    """Builds a once-compiled `float32` GPU Strang-split Yee + Cayley implicit-midpoint stepper taking
    `(well, charge, sponge, transverse_only, n_substeps)` dynamically with minimal XLA compilation.
    Optionally accepts a static external vector potential `potential_ext` (for uniform magnetic fields)
    and a finite-duration divergence-free boundary antenna current `(drive_spatial, drive_amp, drive_omega,
    drive_duration)` for launching multi-cycle free-space electromagnetic wave packets."""
    mass_unit_op = ChainMap.parity(cubical.n_elements) * (mv.tsa * Electron * mv.s)
    d1 = cubical.d[1]                                                         # Scalar+[F <- E]
    d1_t = d1.adjugate()                                                      # Scalar+[E <- F]
    dt = float(step)
    half_dt = 0.5 * dt
    inv_h = 1.0 / spacing
    zero_edges = mv.scalar(np.zeros((cubical.n_elements[1], 1), dtype=np.float32)).field()

    def advance_electron(electron: MultiChain, mass_s: Scalar, well: MultiChain, charge: Scalar, potential_total: Scalar) -> tuple[MultiChain, Scalar]:
        links = ((charge * spacing) * potential_total.batch() * mv.sa).exp()
        transport = links * Electron
        covariant = ChainMap.coboundary(cubical, transport)
        codifferential = electron_metric_inv(electron_metric(covariant).adjugate())
        dirac = (covariant - codifferential) * inv_h

        def rate(psi: MultiChain) -> MultiChain:
            h_psi = mv.sa * dirac(psi) - mass_s * mass_unit_op(psi) + well * psi
            return mv.sa * h_psi

        mid = electron + half_dt * rate(electron)
        mid = jax.lax.fori_loop(0, n_passes - 1, lambda _, cur: electron + half_dt * rate(cur), mid)
        next_electron = electron + dt * rate(mid)
        edge_flux = ChainMap.coboundary_edge_pairing(cubical, electron_metric(mid), mid, transport).select[0]
        return next_electron, (2.0 * charge / (spacing ** 3)) * edge_flux

    @partial(jax.jit, static_argnums=(5, 6))
    def advance_substeps(
        state: State,
        mass_s: Scalar,
        well: MultiChain,
        charge: Scalar,
        damp: Scalar,
        n_substeps: int,
        transverse_only: bool,
        potential_ext: Scalar,
        drive_spatial: Scalar,
        drive_amp: Scalar,
        drive_omega: Scalar,
        drive_duration: Scalar,
        t_start: Scalar,
    ) -> State:
        dt_s = mv.scalar(np.array([dt], dtype=np.float32))
        half_dt_s = mv.scalar(np.array([half_dt], dtype=np.float32))
        pi_s = mv.scalar(np.array([np.pi], dtype=np.float32))

        def body(carry: tuple[State, Scalar], _) -> tuple[tuple[State, Scalar], None]:
            (electron, potential, electric), t_cur = carry
            potential_half = potential - half_dt * electric
            next_electron, current = advance_electron(electron, mass_s, well, charge, potential_half + potential_ext)
            if transverse_only:
                current = numerical.transverse_edges_3d(cubical, spacing, current)
            t_mid = t_cur + half_dt_s
            phase_win = (t_mid / where(drive_duration > 0.0, drive_duration, 0.0 * drive_duration + 1.0)) * pi_s
            sin_win = (-mv.sa * (phase_win * mv.sa).exp()).select[0]
            cos_car = ((drive_omega * t_mid) * mv.sa).exp().select[0]
            env_t = where(t_mid < drive_duration, drive_amp * sin_win * sin_win * cos_car, 0.0 * t_mid)
            current = current + env_t * drive_spatial

            magnetic_half = (d1 * potential_half) * inv_h
            e_step = electric + dt * ((d1_t * magnetic_half) * inv_h - current)
            if transverse_only:
                next_electric = numerical.transverse_edges_3d(cubical, spacing, damp * e_step)
            else:
                # Damp only the transverse radiative field and project it back to divergence-free so the
                # static Coulomb tail stays intact and discrete 3D Gauss's law holds inside the sponge.
                e_trans = numerical.transverse_edges_3d(cubical, spacing, e_step)
                next_electric = (e_step - e_trans) + numerical.transverse_edges_3d(cubical, spacing, damp * e_trans)
            next_potential = potential_half - half_dt * next_electric
            return ((next_electron, next_potential, next_electric), t_cur + dt_s), None

        return jax.lax.scan(body, (state, t_start), None, length=n_substeps)[0][0]

    def run(
        well: MultiChain,
        charge: float,
        initial_state: State,
        sponge: Scalar,
        n_substeps: int,
        n_frames: int,
        transverse_only: bool,
        potential_ext: Scalar | None = None,
        drive_spatial: Scalar | None = None,
        drive_amp: float = 0.0,
        drive_omega: float = 0.0,
        drive_duration: float = 0.0,
        mass_override: float | None = None,
    ) -> Iterator[State]:
        m_s = mv.scalar(np.array([mass if mass_override is None else mass_override], dtype=np.float32))
        q_s = mv.scalar(np.array([charge], dtype=np.float32))
        damp = (-dt * sponge).exp()
        p_ext = zero_edges if potential_ext is None else potential_ext
        d_sp = zero_edges if drive_spatial is None else drive_spatial
        d_amp = mv.scalar(np.array([drive_amp], dtype=np.float32))
        d_om = mv.scalar(np.array([drive_omega], dtype=np.float32))
        d_dur = mv.scalar(np.array([drive_duration], dtype=np.float32))
        state = initial_state
        for frame in range(n_frames):
            yield state
            if frame < n_frames - 1:
                t_start = mv.scalar(np.array([frame * n_substeps * dt], dtype=np.float32))
                state = advance_substeps(
                    state, m_s, well, q_s, damp, n_substeps, transverse_only,
                    p_ext, d_sp, d_amp, d_om, d_dur, t_start,
                )

    return run


def evolve(
    cubical: Cubical,
    spacing: float,
    mass: float,
    well: MultiChain,
    charge: float,
    initial_state: State,
    sponge: Scalar,
    step: float,
    n_substeps: int,
    n_frames: int,
    n_passes: int,
    transverse_only: bool,
) -> Iterator[State]:
    """Yields `n_frames` coupled 3D `(electron, A, E)` states via Strang-split symplectic Yee leapfrog and
    unitary Cayley implicit midpoint strictly in `float32`, conserving norm and discrete 3D Gauss's law."""
    runner = make_evolver(cubical, spacing, mass, step, n_passes)
    yield from runner(well, charge, initial_state, sponge, n_substeps, n_frames, transverse_only)


TwoState = tuple[tuple[MultiChain, MultiChain], Scalar, Scalar]


def make_two_electron_evolver(cubical: Cubical, spacing: float, mass: float, step: float, n_passes: int):
    """Builds a once-compiled `float32` GPU symplectic Maxwell–Dirac stepper for TWO 3D Dirac electrons
    `(psi_1, psi_2)` sharing a single dynamical electromagnetic field `(A, E)` sourced by `J_1 + J_2`."""
    mass_op = ChainMap.parity(cubical.n_elements) * (mv.tsa * Electron * (mass * mv.s))
    d1 = cubical.d[1]
    d1_t = d1.adjugate()
    dt = float(step)
    half_dt = 0.5 * dt
    inv_h = 1.0 / spacing

    def advance_one(electron: MultiChain, well: MultiChain, charge: Scalar, transport) -> tuple[MultiChain, Scalar]:
        covariant = ChainMap.coboundary(cubical, transport)
        codifferential = electron_metric_inv(electron_metric(covariant).adjugate())
        dirac = (covariant - codifferential) * inv_h

        def rate(psi: MultiChain) -> MultiChain:
            h_psi = (mv.sa * dirac - mass_op)(psi) + well * psi
            return mv.sa * h_psi

        mid = electron + half_dt * rate(electron)
        mid = jax.lax.fori_loop(0, n_passes - 1, lambda _, cur: electron + half_dt * rate(cur), mid)
        next_electron = electron + dt * rate(mid)
        edge_flux = ChainMap.coboundary_edge_pairing(cubical, electron_metric(mid), mid, transport).select[0]
        return next_electron, (2.0 * charge / (spacing ** 3)) * edge_flux

    @partial(jax.jit, static_argnums=(4, 5))
    def advance_substeps(
        state: TwoState,
        well: MultiChain,
        charge: Scalar,
        damp: Scalar,
        n_substeps: int,
        transverse_only: bool,
    ) -> TwoState:
        def body(cur: TwoState, _) -> tuple[TwoState, None]:
            (psi1, psi2), potential, electric = cur
            potential_half = potential - half_dt * electric
            links = ((charge * spacing) * potential_half.batch() * mv.sa).exp()
            transport = links * Electron
            next_psi1, cur1 = advance_one(psi1, well, charge, transport)
            next_psi2, cur2 = advance_one(psi2, well, charge, transport)
            current = cur1 + cur2
            if transverse_only:
                current = numerical.transverse_edges_3d(cubical, spacing, current)
            magnetic_half = (d1 * potential_half) * inv_h
            e_step = electric + dt * ((d1_t * magnetic_half) * inv_h - current)
            if transverse_only:
                next_electric = numerical.transverse_edges_3d(cubical, spacing, damp * e_step)
            else:
                e_trans = numerical.transverse_edges_3d(cubical, spacing, e_step)
                next_electric = (e_step - e_trans) + numerical.transverse_edges_3d(cubical, spacing, damp * e_trans)
            next_potential = potential_half - half_dt * next_electric
            return ((next_psi1, next_psi2), next_potential, next_electric), None

        return jax.lax.scan(body, state, None, length=n_substeps)[0]

    def run(
        well: MultiChain,
        charge: float,
        initial_state: TwoState,
        sponge: Scalar,
        n_substeps: int,
        n_frames: int,
        transverse_only: bool,
    ) -> Iterator[TwoState]:
        q_s = mv.scalar(np.array([charge], dtype=np.float32))
        damp = (-dt * sponge).exp()
        state = initial_state
        for frame in range(n_frames):
            yield state
            if frame < n_frames - 1:
                state = advance_substeps(state, well, q_s, damp, n_substeps, transverse_only)

    return run
