"""Nonlinear Skyrme nuclei evolve and recoil across a closed three-sphere simplicial topology.

A chiral rotor field `Chiral+` in the seven-dimensional product algebra over `x+ y+ z+ w+` and `a+ d+ e+`
carries integer topological baryon winding counted directly from signed four-rotor preimages. Metric-free corner
joins define simplex gradients `coframe` on a uniform closed three-sphere, yielding the grade-3 spatial chiral
current `current`, its grade-4 quartic Skyrme curvature, the nonlinear static restoring torque, and a symplectic
geodesic velocity-Verlet integrator on internal rotors.

Placing compact rational-map seeds via the rotor product ansatz populates one closed sphere with multiple
polyhedral nuclei, while applying the localized directional derivative imparts a translational recoil impulse
that moves a struck nucleus across the three-sphere and emits pion ripples while conserving total baryon number.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial

import jax
import numpy as np

from numga import Algebra, stack, where
from numga.backend.jax import JaxContext
from numga.topology import Simplicial
from examples.util import shapes

jax.config.update("jax_enable_x64", True)

space, internal = Algebra("x+y+z+w+"), Algebra("a+d+e+")
ga = space * internal
mv = JaxContext(ga, execution="sparse").multivector

Scalar = ga.gatype.scalar()                                          # Scalar+
Plane = ga.gatype.vector().derive.within(space)                      # Vector+
Point = Plane.derive.dual                                            # Antivector-
SpatialVolume = ga.gatype.trivector().derive.within(space)           # Trivector+
FourVolume = ga.gatype.quadvector().derive.within(space)             # Quadvector+
SpatialBivector = ga.gatype.bivector().derive.within(space)          # Bivector+
Motor = ga.gatype.rotor().derive.within(space)                       # Rotor+
Chiral = ga.gatype.rotor().derive.within(internal)                   # Rotor+
Rate = ga.gatype.bivector().derive.within(internal)                  # Bivector+
Momentum = Rate.derive.dual                                          # Antibivector-
Current = ga.gatype(Plane ^ Rate)                                    # Trivector+

origin = mv.w.dual()                                                 # [] Point-
rotor_axes = stack((mv.scalar(), mv.de, mv.ea, mv.ad))               # [4] Chiral+
spatial_planes = stack((mv.w, mv.x, mv.y, mv.z))                     # [4] Plane+
rotor_of = (rotor_axes * (spatial_planes & Point)).sum(axis=0)       # [] Chiral+ <- Point-
quadrature = np.eye(4) / np.sqrt(5) + (1 - 1 / np.sqrt(5)) / 4       # [4, 4]


# --- plumbing -------------------------------------------------------------------------
def uniform_universe(n_axis: int) -> tuple[Simplicial, Point]:
    """Boundary of a subdivided four-dimensional hypercube projects radially onto a uniform closed three-sphere."""
    axis = np.linspace(-1, 1, n_axis)                                # [n_axis]
    box, coordinates = shapes.box([axis] * 4)
    boundary = box.border
    keep, corners = np.unique(boundary.elements[-1], return_inverse=True)
    topology = Simplicial(len(keep), corners.reshape(boundary.elements[-1].shape))
    vertices = mv(Plane, coordinates[keep]).dual().field()           # Point-[V]
    return topology, vertices / vertices.antinorm()


def focused_universe(n_axis: int, focus: float) -> tuple[Simplicial, Point]:
    """Conformal stereographic focus concentrates three-sphere tetrahedra around `origin` for isolated nuclei."""
    topology, vertices = uniform_universe(n_axis)
    height = mv.w & vertices                                         # Scalar+[V]
    focus_sq = focus ** 2
    denom = 1 + focus_sq + (1 - focus_sq) * height                   # Scalar+[V]
    radial = origin * ((1 - focus_sq) + (1 + focus_sq) * height)     # Point-[V]
    transverse = 2 * focus * (vertices - origin * height)            # Point-[V]
    return topology, (radial + transverse) / denom


# --- math -----------------------------------------------------------------------------
@partial(jax.jit, static_argnames=("topology",))
def tetrahedra(
    topology: Simplicial,
    vertices: Point,
    radius: float,
) -> tuple[Plane, Scalar, Scalar, Scalar]:
    """Corner joins on the three-sphere supply simplex gradients, cell volumes, vertex volumes, and radial scales."""
    corners = topology.incidence[3, 0] * vertices                    # [4] Point-[T]
    facing = topology.off[3, 0] * vertices                           # [3, 4] Point-[T]
    facets = facing[0] & facing[1] & facing[2]                       # [4] Antitrivector-[T]
    tet_volume = facets & corners                                    # [4] Trivector-[T]
    coframe = facets / tet_volume                                    # [4] Plane+[T]
    volumes = tet_volume[0].antinorm() * radius ** 3 / 6             # Scalar+[T]
    cells = (topology.incidence[3, 0].adjugate() * (volumes / 4)).sum(axis=0)   # Scalar+[V]
    samples = (quadrature * corners[None, :]).sum(axis=1)            # [4] Point-[T]
    radial_scales = samples.antinorm()                               # [4] Scalar+[T]
    return coframe, volumes, cells, radial_scales


def chiral_current(
    topology: Simplicial,
    coframe: Plane,
    radius: float,
    field: Chiral,
) -> Current:
    """Simplex gradients of a chiral field determine the corner left-invariant chiral current."""
    corners = topology.incidence[3, 0] * field                       # [4] Chiral+[T]
    derivative = (coframe * corners).sum(axis=0) / radius            # Odd+[T]
    return (derivative * corners.reverse()).restrict[3]


@partial(jax.jit, static_argnames=("topology",))
def potential_density(
    topology: Simplicial,
    coframe: Plane,
    radial_scales: Scalar,
    radius: float,
    pion_mass: float,
    field: Chiral,
) -> Scalar:
    """Interior normalized quadrature yields the cell-averaged static Skyrme and pion-mass energy density."""
    corners = topology.incidence[3, 0] * field                       # [4] Chiral+[T]
    derivative = (coframe * corners).sum(axis=0) / radius            # Odd+[T]
    samples = (quadrature * corners[None, :]).sum(axis=1)            # [4] Chiral+[T]
    length = samples.norm()                                          # [4] Scalar+[T]
    current = (derivative * samples.reverse()).restrict[3] * radial_scales / length.squared()   # [4] Current+[T]
    swept = current.squared().restrict[4] / 2                        # [4] Quadvector+[T]
    density = (
        (current & current.dual())
        + (swept & swept.dual())
        + 2 * pion_mass ** 2 * (1 - samples.select[0] / length)
    )                                                                # [4] Scalar+[T]
    return (density / radial_scales ** 4).mean(axis=0)


@partial(jax.jit, static_argnames=("topology",))
def virial_pressure(
    topology: Simplicial,
    coframe: Plane,
    volumes: Scalar,
    cells: Scalar,
    radial_scales: Scalar,
    radius: float,
    pion_mass: float,
    field: Chiral,
) -> Scalar:
    """Signed Derrick virial pressure `(E_4 - E_2 - 3 E_m) / 3` at each vertex (`> 0` core push, `< 0` confining skin)."""
    incidence = topology.incidence[3, 0]                             # [4] Scalar+[T <- V]
    corners = incidence * field                                      # [4] Chiral+[T]
    derivative = (coframe * corners).sum(axis=0) / radius            # Odd+[T]
    samples = (quadrature * corners[None, :]).sum(axis=1)            # [4] Chiral+[T]
    length = samples.norm()                                          # [4] Scalar+[T]
    current = (derivative * samples.reverse()).restrict[3] * radial_scales / length.squared()   # [4] Current+[T]
    swept = current.squared().restrict[4] / 2                        # [4] Quadvector+[T]
    quadrature_pressure = (
        (swept & swept.dual())
        - (current & current.dual())
        - 6 * pion_mass ** 2 * (1 - samples.select[0] / length)
    ) / (3 * radial_scales ** 4)                                     # [4] Scalar+[T]
    cell_pressure = quadrature_pressure.mean(axis=0)                 # Scalar+[T]
    return (incidence.adjugate() * (volumes * cell_pressure / 4)).sum(axis=0) / cells


@partial(jax.jit, static_argnames=("topology",))
def static_force(
    topology: Simplicial,
    coframe: Plane,
    volumes: Scalar,
    radial_scales: Scalar,
    radius: float,
    pion_mass: float,
    field: Chiral,
) -> Momentum:
    """Negative variation `-dV / d(turn)` under a left turn supplies the restoring torque at each vertex."""
    incidence = topology.incidence[3, 0]                             # [4] Scalar+[T <- V]
    corners = incidence * field                                      # [4] Chiral+[T]
    derivative = (coframe * corners).sum(axis=0) / radius            # Odd+[T]
    samples = (quadrature * corners[None, :]).sum(axis=1)            # [4] Chiral+[T]
    length = samples.norm()                                          # [4] Scalar+[T]
    current = (derivative * samples.reverse()).restrict[3] * radial_scales / length.squared()   # [4] Current+[T]
    swept = current.squared().restrict[4] / 2                        # [4] Quadvector+[T]
    # Negative first variation of `(current & current.dual()) + (swept & swept.dual())` with respect to `current`.
    response = -2 * (current - current.anticommutator(swept).cast(Current))   # [4] Current+[T]
    weights = volumes / radial_scales ** 4                           # [4] Scalar+[T]
    factor = radial_scales / length.squared()                        # [4] Scalar+[T]
    derivative_response = (weights * factor * response * samples).mean(axis=0)   # Odd+[T]
    local = (coframe | derivative_response) / radius                 # [4] Chiral+[T]
    sample_response = factor * (response.reverse() * derivative).cast(Chiral)   # [4] Chiral+[T]
    sample_response -= 2 * samples * (current & response.dual()) / length.squared()   # [4] Chiral+[T]
    sample_response += 2 * pion_mass ** 2 * (1 / length - samples * samples.select[0] / length ** 3)   # [4] Chiral+[T]
    local += (quadrature * (weights * sample_response)[:, None]).mean(axis=0)   # [4] Chiral+[T]
    gradient = (incidence.adjugate() * local).sum(axis=0)            # Chiral+[V]
    return (gradient * field.reverse()).restrict[2].dual()


def oriented_volume(first: Chiral, second: Chiral, third: Chiral, fourth: Chiral) -> Scalar:
    """Four unit chiral rotors span a signed four-dimensional simplex determinant."""
    step_second = (first.reverse() * second).restrict[2]             # [...] Rate+
    step_third = (first.reverse() * third).restrict[2]               # [...] Rate+
    step_fourth = (first.reverse() * fourth).restrict[2]             # [...] Rate+
    return -(step_second.commutator(step_third) & step_fourth.dual())


@partial(jax.jit, static_argnames=("topology",))
def winding(topology: Simplicial, field: Chiral, target: Chiral) -> Scalar:
    """Signed preimages of a generic target rotor count the exact integer topological baryon number."""
    corners = topology.incidence[3, 0] * field                       # [4] Chiral+[T]
    determinant = oriented_volume(corners[0], corners[1], corners[2], corners[3])   # Scalar+[T]
    nondegenerate = determinant.abs() > 1e-12                        # [T]
    safe_determinant = where(nondegenerate, determinant, determinant * 0 + 1)   # Scalar+[T]
    replaced = where(np.eye(4, dtype=bool)[..., None], target + corners[0] * 0, corners[None, :])   # [4, 4] Chiral+[T]
    weights = oriented_volume(replaced[:, 0], replaced[:, 1], replaced[:, 2], replaced[:, 3]) / safe_determinant   # [4] Scalar+[T]
    inside = np.all(weights > 0, axis=0) & nondegenerate             # [T]
    signs = where(determinant > 0, determinant * 0 + 1, determinant * 0 - 1)   # Scalar+[T]
    return where(inside, signs, 0).sites.sum()


@partial(jax.jit, static_argnames=("topology",))
def baryon_density(
    topology: Simplicial,
    coframe: Plane,
    vertices: Point,
    radius: float,
    field: Chiral,
) -> FourVolume:
    """Signed spatial baryon winding density at each tetrahedron corner reverses under spatial mirrors."""
    current = chiral_current(topology, coframe, radius, field)       # [4] Current+[T]
    swept = current.squared().restrict[4] / 2                        # [4] Quadvector+[T]
    volume = (swept * current).cast(SpatialVolume)                   # [4] SpatialVolume+[T]
    radials = (topology.incidence[3, 0] * vertices).dual_inverse()   # [4] Plane+[T]
    return (radials ^ volume) / (6 * np.pi ** 2)


def rational_map_direction(direction: Rate, baryon_number: int) -> Rate:
    """Homogeneous rational maps in `even(ad)` map unit two-sphere directions onto degree-`B` polyhedral shells."""
    phase = mv.ad                                                    # [] Rate+
    normal_x = direction & mv.de.dual()                              # Scalar+[V]
    normal_y = direction & mv.ea.dual()                              # Scalar+[V]
    normal_z = direction & mv.ad.dual()                              # Scalar+[V]
    # Two stereographic charts avoid coordinate poles on both hemispheres of the two-sphere.
    south = normal_z <= 0                                            # [V]
    u = where(south, normal_x + normal_y * phase, 1 + normal_z + phase * 0)   # Chiral+[V]
    v = where(south, 1 - normal_z + phase * 0, normal_x - normal_y * phase)   # Chiral+[V]
    if baryon_number == 1:
        p, q = u, v                                                  # Chiral+[V], Chiral+[V]
    elif baryon_number == 2:
        p, q = u * u, v * v                                          # Chiral+[V], Chiral+[V]
    elif baryon_number == 3:
        coupling = np.sqrt(3.0) * phase                              # [] Rate+
        p = coupling * u * u * v - v * v * v                         # Chiral+[V]
        q = u * u * u - coupling * u * v * v                         # Chiral+[V]
    elif baryon_number == 4:
        coupling = 2.0 * np.sqrt(3.0) * phase                        # [] Rate+
        u_squared, v_squared = u * u, v * v                          # Chiral+[V], Chiral+[V]
        p = u_squared * u_squared + coupling * u_squared * v_squared + v_squared * v_squared   # Chiral+[V]
        q = u_squared * u_squared - coupling * u_squared * v_squared + v_squared * v_squared   # Chiral+[V]
    elif baryon_number == 7:
        u_squared, v_squared = u * u, v * v                          # Chiral+[V], Chiral+[V]
        u_fifth, v_fifth = u_squared * u_squared * u, v_squared * v_squared * v   # Chiral+[V], Chiral+[V]
        p = u_fifth * u_squared - 7 * u_squared * v_fifth            # Chiral+[V]
        q = 7 * u_fifth * v_squared + v_fifth * v_squared            # Chiral+[V]
    elif baryon_number == 12:
        u_cubed, v_cubed = u * u * u, v * v * v                      # Chiral+[V], Chiral+[V]
        u_sixth, v_sixth = u_cubed * u_cubed, v_cubed * v_cubed      # Chiral+[V], Chiral+[V]
        u_ninth, v_ninth = u_sixth * u_cubed, v_sixth * v_cubed      # Chiral+[V], Chiral+[V]
        u_twelfth, v_twelfth = u_sixth * u_sixth, v_sixth * v_sixth  # Chiral+[V], Chiral+[V]
        even = u_twelfth - 46.02 * u_sixth * v_sixth + v_twelfth     # Chiral+[V]
        odd = 20.53 * (u_ninth * v_cubed + u_cubed * v_ninth)        # Chiral+[V]
        p = even - odd                                               # Chiral+[V]
        q = even + odd                                               # Chiral+[V]
    else:
        raise ValueError(f"Unsupported rational-map baryon number {baryon_number}")
    p_norm_squared = p.scalar_norm_squared()                         # Scalar+[V]
    q_norm_squared = q.scalar_norm_squared()                         # Scalar+[V]
    total_norm = p_norm_squared + q_norm_squared                     # Scalar+[V]
    denominator = where(total_norm > 0, total_norm, total_norm * 0 + 1)   # Scalar+[V]
    product = 2 * p * q.reverse()                                    # Chiral+[V]
    mapped_x = product.select[0] / denominator                       # Scalar+[V]
    mapped_y = (product.restrict[2] & phase.dual()) / denominator    # Scalar+[V]
    mapped_z = (p_norm_squared - q_norm_squared) / denominator       # Scalar+[V]
    return mapped_x * mv.de + mapped_y * mv.ea + mapped_z * mv.ad


@partial(jax.jit, static_argnames=("baryon_number",))
def rational_map_skyrmion(
    vertices: Point,
    radius: float,
    baryon_number: int,
    cutoff: float,
) -> Chiral:
    """Compact-support radial profile paired with a degree-`B` rational map seeds a positive-winding Skyrmion."""
    rotor = rotor_of(vertices)                                       # Chiral+[V]
    height, plane = rotor.select[0], rotor.restrict[2]               # Scalar+[V], Rate+[V]
    length = plane.norm()                                            # Scalar+[V]
    direction = plane / where(length > 0, length, length * 0 + 1)    # Rate+[V]
    mapped = rational_map_direction(direction, baryon_number)        # Rate+[V]
    geodesic = radius * height.clip(-1, 1).arccos()                  # Scalar+[V]
    scaled = (geodesic / cutoff).clip(0, 1)                          # Scalar+[V]
    one_minus = 1 - scaled                                           # Scalar+[V]
    # Smooth cubic Hermite profile equals `pi` at the core and vanishes with zero slope at `cutoff`.
    profile = np.pi * one_minus.squared() * (1 + 2 * scaled)         # Scalar+[V]
    field = (mapped * profile).exp()                                 # Chiral+[V]
    limit = where(height > 0, height * 0 - 1, height * 0 + 1)        # Scalar+[V]
    return where(length > 0, field, limit).normalized()


def place_skyrmion(
    vertices: Point,
    radius: float,
    baryon_number: int,
    cutoff: float,
    placement: Motor,
    orientation: Chiral,
) -> Chiral:
    """Transporting a rational-map seed by `placement` and internal rotor `orientation` places a nucleus on `S^3`."""
    local = placement << vertices                                    # Point-[V]
    return orientation >> rational_map_skyrmion(local, radius, baryon_number, cutoff)


@partial(jax.jit, static_argnames=("topology",))
def translational_kick(
    topology: Simplicial,
    coframe: Plane,
    volumes: Scalar,
    cells: Scalar,
    vertices: Point,
    field: Chiral,
    hit_point: Point,
    push_direction: Point,
    width: float,
    push_strength: float,
    wobble_strength: float,
) -> Rate:
    """Localized directional derivative along `push_direction` imparts translational recoil and surface wobble."""
    incidence = topology.incidence[3, 0]                             # [4] Scalar+[T <- V]
    cosine = (hit_point.dual_inverse() & vertices).clip(-1, 1)       # Scalar+[V]
    distance = cosine.arccos()                                       # Scalar+[V]
    envelope = (-0.5 * (distance / width).squared()).exp()           # Scalar+[V]

    # Project `push_direction` onto the three-sphere tangent space at every vertex.
    tangent_push = push_direction - vertices * (vertices.dual_inverse() & push_direction)   # Point-[V]
    push_norm = tangent_push.antinorm()                              # Scalar+[V]
    unit_push = tangent_push / where(push_norm > 1e-7, push_norm, push_norm * 0 + 1)   # Point-[V]

    # Outward tangent away from `hit_point` excites a localized compression ripple alongside bulk recoil.
    outward_tangent = vertices * cosine - hit_point                  # Point-[V]
    outward_norm = outward_tangent.antinorm()                        # Scalar+[V]
    outward = outward_tangent / where(outward_norm > 1e-7, outward_norm, outward_norm * 0 + 1)   # Point-[V]

    flow_velocity = (push_strength * unit_push + wobble_strength * outward) * envelope   # Point-[V]
    cell_velocity = (incidence * flow_velocity).mean(axis=0)         # Point-[T]
    corners = incidence * field                                      # [4] Chiral+[T]
    cell_derivative = ((coframe & cell_velocity) * corners).sum(axis=0)   # Chiral+[T]
    vertex_derivative = (incidence.adjugate() * (volumes * cell_derivative / 4)).sum(axis=0) / cells   # Chiral+[V]
    return -((vertex_derivative * field.reverse()).restrict[2])


@partial(jax.jit, static_argnames=("topology",))
def modal_kick(
    topology: Simplicial,
    coframe: Plane,
    volumes: Scalar,
    cells: Scalar,
    vertices: Point,
    field: Chiral,
    placement: Motor,
    width: float,
    breath: float,
    quadrupole: float,
    spin_plane: SpatialBivector,
    isospin_rate: Rate,
) -> Rate:
    """Localized breathing, quadrupole wobble, gentle tumble, and isospin shimmer enliven a relaxed nucleus."""
    incidence = topology.incidence[3, 0]                             # [4] Scalar+[T <- V]
    local = placement << vertices                                    # Point-[V]
    local_w = (mv.w & local).clip(-1, 1)                             # Scalar+[V]
    local_x = mv.x & local                                           # Scalar+[V]
    local_y = mv.y & local                                           # Scalar+[V]
    local_z = mv.z & local                                           # Scalar+[V]
    distance = local_w.arccos()                                      # Scalar+[V]
    envelope = (-0.5 * (distance / width).squared()).exp()           # Scalar+[V]
    core_weight = ((1 - field.select[0]) * 0.5).clip(0, 1)           # Scalar+[V]

    # Local breathing and quadrupole strain combined with a slow spatial rotation in `spin_plane`.
    strain_velocity = (
        (breath + 2 * quadrupole) * local_x * mv.x.dual()
        + (breath - quadrupole) * local_y * mv.y.dual()
        + (breath - quadrupole) * local_z * mv.z.dual()
    )                                                                # Point-[V]
    spin_velocity = local.commutator(spin_plane)                     # Point-[V]
    local_velocity = strain_velocity + spin_velocity                 # Point-[V]
    tangent_velocity = local_velocity - local * (local.dual_inverse() & local_velocity)   # Point-[V]
    world_velocity = (placement >> tangent_velocity) * (envelope * core_weight)   # Point-[V]

    cell_velocity = (incidence * world_velocity).mean(axis=0)        # Point-[T]
    corners = incidence * field                                      # [4] Chiral+[T]
    cell_derivative = ((coframe & cell_velocity) * corners).sum(axis=0)   # Chiral+[T]
    vertex_derivative = (incidence.adjugate() * (volumes * cell_derivative / 4)).sum(axis=0) / cells   # Chiral+[V]
    flow_rate = -((vertex_derivative * field.reverse()).restrict[2])   # Rate+[V]
    isospin_shimmer = (isospin_rate - (field >> isospin_rate)) * (0.5 * envelope * core_weight)   # Rate+[V]
    return flow_rate + isospin_shimmer


@partial(jax.jit, static_argnames=("topology", "n_steps"))
def relax_skyrmion(
    topology: Simplicial,
    coframe: Plane,
    volumes: Scalar,
    radial_scales: Scalar,
    cells: Scalar,
    radius: float,
    pion_mass: float,
    field: Chiral,
    step_time: float,
    n_steps: int,
) -> Chiral:
    """Arrested Newton flow on `Spin(3)` relaxes a topological seed to its nonlinear Skyrme energy minimum."""
    zero_rate = (field * 0).restrict[2]                              # Rate+[V]

    def step(_, carry):
        current_field, current_rate = carry
        torque = static_force(topology, coframe, volumes, radial_scales, radius, pion_mass, current_field)   # Momentum-[V]
        # Local Dirichlet-plus-Skyrme stiffness preconditions steep cores so high-`B` shells never unwind during cooling.
        current = chiral_current(topology, coframe, radius, current_field)   # [4] Current+[T]
        stiffness = 2 * (
            cells + (topology.incidence[3, 0].adjugate() * (volumes * (current & current.dual()) / 4)).sum(axis=0)
        )                                                            # Scalar+[V]
        acceleration = torque.dual_inverse() / stiffness             # Rate+[V]
        power = (current_rate & torque).sites.sum()                  # [] Scalar+
        arrested_rate = where(power > 0, mv.scalar(), 0) * current_rate   # Rate+[V]
        damped_rate = (arrested_rate + step_time * acceleration) * 0.96   # Rate+[V]
        # Cap each vertex turn inside a 0.08 rad trust region so stiff quartic cores never unwind during relaxation.
        step_turn = damped_rate * step_time                          # Rate+[V]
        turn_norm = step_turn.norm()                                 # Scalar+[V]
        scale = where(
            turn_norm > 0.08,
            0.08 / where(turn_norm > 0.08, turn_norm, turn_norm * 0 + 1),
            turn_norm * 0 + 1,
        )                                                            # Scalar+[V]
        next_rate = damped_rate * scale                              # Rate+[V]
        next_field = ((step_turn * scale).exp() * current_field).normalized()   # Chiral+[V]
        return next_field, next_rate

    relaxed, _ = jax.lax.fori_loop(0, n_steps, step, (field, zero_rate))
    return relaxed


@partial(jax.jit, static_argnames=("topology", "n_substeps"))
def advance(
    topology: Simplicial,
    coframe: Plane,
    volumes: Scalar,
    radial_scales: Scalar,
    cells: Scalar,
    radius: float,
    pion_mass: float,
    field: Chiral,
    rate: Rate,
    step_time: float,
    n_substeps: int,
) -> tuple[Chiral, Rate]:
    """Symplectic geodesic velocity-Verlet on `Spin(3)` advances the chiral field and its turning rate."""
    initial_acceleration = (
        static_force(topology, coframe, volumes, radial_scales, radius, pion_mass, field).dual_inverse() / (2 * cells)
    )                                                                # Rate+[V]

    def substep(_, carry):
        current_field, current_rate, current_acceleration = carry
        rate_half = current_rate + (0.5 * step_time) * current_acceleration   # Rate+[V]
        next_field = ((step_time * rate_half).exp() * current_field).normalized()   # Chiral+[V]
        next_acceleration = (
            static_force(topology, coframe, volumes, radial_scales, radius, pion_mass, next_field).dual_inverse()
            / (2 * cells)
        )                                                            # Rate+[V]
        next_rate = rate_half + (0.5 * step_time) * next_acceleration   # Rate+[V]
        return next_field, next_rate, next_acceleration

    final_field, final_rate, _ = jax.lax.fori_loop(0, n_substeps, substep, (field, rate, initial_acceleration))
    return final_field, final_rate


def dynamics(
    topology: Simplicial,
    coframe: Plane,
    volumes: Scalar,
    radial_scales: Scalar,
    cells: Scalar,
    radius: float,
    pion_mass: float,
    initial: Chiral,
    initial_rate: Rate,
    step_time: float,
    n_substeps: int,
    n_frames: int,
) -> Iterator[tuple[Chiral, Rate]]:
    """Chiral rotor field and turning rate evolve under undamped symplectic Skyrme dynamics."""
    field, rate = initial, initial_rate
    yield field, rate
    for _ in range(n_frames - 1):
        field, rate = advance(
            topology, coframe, volumes, radial_scales, cells, radius, pion_mass,
            field, rate, step_time, n_substeps,
        )
        yield field, rate


@partial(jax.jit, static_argnames=("topology",))
def baryon_centroid_coordinate(
    topology: Simplicial,
    coframe: Plane,
    vertices: Point,
    volumes: Scalar,
    radius: float,
    axis_plane: Plane,
    field: Chiral,
) -> Scalar:
    """Baryon-density-weighted coordinate along `axis_plane` tracks soliton recoil across the three-sphere."""
    signed = baryon_density(topology, coframe, vertices, radius, field) & mv.xyzw.dual()   # [4] Scalar+[T]
    weight = (topology.incidence[3, 0].adjugate() * (volumes * signed.abs() / 4)).sum(axis=0)   # Scalar+[V]
    return (weight * (axis_plane & vertices)).sites.sum() / weight.sites.sum()


def vibrational_modes(
    topology: Simplicial,
    coframe: Plane,
    volumes: Scalar,
    radial_scales: Scalar,
    cells: Scalar,
    radius: float,
    pion_mass: float,
    equilibrium: Chiral,
    n_modes: int = 16,
    tol: float = 1e-4,
) -> tuple[Scalar, Rate]:
    """Extracts the lowest `n_modes` mass-orthonormal tangent vibrational frequencies and eigenmodes around
    `equilibrium` via exact forward-mode `jax.jvp` of the nonlinear Skyrme restoring force."""
    import jax.numpy as jnp
    from scipy.sparse.linalg import LinearOperator, eigsh

    basis = stack((mv.de, mv.ea, mv.ad))                             # [3] Rate+
    sqrt_mass = (2 * cells).square_root()                            # Scalar+[V]
    inv_sqrt_mass = 1 / sqrt_mass                                    # Scalar+[V]
    n_vertices = topology.n_vertices
    zero_delta = (equilibrium * 0).restrict[2]                       # Rate+[V]

    def restoring_acceleration(delta: Rate) -> Rate:
        # First-order Lie-algebra tangent perturbation avoids `exp` norm singularity at `delta = 0` under `jax.jvp`.
        perturbed = (equilibrium + delta * equilibrium).normalized()   # Chiral+[V]
        return -static_force(
            topology, coframe, volumes, radial_scales, radius, pion_mass, perturbed,
        ).dual_inverse() / (2 * cells)                               # Rate+[V]

    @jax.jit
    def symmetric_hessian_product(flat_vec: jnp.ndarray) -> jnp.ndarray:
        components = flat_vec.reshape((n_vertices, 3))               # [V, 3]
        delta = (
            mv.scalar(components[:, 0:1]) * mv.de
            + mv.scalar(components[:, 1:2]) * mv.ea
            + mv.scalar(components[:, 2:3]) * mv.ad
        ).field() * inv_sqrt_mass                                    # Rate+[V]
        _, d_accel = jax.jvp(restoring_acceleration, (zero_delta,), (delta,))
        weighted = sqrt_mass * d_accel                               # Rate+[V]
        out = basis.reverse().scalar_product(weighted.batch()[..., None]).to_array()   # [V, 3]
        return out.reshape((-1,))

    def matvec(vec: np.ndarray) -> np.ndarray:
        return np.asarray(symmetric_hessian_product(jnp.asarray(vec, dtype=jnp.float64)), dtype=np.float64)

    dim = 3 * n_vertices
    operator = LinearOperator((dim, dim), matvec=matvec, dtype=np.float64)
    rng = np.random.default_rng(0)
    eigenvalues, eigenvectors = eigsh(operator, k=n_modes, which="SA", tol=tol, v0=rng.standard_normal(dim))
    order = np.argsort(eigenvalues)
    raw_eigenvalues = eigenvalues[order]
    eigenvalues = np.maximum(raw_eigenvalues, 0.0)
    eigenvectors = eigenvectors[:, order]
    print(f"Raw lowest eigenvalues: {[round(float(v), 5) for v in raw_eigenvalues]}", flush=True)

    frequencies = mv.scalar(np.sqrt(eigenvalues)[:, None])           # [n_modes] Scalar+
    modes = stack([
        (
            mv.scalar(eigenvectors[:, i].reshape((n_vertices, 3))[:, 0:1]) * mv.de
            + mv.scalar(eigenvectors[:, i].reshape((n_vertices, 3))[:, 1:2]) * mv.ea
            + mv.scalar(eigenvectors[:, i].reshape((n_vertices, 3))[:, 2:3]) * mv.ad
        ).field() * inv_sqrt_mass
        for i in range(n_modes)
    ])                                                               # [n_modes] Rate+[V]
    return frequencies, modes


def periodic_filter(
    equilibrium: Chiral,
    fields: list[Chiral],
    max_harmonic: int = 3,
) -> list[Chiral]:
    """Detrends and time-domain Fourier filters a live `Spin(3)` trajectory (`N + 1` frames spanning one period)
    in the tangent space around `equilibrium`, keeping harmonics `0..max_harmonic` to produce an exact drift-free
    `N`-frame periodic loop."""
    basis = stack((mv.de, mv.ea, mv.ad))                             # [3] Rate+
    n_period = len(fields) - 1
    tangents = []
    for field in fields:
        delta = field * equilibrium.reverse()                        # Chiral+[V]
        scalar = delta.select[0].clip(-1.0, 1.0)                     # Scalar+[V]
        bivector = delta.restrict[2]                                 # Rate+[V]
        sin_half = bivector.norm()                                   # Scalar+[V]
        safe_sin = where(sin_half > 1e-8, sin_half, sin_half * 0 + 1.0)   # Scalar+[V]
        scale = where(sin_half > 1e-8, scalar.arccos() / safe_sin, sin_half * 0 + 1.0)   # Scalar+[V]
        turn = bivector * scale                                      # Rate+[V]
        coords = np.asarray(
            basis.reverse().scalar_product(turn.batch()[..., None]).to_array(),
            dtype=np.float64,
        )                                                            # [V, 3]
        tangents.append(coords)
    series = np.stack(tangents, axis=0)                              # [N + 1, V, 3]
    drift = series[-1] - series[0]                                   # [V, 3]
    ramp = np.arange(n_period, dtype=np.float64)[:, None, None] / n_period
    detrended = series[:n_period] - ramp * drift[None]               # [N, V, 3]
    spectrum = np.fft.rfft(detrended, axis=0)
    spectrum[max_harmonic + 1 :] = 0.0
    filtered = np.fft.irfft(spectrum, n=n_period, axis=0)            # [N, V, 3]

    periodic_fields = []
    for frame_coords in filtered:
        turn = (
            mv.scalar(frame_coords[:, 0:1]) * mv.de
            + mv.scalar(frame_coords[:, 1:2]) * mv.ea
            + mv.scalar(frame_coords[:, 2:3]) * mv.ad
        ).field()                                                    # Rate+[V]
        periodic_fields.append((turn.exp() * equilibrium).normalized())
    return periodic_fields


def interpolate_rate(
    coarse_topology: Simplicial,
    coarse_vertices: Point,
    coarse_coframe: Plane,
    coarse_rate: Rate,
    fine_vertices: Point,
) -> Rate:
    """Prolongates a tangent turning-rate field from a coarse three-sphere simplicial topology onto `fine_vertices`
    by exact tetrahedral corner weights (`coframe & place`)."""
    from scipy.spatial import cKDTree

    basis = stack((mv.de, mv.ea, mv.ad))                             # [3] Rate+
    v_coarse = np.asarray(
        (spatial_planes[:, None] & coarse_vertices.batch()[None, :]).to_array(), dtype=np.float64,
    ).T                                                              # [V_c, 4]
    v_fine = np.asarray(
        (spatial_planes[:, None] & fine_vertices.batch()[None, :]).to_array(), dtype=np.float64,
    ).T                                                              # [V_f, 4]
    corners = coarse_topology.elements[3]                            # [T_c, 4]
    centroids = v_coarse[corners].mean(axis=1)                       # [T_c, 4]
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    cof_arr = np.asarray(
        (coarse_coframe.batch()[..., None] & spatial_planes.dual()[None, None, :]).to_array(), dtype=np.float64,
    )                                                                # [4, T_c, 4]
    cof_arr = np.transpose(cof_arr, (1, 0, 2))                       # [T_c, 4, 4]
    rate_arr = np.asarray(
        basis.reverse().scalar_product(coarse_rate.batch()[..., None]).to_array(), dtype=np.float64,
    )                                                                # [V_c, 3]

    _, cand = cKDTree(centroids).query(v_fine, k=24)                 # [V_f, 24]
    # Evaluate all 4 barycentric weights across the 24 nearest coarse tetrahedra and pick the enclosing one.
    w_cand = np.einsum("fkcd,fd->fkc", cof_arr[cand], v_fine)        # [V_f, 24, 4]
    w_sum = np.maximum(w_cand.sum(axis=-1, keepdims=True), 1e-12)
    w_norm = w_cand / w_sum                                          # [V_f, 24, 4]
    best = np.argmax(w_norm.min(axis=-1), axis=-1)                   # [V_f]
    idx = np.arange(len(v_fine))
    best_tet = cand[idx, best]                                       # [V_f]
    best_w = np.clip(w_norm[idx, best], 0.0, 1.0)                    # [V_f, 4]
    best_w /= np.maximum(best_w.sum(axis=-1, keepdims=True), 1e-12)
    fine_coords = np.einsum("fc,fcd->fd", best_w, rate_arr[corners[best_tet]])   # [V_f, 3]
    return (
        mv.scalar(fine_coords[:, 0:1]) * mv.de
        + mv.scalar(fine_coords[:, 1:2]) * mv.ea
        + mv.scalar(fine_coords[:, 2:3]) * mv.ad
    ).field()
