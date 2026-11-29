"""A chiral rotor field carries baryon number and propagates under the relativistic nuclear Skyrme Lagrangian.

Spacetime chiral currents combine temporal turning and spatial derivatives in one grade-3 element of
`spacetime * internal`, and their exterior square forms the grade-4 quartic Skyrme curvature. Pairing both against
their Minkowski duals yields the full relativistic Skyrme Lagrangian density and a single unified current response,
while the triple product yields the signed spatial baryon winding density.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial

import jax
import numpy as np

from numga import Algebra, stack, where
from numga.backend.jax import JaxContext
from numga.topology import Simplicial
from examples.particles.nuclear_skyrmions.numerics import profile_at
from examples.particles.nuclear_skyrmions.plumbing import left_rkmk4

jax.config.update("jax_enable_x64", True)

space, spacetime, internal = Algebra("x+y+z+w+"), Algebra("x+y+z+w+t-"), Algebra("a+d+e+")
ga = spacetime * internal
mv = JaxContext(ga, execution="sparse").multivector

Scalar = ga.gatype.scalar()                                          # Scalar+
Plane = ga.gatype.vector().derive.within(space)                      # Vector+
Point = Plane.derive.dual                                            # Antivector-
TangentPlane = ga.gatype.vector().derive.within(Algebra("x+y+z+"))   # Vector+
TangentPoint = TangentPlane.derive.dual                              # Antivector-
SpacetimePlane = ga.gatype.vector().derive.within(spacetime)         # Vector+
SpacetimePoint = SpacetimePlane.derive.dual                          # Antivector-
SpatialVolume = ga.gatype.trivector().derive.within(space)           # Trivector+
SpatialVolume4 = ga.gatype.quadvector().derive.within(space)         # Quadvector+
SpatialCellVolume = SpatialVolume4.derive.dual                       # Quadvector-
SpacetimeHanded = mv.xyzwt.dual().gatype                             # Trivector-
Chiral = ga.gatype.rotor().derive.within(internal)                   # Rotor+
Rate = ga.gatype.bivector().derive.within(internal)                  # Bivector+
Momentum = Rate.derive.dual                                          # Antibivector-
Current = ga.gatype(SpacetimePlane ^ Rate)                           # Trivector+
SpatialCurrent = ga.gatype(Plane ^ Rate)                             # Trivector+
Inertia = ga.gatype((Momentum, Rate))                                # Momentum- <- Rate+

origin = mv.w.dual()                                                 # [] Point-
chiral_unit = mv.xyzwt.dual()                                        # [] SpacetimeHanded-
rotor_axes = stack((mv.scalar(), mv.de, mv.ea, mv.ad))               # [4] Chiral+
spatial_planes = stack((mv.w, mv.x, mv.y, mv.z))                     # [4] Plane+
tangent_planes = stack((mv.x, mv.y, mv.z))                           # [3] TangentPlane+
rotor_of = (rotor_axes * (spatial_planes & Point)).sum(axis=0)       # [] Chiral+ <- Point-
quadrature = np.eye(4) / np.sqrt(5) + (1 - 1 / np.sqrt(5)) / 4


# --- math -----------------------------------------------------------------------------
@partial(jax.jit, static_argnames=("topology",))
def tetrahedra(topology: Simplicial, vertices: Point, radius: float) -> tuple[Plane, Scalar, Scalar, Scalar]:
    """Each tetrahedron's gradients at its corners, its volume, each vertex's share of the volumes, and the distance from the sphere's centre of four places inside each tetrahedron."""
    corners = topology.incidence[3, 0] * vertices                    # [4] Point-[T]
    facing = topology.off[3, 0] * vertices                           # [3, 4] Point-[T]
    facets = facing[0] & facing[1] & facing[2]                       # [4] Antitrivector-[T]
    tet_volume = facets & corners                                    # [4] SpatialCellVolume-[T]
    coframe = facets / tet_volume                                    # [4] Plane+[T]
    # Radial projection contributes the affine cell's height at its unit-antinorm vertices.
    volumes = tet_volume[0].antinorm() * radius ** 3 / 6             # Scalar+[T]
    cells = (topology.incidence[3, 0].adjugate() * (volumes / 4)).sum(axis=0)   # Scalar+[V]
    samples = (quadrature * corners[None, :]).sum(axis=1)            # [4] Point-[T]
    radial_scales = samples.antinorm()                               # [4] Scalar+[T]
    return coframe, volumes, cells, radial_scales


def spatial_current(topology: Simplicial, coframe: Plane, radius: float, field: Chiral) -> SpatialCurrent:
    """The field's current at each corner of every tetrahedron, formed from its simplex gradient times its reverse."""
    corners = topology.incidence[3, 0] * field                       # [4] Chiral+[T]
    derivative = (coframe * corners).sum(axis=0) / radius            # Odd+[T]
    return (derivative * corners.reverse()).restrict[3]              # [4] SpatialCurrent+[T]


def skyrme_lagrangian_density(current: Current) -> Scalar:
    """Pairing the spacetime current and its exterior square against their duals yields the relativistic Skyrme Lagrangian density."""
    swept = current.squared().restrict[4] / 2                        # [...] Quadvector+
    return -(current & current.dual()) - (swept & swept.dual())      # [...] Scalar+


def skyrme_response(current: Current) -> Current:
    """The first-variation current response pairs with any current perturbation to give the change in Lagrangian density."""
    swept = current.squared().restrict[4] / 2                        # [...] Quadvector+
    return 2 * (-current + current.anticommutator(swept).cast(current.gatype))   # [...] Current+


@partial(jax.jit, static_argnames=("topology",))
def inertia(
    topology: Simplicial,
    coframe: Plane,
    volumes: Scalar,
    radius: float,
    field: Chiral,
) -> Inertia:
    """The momentum map for each vertex's turning rate, combining the rate itself with the planes its motion sweeps against the current."""
    current = spatial_current(topology, coframe, radius, field)      # [4] SpatialCurrent+[T]
    # Commuting a turning rate twice with the spatial chiral current gives the Skyrme contribution to inertia.
    cross = current.commutator(Rate)                                 # [4] (SpatialCurrent+ <- Rate+)[T]
    local = 2 * (Rate - current.commutator(cross).cast(Rate)).dual() # [4] (Momentum- <- Rate+)[T]
    return (topology.incidence[3, 0].adjugate() * (volumes * local / 4)).sum(axis=0)   # (Momentum- <- Rate+)[V]


@partial(jax.jit, static_argnames=("topology",))
def potential_energy(
    topology: Simplicial,
    coframe: Plane,
    volumes: Scalar,
    radial_scales: Scalar,
    radius: float,
    pion_mass: float,
    field: Chiral,
) -> Scalar:
    """The static field energy combining the current, the planes it sweeps, and the field's departure from identity across four interior points of each tetrahedron."""
    corners = topology.incidence[3, 0] * field                       # [4] Chiral+[T]
    derivative = (coframe * corners).sum(axis=0) / radius            # Odd+[T]
    samples = (quadrature * corners[None, :]).sum(axis=1)            # [4] Chiral+[T]
    length = samples.norm()                                          # [4] Scalar+[T]
    # Interior normalization resolves gradients that become steep between unit-length vertices.
    current = (derivative * samples.reverse()).restrict[3] * radial_scales / length.squared()   # [4] SpatialCurrent+[T]
    density = -skyrme_lagrangian_density(current) + 2 * pion_mass ** 2 * (1 - samples.select[0] / length)   # [4] Scalar+[T]
    # The round sphere's volume element is the radial projection's Jacobian at each quadrature point.
    return (volumes * (density / radial_scales ** 4).mean(axis=0)).sites.sum()   # [] Scalar+


@partial(jax.jit, static_argnames=("topology",))
def kinetic_energy(
    topology: Simplicial,
    coframe: Plane,
    volumes: Scalar,
    radius: float,
    field: Chiral,
    rate: Rate,
) -> Scalar:
    """The timelike sector of the unified spacetime Skyrme Lagrangian yields the chiral kinetic energy."""
    current = spatial_current(topology, coframe, radius, field)      # [4] SpatialCurrent+[T]
    turning = topology.incidence[3, 0] * rate                        # [4] Rate+[T]
    temporal = mv.t ^ turning                                        # [4] Current+[T]
    cross = temporal.anticommutator(current).restrict[4]             # [4] Quadvector+[T]
    density = -(temporal & temporal.dual()) - (cross & cross.dual()) # [4] Scalar+[T]
    return (volumes * density.mean(axis=0)).sites.sum()              # [] Scalar+


@partial(jax.jit, static_argnames=("topology",))
def force(
    topology: Simplicial,
    coframe: Plane,
    volumes: Scalar,
    radial_scales: Scalar,
    radius: float,
    pion_mass: float,
    field: Chiral,
    rate: Rate,
) -> Momentum:
    """The restoring torque on each vertex, equal to the variation of the Lagrangian under a local turn at fixed rate."""
    incidence = topology.incidence[3, 0]                             # [4] Scalar+[T <- V]
    corners = incidence * field                                      # [4] Chiral+[T]
    derivative = (coframe * corners).sum(axis=0) / radius            # Odd+[T]
    corner_current = (derivative * corners.reverse()).restrict[3]    # [4] SpatialCurrent+[T]
    turning = incidence * rate                                       # [4] Rate+[T]
    # The part from the energy of motion: the rate's commutator with what its motion sweeps with each corner's current.
    cross = corner_current.commutator(turning)                       # [4] SpatialCurrent+[T]
    kinetic_response = 2 * turning.commutator(cross)                 # [4] SpatialCurrent+[T]
    derivative_response = (kinetic_response * corners).mean(axis=0)  # Odd+[T]
    local = (coframe | derivative_response) / radius                 # [4] Chiral+[T]
    local += (kinetic_response.reverse() * derivative).cast(Chiral) / 4   # [4] Chiral+[T]
    local *= volumes                                                 # [4] Chiral+[T]

    # Four interior quadrature points pull back the spatial sector of `skyrme_response`.
    samples = (quadrature * corners[None, :]).sum(axis=1)            # [4] Chiral+[T]
    length = samples.norm()                                          # [4] Scalar+[T]
    current = (derivative * samples.reverse()).restrict[3] * radial_scales / length.squared()   # [4] SpatialCurrent+[T]
    response = skyrme_response(current)                              # [4] SpatialCurrent+[T]
    weights = volumes / radial_scales ** 4                           # [4] Scalar+[T]
    factor = radial_scales / length.squared()                        # [4] Scalar+[T]
    derivative_response = (weights * factor * response * samples).mean(axis=0)   # Odd+[T]
    local += (coframe | derivative_response) / radius                # [4] Chiral+[T]
    # The interpolated rotor changes both its direction and its length before normalization.
    sample_response = factor * (response.reverse() * derivative).cast(Chiral)   # [4] Chiral+[T]
    sample_response -= 2 * samples * (current & response.dual()) / length.squared()   # [4] Chiral+[T]
    # The vacuum potential responds to the normalized scalar part.
    sample_response += 2 * pion_mass ** 2 * (1 / length - samples * samples.select[0] / length ** 3)   # [4] Chiral+[T]
    local += (quadrature * (weights * sample_response)[:, None]).mean(axis=0)   # [4] Chiral+[T]
    gradient = (incidence.adjugate() * local).sum(axis=0)            # Chiral+[V]
    return (gradient * field.reverse()).restrict[2].dual()           # Momentum-[V]


def oriented_volume(first: Chiral, second: Chiral, third: Chiral, fourth: Chiral) -> Scalar:
    """The oriented volume that four unit rotors span among the rotors."""
    second = (first.reverse() * second).restrict[2]                  # [...] Rate+
    third = (first.reverse() * third).restrict[2]                    # [...] Rate+
    fourth = (first.reverse() * fourth).restrict[2]                  # [...] Rate+
    return -(second.commutator(third) & fourth.dual())               # [...] Scalar+


@partial(jax.jit, static_argnames=("topology",))
def winding(topology: Simplicial, field: Chiral, target: Chiral) -> Scalar:
    """The integer winding of the field, counting oriented tetrahedra whose four corner rotors enclose `target`."""
    corners = topology.incidence[3, 0] * field                       # [4] Chiral+[T]
    determinant = oriented_volume(corners[0], corners[1], corners[2], corners[3])   # Scalar+[T]
    # Cramer's weights locate the target in each tetrahedral cone without reading out rotor coordinates.
    replaced = where(np.eye(4, dtype=bool)[..., None], target + corners[0] * 0, corners[None, :])   # [4, 4] Chiral+[T]
    weights = oriented_volume(replaced[:, 0], replaced[:, 1], replaced[:, 2], replaced[:, 3]) / determinant   # [4] Scalar+[T]
    inside = np.all(weights > 0, axis=0)
    signs = where(determinant > 0, determinant * 0 + 1, determinant * 0 - 1)   # Scalar+[T]
    return where(inside, signs, 0).sites.sum()                       # [] Scalar+


@partial(jax.jit, static_argnames=("topology",))
def baryon_density(
    topology: Simplicial,
    coframe: Plane,
    vertices: Point,
    radius: float,
    field: Chiral,
) -> SpatialVolume4:
    """The winding by volume at each corner of every tetrahedron, which a mirror of space reverses."""
    current = spatial_current(topology, coframe, radius, field)      # [4] SpatialCurrent+[T]
    swept = current.squared().restrict[4] / 2                        # [4] Quadvector+[T]
    volume = (swept * current).cast(SpatialVolume)                   # [4] SpatialVolume+[T]
    radials = (topology.incidence[3, 0] * vertices).dual_inverse()   # [4] Plane+[T]
    return (radials ^ volume) / (6 * np.pi ** 2)                     # [4] SpatialVolume4+[T]


@partial(jax.jit, static_argnames=("topology",))
def energy_density(
    topology: Simplicial,
    coframe: Plane,
    radial_scales: Scalar,
    radius: float,
    pion_mass: float,
    field: Chiral,
    rate: Rate,
) -> Scalar:
    """The cell-averaged Skyrme energy density combines kinetic, Dirichlet, quartic Skyrme, and pion-mass terms."""
    incidence = topology.incidence[3, 0]                             # [4] Scalar+[T <- V]
    corners = incidence * field                                      # [4] Chiral+[T]
    derivative = (coframe * corners).sum(axis=0) / radius            # Odd+[T]
    corner_current = (derivative * corners.reverse()).restrict[3]    # [4] SpatialCurrent+[T]
    turning = incidence * rate                                       # [4] Rate+[T]
    temporal = mv.t ^ turning                                        # [4] Current+[T]
    cross = temporal.anticommutator(corner_current).restrict[4]      # [4] Quadvector+[T]
    kinetic = (-(temporal & temporal.dual()) - (cross & cross.dual())).mean(axis=0)   # Scalar+[T]
    samples = (quadrature * corners[None, :]).sum(axis=1)            # [4] Chiral+[T]
    length = samples.norm()                                          # [4] Scalar+[T]
    current = (derivative * samples.reverse()).restrict[3] * radial_scales / length.squared()   # [4] SpatialCurrent+[T]
    potential = (-skyrme_lagrangian_density(current) + 2 * pion_mass ** 2 * (1 - samples.select[0] / length)) / radial_scales ** 4   # [4] Scalar+[T]
    return kinetic + potential.mean(axis=0)                          # Scalar+[T]


def radial_equation(distance: Scalar, angle: Scalar, slope: Scalar, radius: float, pion_mass: float) -> Scalar:
    """A stationary hedgehog balances radial strain, angular strain, their Skyrme coupling, and the pion potential."""
    shell_radius = radius * (distance / radius).sin()                # [...] Scalar+
    shell_slope = (distance / radius).cos()                          # [...] Scalar+
    sine_squared = angle.sin().squared()                             # [...] Scalar+
    return (
        -2 * shell_radius * shell_slope * slope
        - (2 * angle).sin() * (slope.squared() - 1 - sine_squared / shell_radius.squared())
        + pion_mass ** 2 * shell_radius.squared() * angle.sin()
    ) / (shell_radius.squared() + 2 * sine_squared)                  # [...] Scalar+


@jax.jit
def nucleon(
    vertices: Point,
    radius: float,
    radial_nodes: np.ndarray,
    angles: np.ndarray,
    slopes: np.ndarray,
) -> Chiral:
    """The equilibrium radial profile turns through a complete winding between the core and the antipodal vacuum."""
    rotor = rotor_of(vertices)                                       # Chiral+[V]
    height, plane = rotor.select[0], rotor.restrict[2]               # Scalar+[V], Rate+[V]
    length = plane.norm()                                            # Scalar+[V]
    distance = radius * height.clip(-1, 1).arccos()                  # Scalar+[V]
    angle, _ = profile_at(distance, radial_nodes, angles, slopes)    # Scalar+[V], Scalar+[V]
    direction = plane / where(length > 0, length, length * 0 + 1)    # Rate+[V]
    field = (direction * angle).exp()                                # Chiral+[V]
    # At either pole the turning plane disappears, while the full rotor has a definite scalar limit.
    limit = where(height > 0, height * 0 - 1, height * 0 + 1)        # Scalar+[V]
    return where(length > 0, field, limit)                           # Chiral+[V]


@jax.jit
def nucleon_rate(
    vertices: Point,
    velocity: Point,
    radius: float,
    radial_nodes: np.ndarray,
    angles: np.ndarray,
    slopes: np.ndarray,
) -> Rate:
    """The turning rate of a displaced hedgehog combines its radial profile slope and the turning of its radial plane."""
    rotor, change = rotor_of(vertices), rotor_of(velocity)           # Chiral+[V], Chiral+[V]
    height, plane = rotor.select[0], rotor.restrict[2]               # Scalar+[V], Rate+[V]
    length = plane.norm()                                            # Scalar+[V]
    distance = radius * height.clip(-1, 1).arccos()                  # Scalar+[V]
    angle, slope = profile_at(distance, radial_nodes, angles, slopes)   # Scalar+[V], Scalar+[V]
    denominator = where(length > 0, length, length * 0 + 1)          # Scalar+[V]
    direction = plane / denominator                                  # Rate+[V]
    plane_change = change.restrict[2]                                # Rate+[V]
    direction_change = (plane_change - direction * (plane_change & direction.dual())) / denominator   # Rate+[V]
    angle_change = -radius * slope * change.select[0] / denominator  # Scalar+[V]
    field = nucleon(vertices, radius, radial_nodes, angles, slopes)  # Chiral+[V]
    field_change = direction * angle_change * field + direction_change * angle.sin()   # Chiral+[V]
    field_change = where(length > 0, field_change, -radius * slope * plane_change)   # Chiral+[V]
    return (field_change * field.reverse()).restrict[2]              # Rate+[V]


def rational_map_direction(direction: Rate, baryon_number: int) -> Rate:
    """Homogeneous rational maps of degrees one through four act in the real `even(ad)` subalgebra of `internal`."""
    phase = mv.ad                                                    # [] Rate+
    component_de = direction & mv.de.dual()                          # Scalar+[V]
    component_ea = direction & mv.ea.dual()                          # Scalar+[V]
    component_ad = direction & mv.ad.dual()                          # Scalar+[V]
    # Two-chart stereographic coordinates avoid singularities at both poles of the two-sphere.
    south = component_ad <= 0
    u = where(south, component_de + component_ea * phase, 1 + component_ad + phase * 0)   # Chiral+[V]
    v = where(south, 1 - component_ad + phase * 0, component_de - component_ea * phase)   # Chiral+[V]
    if baryon_number == 1:
        numerator, denominator_part = u, v                           # Chiral+[V], Chiral+[V]
    elif baryon_number == 2:
        numerator, denominator_part = u * u, v * v                   # Chiral+[V], Chiral+[V]
    elif baryon_number == 3:
        scale = np.sqrt(3.0) * phase                                 # [] Rate+
        numerator = scale * u * u * v - v * v * v                    # Chiral+[V]
        denominator_part = u * u * u - scale * u * v * v             # Chiral+[V]
    else:
        scale = 2.0 * np.sqrt(3.0) * phase                           # [] Rate+
        u_squared, v_squared = u * u, v * v                          # Chiral+[V], Chiral+[V]
        numerator = u_squared * u_squared + scale * u_squared * v_squared + v_squared * v_squared   # Chiral+[V]
        denominator_part = u_squared * u_squared - scale * u_squared * v_squared + v_squared * v_squared   # Chiral+[V]
    p_squared = numerator.scalar_norm_squared()                      # Scalar+[V]
    q_squared = denominator_part.scalar_norm_squared()               # Scalar+[V]
    norm_sum = p_squared + q_squared                                 # Scalar+[V]
    denominator = where(norm_sum > 0, norm_sum, norm_sum * 0 + 1)    # Scalar+[V]
    product = 2 * numerator * denominator_part.reverse()             # Chiral+[V]
    mapped_de = product.select[0] / denominator                      # Scalar+[V]
    mapped_ea = (product.restrict[2] & phase.dual()) / denominator   # Scalar+[V]
    mapped_ad = (p_squared - q_squared) / denominator                # Scalar+[V]
    return mapped_de * mv.de + mapped_ea * mv.ea + mapped_ad * mv.ad # Rate+[V]


@partial(jax.jit, static_argnames=("baryon_number",))
def rational_map_skyrmion(
    vertices: Point,
    radius: float,
    radial_nodes: np.ndarray,
    angles: np.ndarray,
    slopes: np.ndarray,
    baryon_number: int,
) -> Chiral:
    """Pairing an angular rational map with a stretched radial profile seeds a light nucleus of given baryon number."""
    rotor = rotor_of(vertices)                                       # Chiral+[V]
    height, plane = rotor.select[0], rotor.restrict[2]               # Scalar+[V], Rate+[V]
    length = plane.norm()                                            # Scalar+[V]
    distance = radius * height.clip(-1, 1).arccos()                  # Scalar+[V]
    max_distance = np.pi * radius
    fraction = distance / max_distance                               # Scalar+[V]
    stretch = float(baryon_number ** 0.4)
    scaled = max_distance * fraction / (stretch - (stretch - 1.0) * fraction)   # Scalar+[V]
    angle, _ = profile_at(scaled, radial_nodes, angles, slopes)      # Scalar+[V], Scalar+[V]
    direction = plane / where(length > 0, length, length * 0 + 1)    # Rate+[V]
    mapped = rational_map_direction(direction, baryon_number)        # Rate+[V]
    field = (mapped * angle).exp()                                   # Chiral+[V]
    limit = where(height > 0, height * 0 - 1, height * 0 + 1)        # Scalar+[V]
    return where(length > 0, field, limit)                           # Chiral+[V]


@partial(jax.jit, static_argnames=("topology", "n_steps"))
def relax_skyrmion(
    topology: Simplicial,
    coframe: Plane,
    volumes: Scalar,
    radial_scales: Scalar,
    radius: float,
    pion_mass: float,
    field: Chiral,
    step_time: float,
    n_steps: int,
) -> tuple[Chiral, Scalar]:
    """Arrested Newton flow on `Spin(3)` relaxes a topological seed to its nonlinear Skyrme energy minimum."""
    unit_field = field.normalized()                                  # Chiral+[V]
    zero_rate = (unit_field * 0).restrict[2]                         # Rate+[V]

    def step(_, carry):
        current_field, current_rate = carry
        torque = force(topology, coframe, volumes, radial_scales, radius, pion_mass, current_field, zero_rate)   # Momentum-[V]
        mass = inertia(topology, coframe, volumes, radius, current_field)   # (Momentum- <- Rate+)[V]
        acceleration = mass.batch().solve(torque.batch()).field()    # Rate+[V]
        power = (current_rate & torque).sites.sum()                  # [] Scalar+
        arrested_rate = current_rate * where(power > 0, mv.scalar(), 0)   # Rate+[V]
        next_rate = (arrested_rate + step_time * acceleration) * 0.96     # Rate+[V]
        next_field = ((next_rate * step_time).exp() * current_field).normalized()   # Chiral+[V]
        return next_field, next_rate

    relaxed, _ = jax.lax.fori_loop(0, n_steps, step, (unit_field, zero_rate))
    energy = potential_energy(topology, coframe, volumes, radial_scales, radius, pion_mass, relaxed)   # [] Scalar+
    return relaxed, energy


@partial(jax.jit, static_argnames=("topology", "n_substeps"))
def advance(
    topology: Simplicial,
    coframe: Plane,
    volumes: Scalar,
    radial_scales: Scalar,
    radius: float,
    pion_mass: float,
    field: Chiral,
    momentum: Momentum,
    step_time: float,
    n_substeps: int,
) -> tuple[Chiral, Momentum]:
    """One compiled frame advances the chiral field and momentum under fourth-order Munthe-Kaas stepping."""
    @jax.jit
    def rates(current_field: Chiral, current_momentum: Momentum) -> tuple[Rate, Momentum]:
        mass = inertia(topology, coframe, volumes, radius, current_field)   # (Momentum- <- Rate+)[V]
        rate = mass.batch().solve(current_momentum.batch()).field()  # Rate+[V]
        load = force(topology, coframe, volumes, radial_scales, radius, pion_mass, current_field, rate)   # Momentum-[V]
        return rate, load + 2 * rate.commutator(current_momentum)

    def step(_, state):
        current_field, current_momentum = state
        return left_rkmk4(current_field, current_momentum, step_time, rates, jax.lax.scan)

    return jax.lax.fori_loop(0, n_substeps, step, (field.normalized(), momentum))


def dynamics(
    topology: Simplicial,
    coframe: Plane,
    volumes: Scalar,
    radial_scales: Scalar,
    radius: float,
    pion_mass: float,
    initial: Chiral,
    momentum: Momentum,
    step_time: float,
    n_substeps: int,
    n_frames: int,
) -> Iterator[tuple[Chiral, Momentum]]:
    """Yields the chiral field and its conjugate momentum under inertial, undamped Skyrme dynamics."""
    field = initial.normalized()                                     # Chiral+[V]
    yield field, momentum
    for _ in range(n_frames - 1):
        field, momentum = advance(
            topology, coframe, volumes, radial_scales, radius, pion_mass,
            field, momentum, step_time, n_substeps,
        )
        yield field, momentum


def baryon_shape_moments(
    topology: Simplicial,
    coframe: Plane,
    vertices: Point,
    volumes: Scalar,
    cells: Scalar,
    radius: float,
    field: Chiral,
) -> tuple[Scalar, Scalar, Scalar, Scalar]:
    """Rotation-invariant multipole moments measure principal second moments, core hollowness, octupole strength, and hexadecapole strength."""
    signed = baryon_density(topology, coframe, vertices, radius, field) & mv.xyzw.dual()   # [4] Scalar+[T]
    weight = (topology.incidence[3, 0].adjugate() * (volumes * signed.abs() / 4)).sum(axis=0)   # Scalar+[V]
    total_weight = weight.sites.sum()                                # [] Scalar+
    vertex_density = (weight / cells).batch()                        # [V] Scalar+
    center_index = (mv.w & vertices).batch().argmax()
    hollow_ratio = vertex_density[center_index] / vertex_density.max()   # [] Scalar+

    # Project vertices onto the three-dimensional tangent space at `origin` and centre on the baryon distribution.
    tangent = (vertices - origin * (mv.w & vertices)).cast(TangentPoint)   # TangentPoint-[V]
    centroid = (weight * tangent).sites.sum() / total_weight         # [] TangentPoint-
    offset = tangent - centroid                                      # TangentPoint-[V]
    # The second-moment duality map separates oblate tori from isotropic polyhedra.
    second_moment = (weight * offset * (TangentPlane & offset)).sites.sum() / total_weight   # [] TangentPoint- <- TangentPlane+
    quadrupole_eigenvalues, _ = (TangentPlane & second_moment(TangentPlane)).eigh()   # [3] Scalar+, [3] TangentPlane+

    # Rotation-invariant traceless octupole and hexadecapole moments come from pairing offsets against spatial planes.
    coordinates = tangent_planes & offset                            # [3] Scalar+[V]
    radius_squared = coordinates.squared().sum(axis=0)               # Scalar+[V]
    mean_radius_squared = (weight * radius_squared).sites.sum() / total_weight   # [] Scalar+
    mean_radius_fourth = (weight * radius_squared.squared()).sites.sum() / total_weight   # [] Scalar+
    identity = np.eye(3)

    third_moment = (
        weight * coordinates[:, None, None] * coordinates[None, :, None] * coordinates[None, None, :]
    ).sites.sum() / total_weight                                     # [3, 3, 3] Scalar+
    third_trace = (third_moment * identity[None, :, :]).sum(axis=(1, 2))   # [3] Scalar+
    octupole = third_moment - (
        third_trace[:, None, None] * identity[None, :, :]
        + third_trace[None, :, None] * identity[:, None, :]
        + third_trace[None, None, :] * identity[:, :, None]
    ) / 5                                                            # [3, 3, 3] Scalar+
    octupole_norm = octupole.squared().sum(axis=(0, 1, 2)).square_root() / (
        mean_radius_squared * mean_radius_squared.square_root()
    )                                                                # [] Scalar+

    fourth_moment = (
        weight
        * coordinates[:, None, None, None]
        * coordinates[None, :, None, None]
        * coordinates[None, None, :, None]
        * coordinates[None, None, None, :]
    ).sites.sum() / total_weight                                     # [3, 3, 3, 3] Scalar+
    fourth_contracted = (fourth_moment * identity[None, None, :, :]).sum(axis=(2, 3))   # [3, 3] Scalar+
    fourth_trace = (fourth_contracted * identity).sum(axis=(0, 1))   # [] Scalar+
    fourth_traceless = fourth_contracted - (fourth_trace / 3) * identity   # [3, 3] Scalar+
    isotropic_fourth = (
        identity[:, :, None, None] * identity[None, None, :, :]
        + identity[:, None, :, None] * identity[None, :, None, :]
        + identity[:, None, None, :] * identity[None, :, :, None]
    )
    quadrupole_part = (
        fourth_traceless[:, :, None, None] * identity[None, None, :, :]
        + fourth_traceless[:, None, :, None] * identity[None, :, None, :]
        + fourth_traceless[:, None, None, :] * identity[None, :, :, None]
        + fourth_traceless[None, :, :, None] * identity[:, None, None, :]
        + fourth_traceless[None, :, None, :] * identity[:, None, :, None]
        + fourth_traceless[None, None, :, :] * identity[:, :, None, None]
    ) / 7                                                            # [3, 3, 3, 3] Scalar+
    hexadecapole = fourth_moment - quadrupole_part - (fourth_trace / 15) * isotropic_fourth   # [3, 3, 3, 3] Scalar+
    hexadecapole_norm = hexadecapole.squared().sum(axis=(0, 1, 2, 3)).square_root() / mean_radius_fourth   # [] Scalar+
    return quadrupole_eigenvalues, hollow_ratio, octupole_norm, hexadecapole_norm


def two_nucleon_separation(
    topology: Simplicial,
    coframe: Plane,
    vertices: Point,
    volumes: Scalar,
    radius: float,
    axis_plane: Plane,
    field: Chiral,
) -> Scalar:
    """The baryon-density-weighted separation measures the distance between two nucleons along `axis_plane`."""
    signed = baryon_density(topology, coframe, vertices, radius, field) & mv.xyzw.dual()   # [4] Scalar+[T]
    weight = (topology.incidence[3, 0].adjugate() * (volumes * signed.abs() / 4)).sum(axis=0)   # Scalar+[V]
    displacement = (axis_plane & vertices).abs()                     # Scalar+[V]
    return 2 * radius * (weight * displacement).sites.sum() / weight.sites.sum()   # [] Scalar+
