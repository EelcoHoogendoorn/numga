"""Scenarios compute nuclear binding curves, Iron-peak turnover, sextic stabilization, mirror splitting, and Coulomb breakup.

Each scenario builds its closed three-sphere simplicial topology and spacetime operators through `binding.py`,
initializes polyhedral rational-map, alpha-cluster, two-shell, and diproton seeds, relaxes nuclei self-consistently
under Skyrme, sextic, and electrostatic Coulomb pressure, and fits the resulting energies per nucleon to the
Bethe–Weizsäcker volume, surface, and Coulomb law.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from functools import partial, reduce
from operator import mul
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from numga import stack, where
from numga.topology import Simplicial
from examples.standard_model.nuclear_skyrmions import binding as core
from examples.util import shapes

mv = core.mv

# Generic target rotor in `Spin(3)` used for exact integer topological winding counts.
target = (mv.ad * 0.71 + mv.de * 0.31 + mv.ea * 0.19).exp()          # [] Chiral+

# Light-to-medium nuclear sequence (`B = 1..16`) and sextic subset.
baryons_full = np.array([1, 2, 3, 4, 5, 6, 7, 8, 12, 16])            # [...]
charges_full = np.array([1.0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 6.0, 8.0])   # [...]
baryons_sextic = np.array([1, 2, 3, 4, 7, 8])                        # [6]
charges_sextic = np.array([1.0, 1.0, 1.5, 2.0, 3.5, 4.0])            # [6]
gallery_baryons = (1, 2, 3, 4, 7, 8, 12, 16)

# Physical model parameters on focused three-spheres.
study_radius = 6.5
study_focus = 0.62
study_pion_mass = 0.0
alpha_sweep = np.array([0.0, 25.0, 110.0, 195.0])                    # [4]
sextic_sweep = np.array([0.0, 7500.0, 20000.0, 40000.0])             # [4]
sextic_charged_alpha = 380.0
mirror_alphas = np.array([0.0, 22.0, 44.0, 66.0, 88.0, 110.0])       # [6]

composed_factors = {
    14: (7, 2),
    28: (7, 4),
    32: (8, 4),
    36: (6, 6),
    40: (5, 8),
    42: (7, 6),
    48: (4, 12),
    49: (7, 7),
}
iron_bracket_partitions = {
    48: (12, 36),
    56: (14, 42),
    64: (16, 48),
}


@dataclass(frozen=True)
class StudyResult:
    """Saved figure paths and numerical tables from a full nuclear-binding study."""

    chart_path: Path
    gallery_path: Path
    fission_path: Path
    skyrme_energies: np.ndarray
    coulomb_energies: np.ndarray
    windings: np.ndarray
    sextic_binding_pct: np.ndarray
    sextic_charged_pct: np.ndarray
    mirror_charges: tuple[float, float]
    mirror_coulomb_h3: np.ndarray
    mirror_coulomb_he3: np.ndarray
    fission_energies: np.ndarray
    fission_radii: np.ndarray
    fission_windings: np.ndarray


# --- three-sphere topologies and Skyrmion initializers --------------------------------
def spherical_universe() -> tuple[Simplicial, core.Point]:
    """Regular 600-cell geometry supplies uniform unit-antinorm sites on the three-sphere."""
    topology, coordinates = shapes.polytope((3, 3, 5))
    return topology, mv(core.Plane, coordinates).dual().field()      # Point-[V]


def cubical_universe(n_axis: int, focus: float) -> tuple[Simplicial, core.Point]:
    """Stereographically focused hypercube boundary tiles the three-sphere around `origin`."""
    axis = np.linspace(-1, 1, n_axis)                                # [n_axis]
    box, coordinates = shapes.box([axis] * 4)
    boundary = box.border
    keep, corners = np.unique(boundary.elements[-1], return_inverse=True)
    topology = Simplicial(len(keep), corners.reshape(boundary.elements[-1].shape))
    vertices = mv(core.Plane, coordinates[keep]).dual().field()      # Point-[V]
    vertices = vertices / vertices.dual_inverse().norm()             # Point-[V]
    height = mv.w & vertices                                         # Scalar+[V]
    focus_squared = focus ** 2
    denominator = 1 + focus_squared + (1 - focus_squared) * height   # Scalar+[V]
    radial = core.origin * ((1 - focus_squared) + (1 + focus_squared) * height)   # Point-[V]
    transverse = 2 * focus * (vertices - core.origin * height)       # Point-[V]
    return topology, (radial + transverse) / denominator


def rational_map_direction(direction: core.Rate, baryon_number: int) -> core.Rate:
    """Houghton–Manton–Sutcliffe homogeneous rational maps in `even(ad)` map unit spheres onto degree-`B` shells."""
    phase = mv.ad                                                    # [] Rate+
    nx = direction & mv.de.dual()                                    # Scalar+[V]
    ny = direction & mv.ea.dual()                                    # Scalar+[V]
    nz = direction & mv.ad.dual()                                    # Scalar+[V]
    # Two stereographic charts avoid coordinate poles on both hemispheres of the two-sphere.
    south = nz <= 0                                                  # [V]
    u = where(south, nx + ny * phase, 1 + nz + phase * 0)            # Chiral+[V]
    v = where(south, 1 - nz + phase * 0, nx - ny * phase)            # Chiral+[V]
    if baryon_number == 1:
        p, q = u, v
    elif baryon_number == 2:
        p, q = u * u, v * v
    elif baryon_number == 3:
        coefficient = np.sqrt(3.0) * phase                           # [] Rate+
        p = coefficient * u * u * v - v * v * v                      # Chiral+[V]
        q = u * u * u - coefficient * u * v * v                      # Chiral+[V]
    elif baryon_number == 4:
        coefficient = 2.0 * np.sqrt(3.0) * phase                     # [] Rate+
        u2, v2 = u * u, v * v                                        # Chiral+[V], Chiral+[V]
        p = u2 * u2 + coefficient * u2 * v2 + v2 * v2                # Chiral+[V]
        q = u2 * u2 - coefficient * u2 * v2 + v2 * v2                # Chiral+[V]
    elif baryon_number == 5:
        u2, v2 = u * u, v * v                                        # Chiral+[V], Chiral+[V]
        u4, v4 = u2 * u2, v2 * v2                                    # Chiral+[V], Chiral+[V]
        p = u * (u4 + 3.94 * u2 * v2 + 3.07 * v4)                    # Chiral+[V]
        q = v * (3.07 * u4 - 3.94 * u2 * v2 + v4)                    # Chiral+[V]
    elif baryon_number == 6:
        u2, v2 = u * u, v * v                                        # Chiral+[V], Chiral+[V]
        u4, v4 = u2 * u2, v2 * v2                                    # Chiral+[V], Chiral+[V]
        imaginary_shift = 0.16 * phase                               # [] Rate+
        p = v2 * (u4 + imaginary_shift * v4)                         # Chiral+[V]
        q = u2 * (imaginary_shift * u4 + v4)                         # Chiral+[V]
    elif baryon_number == 7:
        u2, v2 = u * u, v * v                                        # Chiral+[V], Chiral+[V]
        u5, v5 = u2 * u2 * u, v2 * v2 * v                            # Chiral+[V], Chiral+[V]
        p = u5 * u2 - 7 * u2 * v5                                    # Chiral+[V]
        q = 7 * u5 * v2 + v5 * v2                                    # Chiral+[V]
    elif baryon_number == 8:
        u2, v2 = u * u, v * v                                        # Chiral+[V], Chiral+[V]
        u6, v6 = u2 * u2 * u2, v2 * v2 * v2                          # Chiral+[V], Chiral+[V]
        p = v2 * (u6 - 0.14 * v6)                                    # Chiral+[V]
        q = u2 * (0.14 * u6 + v6)                                    # Chiral+[V]
    elif baryon_number == 12:
        u3, v3 = u * u * u, v * v * v                                # Chiral+[V], Chiral+[V]
        u6, v6 = u3 * u3, v3 * v3                                    # Chiral+[V], Chiral+[V]
        u9, v9 = u6 * u3, v6 * v3                                    # Chiral+[V], Chiral+[V]
        u12, v12 = u6 * u6, v6 * v6                                  # Chiral+[V], Chiral+[V]
        even = u12 - 46.02 * u6 * v6 + v12                           # Chiral+[V]
        odd = 20.53 * (u9 * v3 + u3 * v9)                            # Chiral+[V]
        p, q = even - odd, even + odd                                # Chiral+[V], Chiral+[V]
    else:
        u2, v2 = u * u, v * v                                        # Chiral+[V], Chiral+[V]
        u4, v4 = u2 * u2, v2 * v2                                    # Chiral+[V], Chiral+[V]
        u8, v8 = u4 * u4, v4 * v4                                    # Chiral+[V], Chiral+[V]
        u12, v12 = u8 * u4, v8 * v4                                  # Chiral+[V], Chiral+[V]
        u16, v16 = u8 * u8, v8 * v8                                  # Chiral+[V], Chiral+[V]
        even = u16 - 117.33 * u8 * v8 + v16                          # Chiral+[V]
        odd = 40.18 * (u12 * v4 + u4 * v12)                          # Chiral+[V]
        p, q = even - odd, even + odd                                # Chiral+[V], Chiral+[V]
    p_squared, q_squared = p.scalar_norm_squared(), q.scalar_norm_squared()   # Scalar+[V], Scalar+[V]
    denominator = where(p_squared + q_squared > 0, p_squared + q_squared, p_squared * 0 + 1)   # Scalar+[V]
    product = 2 * p * q.reverse()                                    # Chiral+[V]
    rx = product.select[0] / denominator                             # Scalar+[V]
    ry = (product.restrict[2] & phase.dual()) / denominator          # Scalar+[V]
    rz = (p_squared - q_squared) / denominator                       # Scalar+[V]
    return rx * mv.de + ry * mv.ea + rz * mv.ad


@partial(jax.jit, static_argnames=("baryon_number",))
def rational_map_skyrmion(vertices: core.Point, radius: float, baryon_number: int) -> core.Chiral:
    """Conformal radial profile paired with a degree-`B` rational map initializes a positive-winding Skyrmion."""
    rotor = core.rotor_of(vertices)                                  # Chiral+[V]
    height, plane = rotor.select[0], rotor.restrict[2]               # Scalar+[V], Rate+[V]
    length = plane.norm()                                            # Scalar+[V]
    direction = plane / where(length > 0, length, length * 0 + 1)    # Rate+[V]
    mapped = rational_map_direction(direction, baryon_number)        # Rate+[V]
    width = 2.0 * radius / (1.15 * float(baryon_number) ** 0.38)
    near = 1 + height                                                # Scalar+[V]
    far = (width ** 2) * (1 - height)                                # Scalar+[V]
    denominator = near + far                                         # Scalar+[V]
    scalar_part = (far - near) / denominator                         # Scalar+[V]
    bivector_part = 2 * width * length / denominator                 # Scalar+[V]
    return (scalar_part + bivector_part * mapped).normalized()


def compact_alpha_cube(vertices: core.Point, radius: float, core_radius: float) -> core.Chiral:
    """Dipole-decaying `B = 4` alpha cube with inverse-square tail avoids overlap spikes inside multi-alpha clusters."""
    rotor = core.rotor_of(vertices)                                  # Chiral+[V]
    height, plane = rotor.select[0], rotor.restrict[2]               # Scalar+[V], Rate+[V]
    length = plane.norm()                                            # Scalar+[V]
    direction = plane / where(length > 0, length, length * 0 + 1)    # Rate+[V]
    mapped = rational_map_direction(direction, 4)                    # Rate+[V]
    width = 2.0 * radius / core_radius
    near = (1 + height).squared()                                    # Scalar+[V]
    far = (width ** 4) * (1 - height).squared()                      # Scalar+[V]
    denominator = near + far                                         # Scalar+[V]
    scalar_part = (far - near) / denominator                         # Scalar+[V]
    bivector_part = 2 * (width ** 2) * length.squared() / denominator   # Scalar+[V]
    return (scalar_part + bivector_part * mapped).normalized()


def alpha_cluster_skyrmion(
    vertices: core.Point,
    radius: float,
    baryon_number: int,
    cluster_radius: float,
) -> core.Chiral:
    """Product ansatz places compact `B = 4` alpha cubes in attractive relative isospin orientations for `B = 8, 12, 16`."""
    core_radius = 1.65
    if baryon_number == 8:
        left_shift = (mv.yw * (-cluster_radius / 2)).exp()           # [] Motor+
        right_shift = (mv.yw * (cluster_radius / 2)).exp()           # [] Motor+
        isospin_flip = (mv.de * (np.pi / 2)).exp()                   # [] Chiral+
        left = compact_alpha_cube(left_shift << vertices, radius, core_radius)   # Chiral+[V]
        right = isospin_flip >> compact_alpha_cube(right_shift << vertices, radius, core_radius)   # Chiral+[V]
        return (left * right).normalized()
    if baryon_number == 12:
        cubes = []
        for index in range(3):
            angle = 2.0 * np.pi * index / 3.0
            turn = (mv.xy * (-angle / 2)).exp()                      # [] Motor+
            axis = turn >> mv.xw                                     # [] Bivector+
            shift = (axis * (cluster_radius / 2)).exp()              # [] Motor+
            # Cyclic 120-degree spatial and isospin alignment puts all three touching alpha faces in attractive phase.
            isospin_turn = (mv.ad * (angle / 2)).exp() * (mv.de * (np.pi / 2)).exp()   # [] Chiral+
            cubes.append(isospin_turn >> compact_alpha_cube(shift << vertices, radius, core_radius))
        return reduce(mul, cubes).normalized()
    axes = (
        (mv.xw + mv.yw + mv.zw) / np.sqrt(3.0),
        (mv.xw - mv.yw - mv.zw) / np.sqrt(3.0),
        (-mv.xw + mv.yw - mv.zw) / np.sqrt(3.0),
        (-mv.xw - mv.yw + mv.zw) / np.sqrt(3.0),
    )
    isospin_rotors = (mv.scalar(), mv.de, mv.ea, mv.ad)
    cubes = [
        iso >> compact_alpha_cube((axis * (cluster_radius / 2)).exp() << vertices, radius, core_radius)
        for axis, iso in zip(axes, isospin_rotors)
    ]
    return reduce(mul, cubes).normalized()


def composed_rational_map(direction: core.Rate, degree: int) -> core.Rate:
    """Polyhedral rational maps and their compositions map unit spheres onto smooth degree-`B` shells."""
    if degree not in composed_factors:
        return rational_map_direction(direction, degree)
    outer_degree, inner_degree = composed_factors[degree]
    return rational_map_direction(rational_map_direction(direction, inner_degree), outer_degree)


def iron_bracket_shells(baryon_number: int) -> tuple[int, int]:
    """Matched one-to-three two-shell rational-map partitions supply liquid-drop seeds bracketing `^56Fe`."""
    return iron_bracket_partitions[baryon_number]


def two_shell_skyrmion(
    vertices: core.Point,
    radius: float,
    inner_baryons: int,
    outer_baryons: int,
    outer_radius: float,
) -> core.Chiral:
    """Two-shell BPS liquid-drop Skyrmion joins inner and outer rational maps smoothly across the `f = pi` sphere."""
    rotor = core.rotor_of(vertices)                                  # Chiral+[V]
    height, plane = rotor.select[0], rotor.restrict[2]               # Scalar+[V], Rate+[V]
    length = plane.norm()                                            # Scalar+[V]
    direction = plane / where(length > 0, length, length * 0 + 1)    # Rate+[V]
    geodesic = radius * height.clip(-1, 1).arccos()                  # Scalar+[V]
    scaled = (geodesic / outer_radius).clip(0, 1)                    # Scalar+[V]
    # Smooth compacton profile drops from `2 * pi` to zero and crosses `pi` where the shell orientation switches.
    profile = 2 * np.pi * (1 - scaled.squared()).squared()           # Scalar+[V]
    inner_direction = composed_rational_map(direction, inner_baryons)   # Rate+[V]
    outer_direction = composed_rational_map(direction, outer_baryons)   # Rate+[V]
    mapped = where(profile > np.pi, inner_direction, outer_direction)   # Rate+[V]
    return (mapped * profile).exp()


def diproton_seed(vertices: core.Point, radius: float, separation: float) -> core.Chiral:
    """Two unit protons placed side by side in attractive relative isospin orientation seed Coulomb breakup."""
    left_shift = (mv.yw * (-separation / (2 * radius))).exp()        # [] Motor+
    right_shift = (mv.yw * (separation / (2 * radius))).exp()        # [] Motor+
    isospin_flip = (mv.de * (np.pi / 2)).exp()                       # [] Chiral+
    left_proton = rational_map_skyrmion(left_shift << vertices, radius, 1)   # Chiral+[V]
    right_proton = isospin_flip >> rational_map_skyrmion(right_shift << vertices, radius, 1)   # Chiral+[V]
    return (left_proton * right_proton).normalized()


# --- analysis and scenario runners ----------------------------------------------------
def sextic_pion_mass(sextic: float) -> float:
    """Matched BPS pion mass keeps the nucleon radius fixed as the sextic coupling grows toward the near-BPS limit."""
    return 1.05 * float(np.sqrt(max(sextic, 0.0) / 2500.0))


def fit_bethe_weizsacker(
    baryon_numbers: np.ndarray,
    charges: np.ndarray,
    energy_per_baryon: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Linear least-squares fit extracts Bethe–Weizsäcker volume, surface, and Coulomb coefficients."""
    baryon_values = np.asarray(baryon_numbers, dtype=np.float64)     # [...]
    charge_values = np.asarray(charges, dtype=np.float64)            # [...]
    energies = np.asarray(energy_per_baryon, dtype=np.float64)       # [...]
    design = np.column_stack((
        np.ones_like(baryon_values),
        baryon_values ** (-1.0 / 3.0),
        (charge_values ** 2 / baryon_values) * baryon_values ** (-1.0 / 3.0),
    ))                                                               # [..., 3]
    coefficients, _, _, _ = np.linalg.lstsq(design, energies, rcond=None)
    return coefficients, design @ coefficients


def binding_energy_curve(
    baryons: np.ndarray,
    charges: np.ndarray,
    skyrme_energies: np.ndarray,
    coulomb_energies: np.ndarray,
    neutron_mass: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Binding energy per nucleon relative to free protons and neutrons expresses the nuclear stability curve."""
    total_energies = skyrme_energies + coulomb_energies              # [...]
    proton_mass = float(total_energies[0])
    # Free-nucleon reference mass `Z * E(p) + (B - Z) * E(n)` cancels single-proton self-energy identically at `B = 1`.
    free_mass = charges * proton_mass + (baryons - charges) * neutron_mass   # [...]
    binding_per_baryon = (free_mass - total_energies) / baryons      # [...]
    mean_nucleon_mass = 0.5 * (proton_mass + neutron_mass)
    binding_pct = 100.0 * binding_per_baryon / mean_nucleon_mass     # [...]
    energy_per_baryon = total_energies / baryons                     # [...]
    return binding_per_baryon, binding_pct, energy_per_baryon


def binding_summary_curves(
    baryons: np.ndarray,
    charges: np.ndarray,
    alphas: np.ndarray,
    skyrme_grid: np.ndarray,
    coulomb_grid: np.ndarray,
    residual_index: int,
    n_dense: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Binding-energy percentages, dense Bethe–Weizsäcker curves, and shell residuals prepare the summary chart."""
    neutron_mass = float(skyrme_grid[0, 0])
    baryons_dense = np.linspace(2.0, float(np.max(baryons)), n_dense)   # [n_dense]
    charges_dense = 0.5 * baryons_dense                              # [n_dense]
    mask = baryons >= 2                                              # [...]
    n_multi = int(np.sum(mask))

    binding_curves = []
    fit_curves = []
    residuals_list = []
    for alpha_index, alpha_value in enumerate(alphas):
        _, binding_pct, energy_per_baryon = binding_energy_curve(
            baryons, charges, skyrme_grid[alpha_index], coulomb_grid[alpha_index], neutron_mass,
        )
        # Fit `E(B) / B` to volume, surface, and Coulomb scaling on `B >= 2`, fixing the Coulomb term to zero when neutral.
        if alpha_value == 0.0:
            design = np.column_stack((np.ones(n_multi), baryons[mask] ** (-1.0 / 3.0)))   # [n_multi, 2]
            volume_surface, _, _, _ = np.linalg.lstsq(design, energy_per_baryon[mask], rcond=None)
            coefficients = np.array([volume_surface[0], volume_surface[1], 0.0])   # [3]
        else:
            coefficients, _ = fit_bethe_weizsacker(baryons[mask], charges[mask], energy_per_baryon[mask])
        proton_mass = float(skyrme_grid[alpha_index, 0] + coulomb_grid[alpha_index, 0])
        mean_nucleon_mass = 0.5 * (proton_mass + neutron_mass)
        dense_energy = (
            coefficients[0]
            + coefficients[1] * baryons_dense ** (-1.0 / 3.0)
            + coefficients[2] * (charges_dense ** 2 / baryons_dense) * baryons_dense ** (-1.0 / 3.0)
        )                                                            # [n_dense]
        dense_free = (charges_dense * proton_mass + (baryons_dense - charges_dense) * neutron_mass) / baryons_dense   # [n_dense]
        fit_pct_dense = 100.0 * (dense_free - dense_energy) / mean_nucleon_mass   # [n_dense]
        predicted = (
            coefficients[0]
            + coefficients[1] * baryons[mask] ** (-1.0 / 3.0)
            + coefficients[2] * (charges[mask] ** 2 / baryons[mask]) * baryons[mask] ** (-1.0 / 3.0)
        )                                                            # [n_multi]
        free_multi = (charges[mask] * proton_mass + (baryons[mask] - charges[mask]) * neutron_mass) / baryons[mask]   # [n_multi]
        residuals = binding_pct[mask] - 100.0 * (free_multi - predicted) / mean_nucleon_mass   # [n_multi]
        binding_curves.append(binding_pct)
        fit_curves.append(fit_pct_dense)
        residuals_list.append(residuals)
    return (
        np.asarray(binding_curves),
        np.asarray(fit_curves),
        baryons_dense,
        residuals_list[residual_index],
    )


def rational_map_seeds(geom: core.SimplicialGeometry, baryons: np.ndarray) -> list[core.Chiral]:
    """Rational-map seeds supply one initial chiral field per baryon number in `baryons`."""
    return [rational_map_skyrmion(geom.vertices, geom.radius, int(baryon)) for baryon in baryons]


def relax_sequence(
    geom: core.SimplicialGeometry,
    baryons: np.ndarray,
    charges: np.ndarray,
    pion_mass: float,
    sextic: float,
    alpha_em: float,
    step_time: float,
    n_steps: int,
    n_cg_step: int,
    n_cg_final: int,
    seeds: list[core.Chiral],
) -> tuple[list[core.Chiral], core.Scalar, core.Scalar, core.Scalar, core.Scalar]:
    """Self-consistent arrested Newton relaxation solves the Skyrme, sextic, and Coulomb equilibrium across `baryons`."""
    fields, skyrme_list, coulomb_list, winding_list, residual_list = [], [], [], [], []
    for seed, baryon, charge in zip(seeds, baryons, charges):
        baryon_int = int(baryon)
        charge_fraction = float(charge) / float(baryon_int)
        step_b = step_time * (0.65 if baryon_int >= 12 else 1.0)
        steps_b = int(n_steps * (1.35 if baryon_int >= 12 else 1.0))
        if alpha_em > 0.0:
            relaxed, _, flux, skyrme_energy, coulomb_energy = core.relax_charged(
                geom, pion_mass, sextic, alpha_em, charge_fraction, seed,
                step_b, steps_b, n_cg_step, n_cg_final,
            )
            charge_density = core.spherical_baryon_charge(geom, relaxed, charge_fraction * core.chiral_unit, mv.t)   # Antiscalar-[V]
            neutral_charge = core.neutralize_charge(geom, charge_density)   # Antiscalar-[V]
            residual = (-(geom.topology.d[0].adjugate() * flux) - neutral_charge).dual_inverse().abs().batch().max()   # [] Scalar+
        else:
            relaxed, skyrme_energy = core.relax_neutral(geom, pion_mass, sextic, seed, step_b, steps_b)
            coulomb_energy = skyrme_energy * 0                       # [] Scalar+
            residual = skyrme_energy * 0                             # [] Scalar+
        jax.block_until_ready((relaxed, skyrme_energy, coulomb_energy))
        fields.append(relaxed)
        skyrme_list.append(skyrme_energy)
        coulomb_list.append(coulomb_energy)
        winding_list.append(core.winding(geom.topology, relaxed, target))
        residual_list.append(residual)
    return fields, stack(skyrme_list), stack(coulomb_list), stack(winding_list), stack(residual_list)


def mirror_nuclei_splitting(
    geom: core.SimplicialGeometry,
    field_b3: core.Chiral,
    pion_mass: float,
    sextic: float,
    alphas: np.ndarray,
    n_cg: int,
) -> tuple[core.Scalar, core.Scalar, core.Scalar, core.Scalar, core.Scalar, core.Scalar, core.Scalar, core.Scalar, core.Scalar]:
    """Isospin mirror reflection `a >>` splits `^3He` (`Q = +2`) above `^3H` (`Q = +1`) with equal strong energy."""
    field_he3 = field_b3                                             # Chiral+[V]
    # Reflecting across the internal plane `mv.a` preserves baryon winding `B = +3` while flipping third-component isospin.
    field_h3 = mv.a >> field_b3                                      # Chiral+[V]

    strong_he3 = core.potential_energy(
        geom.topology, geom.coframe, geom.volumes, geom.radial_scales, geom.radius, pion_mass, sextic, field_he3,
    )                                                                # [] Scalar+
    strong_h3 = core.potential_energy(
        geom.topology, geom.coframe, geom.volumes, geom.radial_scales, geom.radius, pion_mass, sextic, field_h3,
    )                                                                # [] Scalar+

    charge_he3, rot_he3 = core.gmn_charge_density(geom, field_he3, +0.5, sextic, mv.t)   # Antiscalar-[V], [] Scalar+
    charge_h3, rot_h3 = core.gmn_charge_density(geom, field_h3, -0.5, sextic, mv.t)      # Antiscalar-[V], [] Scalar+
    total_charge_he3 = charge_he3.sites.sum().dual_inverse()         # [] Scalar+
    total_charge_h3 = charge_h3.sites.sum().dual_inverse()           # [] Scalar+

    zero_potential = field_he3.select[0] * 0                         # Scalar+[V]
    potential_he3, flux_he3, _ = core.solve_coulomb_potential(geom, charge_he3, zero_potential, n_cg)
    potential_h3, flux_h3, _ = core.solve_coulomb_potential(geom, charge_h3, zero_potential, n_cg)
    res_he3 = (-(geom.topology.d[0].adjugate() * flux_he3) - core.neutralize_charge(geom, charge_he3)).dual_inverse().abs().batch().max()   # [] Scalar+
    res_h3 = (-(geom.topology.d[0].adjugate() * flux_h3) - core.neutralize_charge(geom, charge_h3)).dual_inverse().abs().batch().max()      # [] Scalar+
    gauss_max = stack((res_he3, res_h3)).max()                       # [] Scalar+

    unit_coulomb_he3 = 2 * np.pi * (potential_he3 & charge_he3).sites.sum()   # [] Scalar+
    unit_coulomb_h3 = 2 * np.pi * (potential_h3 & charge_h3).sites.sum()      # [] Scalar+
    coulomb_he3 = unit_coulomb_he3 * alphas                          # [...] Scalar+
    coulomb_h3 = unit_coulomb_h3 * alphas                            # [...] Scalar+
    return total_charge_h3, total_charge_he3, strong_h3, strong_he3, rot_h3, rot_he3, coulomb_h3, coulomb_he3, gauss_max


def coulomb_fission_seed(
    geom: core.SimplicialGeometry,
    pion_mass: float,
    sextic: float,
    baryon_number: int,
    cluster_radius: float,
    step_time: float,
    n_relax: int,
) -> tuple[core.Chiral, core.Momentum]:
    """Relaxed alpha-cluster nucleus seeds live Coulomb-driven nuclear fission."""
    cluster_seed = alpha_cluster_skyrmion(geom.vertices, geom.radius, baryon_number, cluster_radius)   # Chiral+[V]
    relaxed, _ = core.relax_neutral(geom, pion_mass, sextic, cluster_seed, step_time, n_relax)
    zero_momentum = (relaxed * 0).restrict[2].dual()                 # Momentum-[V]
    return relaxed, zero_momentum


def baryon_rms_radius(geom: core.SimplicialGeometry, field: core.Chiral) -> core.Scalar:
    """Root-mean-square geodesic distance from `origin` weighted by baryon density measures nuclear fragmentation."""
    signed = core.baryon_density(geom.topology, geom.coframe, geom.vertices, geom.radius, field) & mv.xyzw.dual()   # [4] Scalar+[T]
    weight = (geom.topology.incidence[3, 0].adjugate() * (geom.volumes * signed.abs() / 4)).sum(axis=0)   # Scalar+[V]
    height = (mv.w & geom.vertices).clip(-1, 1)                      # Scalar+[V]
    geodesic = geom.radius * height.arccos()                         # Scalar+[V]
    return ((weight * geodesic.squared()).sites.sum() / weight.sites.sum()).square_root()


def run_fission_trajectory(
    geom: core.SimplicialGeometry,
    pion_mass: float,
    sextic: float,
    alpha_em_fission: float,
    initial_field: core.Chiral,
    initial_momentum: core.Momentum,
    step_time: float,
    n_substeps: int,
    n_frames: int,
    n_cg: int,
) -> tuple[list[tuple[core.Chiral, core.FourVolume, core.Scalar]], core.Scalar, core.Scalar, core.Scalar]:
    """Live Coulomb fission trajectory collects visual frames alongside conserved energy, RMS radii, and windings."""
    chiral_half = 0.5 * core.chiral_unit                             # [] SpacetimeHanded-
    frames, energies, radii, windings = [], [], [], []
    for field, momentum, potential in core.coulomb_dynamics(
        geom, pion_mass, sextic, alpha_em_fission, 0.5,
        initial_field, initial_momentum, step_time, n_substeps, n_frames, n_cg,
    ):
        mass = core.inertia(geom.topology, geom.coframe, geom.volumes, geom.radius, sextic, field)   # (Momentum- <- Rate+)[V]
        rate = mass.batch().solve(momentum.batch()).field()          # Rate+[V]
        kinetic = (rate & momentum).sites.sum() / 2                  # [] Scalar+
        potential_val = core.potential_energy(
            geom.topology, geom.coframe, geom.volumes, geom.radial_scales, geom.radius, pion_mass, sextic, field,
        )                                                            # [] Scalar+
        charge = core.spherical_baryon_charge(geom, field, chiral_half, mv.t)   # Antiscalar-[V]
        coulomb_val = 2 * np.pi * alpha_em_fission * (potential & charge).sites.sum()   # [] Scalar+
        edge_electric = -(geom.topology.d[0] * potential)            # Scalar+[E]
        electric_density = core.electric_density_vertices(geom, edge_electric)   # Scalar+[V]
        baryon_field = core.baryon_density(geom.topology, geom.coframe, geom.vertices, geom.radius, field)   # [4] FourVolume+[T]
        frames.append((field, baryon_field, electric_density))
        energies.append(kinetic + potential_val + coulomb_val)
        radii.append(baryon_rms_radius(geom, field))
        windings.append(core.winding(geom.topology, field, target))
    return frames, stack(energies), stack(radii), stack(windings)


def save_study_outputs(
    geom_main: core.SimplicialGeometry,
    baryons_main: np.ndarray,
    charges_main: np.ndarray,
    neutral_fields: list[core.Chiral],
    skyrme_grid: np.ndarray,
    coulomb_grid: np.ndarray,
    baryons_l6: np.ndarray,
    sextic_values: np.ndarray,
    sextic_binding_pct: np.ndarray,
    sextic_charged_pct: np.ndarray,
    sextic_charged_label: str,
    mirror_coulomb_h3: np.ndarray,
    mirror_coulomb_he3: np.ndarray,
    geom_fission: core.SimplicialGeometry,
    fission_frames: list[tuple[core.Chiral, core.FourVolume, core.Scalar]],
    n_gallery_frames: int,
) -> tuple[Path, Path, Path]:
    """Saves the three-panel binding chart, locked-camera polyhedral gallery GIF, and live Coulomb fission GIF to `plots/`."""
    from examples.standard_model.nuclear_skyrmions import binding_render as render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    n_dense = 160
    residual_index = min(2, len(alpha_sweep) - 1)
    binding_curves, fit_curves, baryons_dense, residuals_pct = binding_summary_curves(
        baryons_main, charges_main, alpha_sweep, skyrme_grid, coulomb_grid, residual_index, n_dense,
    )
    figure = render.draw_iron_peak_summary(
        baryons_main, alpha_sweep, binding_curves, fit_curves, baryons_dense,
        baryons_l6, sextic_values, sextic_binding_pct, sextic_charged_pct, sextic_charged_label,
        mirror_alphas, mirror_coulomb_h3, mirror_coulomb_he3, residuals_pct,
    )
    chart_path = save_figure(figure, "nuclear_binding_curve_iron_peak")

    # Evolve live relativistic isospin precession under a fixed camera for the eight gallery nuclei.
    field_by_baryon = {int(baryon): field for baryon, field in zip(baryons_main, neutral_fields)}
    eye_by_baryon = {1: 0.56, 2: 0.68, 3: 0.78, 4: 0.88, 7: 1.08, 8: 1.16, 12: 1.38, 16: 1.54}
    omega_isospin, n_substeps = 0.36, 4
    dt_isospin = float(2.0 * np.pi / (omega_isospin * n_gallery_frames * n_substeps))
    zero_potential = neutral_fields[0].select[0] * 0                 # Scalar+[V]
    gallery_items = []
    for baryon in gallery_baryons:
        if baryon not in field_by_baryon:
            continue
        current_field = field_by_baryon[baryon]                      # Chiral+[V]
        initial_rate = omega_isospin * (core.isospin_plane - (current_field >> core.isospin_plane))   # Rate+[V]
        current_momentum = core.inertia(
            geom_main.topology, geom_main.coframe, geom_main.volumes, geom_main.radius, 0.0, current_field,
        )(initial_rate)                                              # Momentum-[V]
        current_potential = zero_potential                           # Scalar+[V]
        trajectory = []
        for frame_index in range(n_gallery_frames):
            baryon_field = core.baryon_density(
                geom_main.topology, geom_main.coframe, geom_main.vertices, geom_main.radius, current_field,
            )                                                        # [4] FourVolume+[T]
            trajectory.append((current_field, baryon_field))
            if frame_index < n_gallery_frames - 1:
                current_field, current_momentum, current_potential = core.advance_coulomb_dynamics(
                    geom_main, study_pion_mass, 0.0, 0.0, 0.5,
                    current_field, current_momentum, current_potential, dt_isospin, n_substeps, 0,
                )
        peak = float((trajectory[0][1] & mv.xyzw.dual()).abs().batch().max().to_array())
        floor_share = 0.20 if baryon <= 2 else (0.28 if baryon <= 8 else 0.25)
        gallery_items.append((trajectory, floor_share * peak, 0.42 * peak, eye_by_baryon[baryon]))

    gallery_path = save_animation(
        render.animate_binding_gallery(
            geom_main.topology, geom_main.coframe, geom_main.volumes, geom_main.cells,
            gallery_items, field_of_view=np.radians(118),
            panel_shape=(190, 190), n_cols=4,
        ),
        "nuclear_binding_gallery",
        SMOOTH_DURATION_MS,
        colors=256,
    )

    baryon_peak = float((fission_frames[0][1] & mv.xyzw.dual()).abs().batch().max().to_array())
    electric_reference = float(
        np.percentile(np.concatenate([density.to_array() for _, _, density in fission_frames]), 98.0)
    )
    fission_path = save_animation(
        render.animate_fission(
            geom_fission.topology, geom_fission.coframe, geom_fission.volumes, geom_fission.cells,
            iter(fission_frames), eye_distance=1.88, field_of_view=np.radians(122),
            baryon_range=(0.085 * baryon_peak, 0.24 * baryon_peak),
            electric_scale=0.68 * max(electric_reference, 1e-6),
            panel_shape=(280, 280), alpha_scale=5.6, electric_opacity=1.25,
        ),
        "nuclear_binding_fission",
        SMOOTH_DURATION_MS,
        colors=256,
    )
    return chart_path, gallery_path, fission_path


def run_study(
    n_axis_main: int,
    focus_main: float,
    n_relax_neutral: int,
    n_relax_coulomb: int,
    n_relax_sextic: int,
    step_time: float,
    n_axis_fission: int,
    focus_fission: float,
    fission_baryon: int,
    fission_alpha: float,
    fission_dt: float,
    fission_substeps: int,
    n_fission_frames: int,
    n_gallery_frames: int,
) -> StudyResult:
    """Executes all four nuclear-binding experiments and saves all plots and animations to shared `plots/`."""
    started = perf_counter()
    topology_main, vertices_main = cubical_universe(n_axis_main, focus_main)
    geom_main = core.simplicial_geometry(topology_main, vertices_main, study_radius, mv.t)
    V, E, F, T = topology_main.n_elements
    print(f"Main simplicial topology n_axis={n_axis_main}, focus={focus_main}, V={V}, T={T}", flush=True)

    # Neutral Skyrme sequence across `B = 1..16` and self-consistent Coulomb sweep across three nonzero couplings.
    n_alphas = len(alpha_sweep)
    n_baryons = len(baryons_full)
    skyrme_grid = np.zeros((n_alphas, n_baryons))                    # [n_alphas, n_baryons]
    coulomb_grid = np.zeros((n_alphas, n_baryons))                   # [n_alphas, n_baryons]
    windings_grid = np.zeros((n_alphas, n_baryons))                  # [n_alphas, n_baryons]

    initial_seeds = rational_map_seeds(geom_main, baryons_full)
    neutral_fields, skyrme_neutral, coulomb_neutral, winds_neutral, _ = relax_sequence(
        geom_main, baryons_full, charges_full, study_pion_mass, 0.0, 0.0,
        step_time, n_relax_neutral, 0, 0, initial_seeds,
    )
    skyrme_grid[0] = skyrme_neutral.to_array()
    coulomb_grid[0] = coulomb_neutral.to_array()
    windings_grid[0] = winds_neutral.to_array()

    for alpha_index in range(1, n_alphas):
        alpha_value = float(alpha_sweep[alpha_index])
        _, skyrme_alpha, coulomb_alpha, winds_alpha, _ = relax_sequence(
            geom_main, baryons_full, charges_full, study_pion_mass, 0.0, alpha_value,
            step_time, n_relax_coulomb, 14, 260, neutral_fields,
        )
        skyrme_grid[alpha_index] = skyrme_alpha.to_array()
        coulomb_grid[alpha_index] = coulomb_alpha.to_array()
        windings_grid[alpha_index] = winds_alpha.to_array()

    # Mirror-nucleus Coulomb mass splitting compares tritium against helium-3 on the relaxed `B = 3` tetrahedron.
    b3_index = int(np.where(baryons_full == 3)[0][0])
    q_h3, q_he3, strong_h3, strong_he3, _, _, coulomb_h3, coulomb_he3, mirror_gauss = mirror_nuclei_splitting(
        geom_main, neutral_fields[b3_index], study_pion_mass, 0.0, mirror_alphas, 260,
    )

    # Sextic BPS stabilization cures classic overbinding while preserving the alpha jump and turnover.
    n_sextic = len(sextic_sweep)
    n_sextic_baryons = len(baryons_sextic)
    sextic_seed_indices = [int(np.where(baryons_full == baryon)[0][0]) for baryon in baryons_sextic]
    sextic_fields = [neutral_fields[index] for index in sextic_seed_indices]
    sextic_binding_pct = np.zeros((n_sextic, n_sextic_baryons))      # [n_sextic, n_sextic_baryons]
    sextic_energies = np.zeros((n_sextic, n_sextic_baryons))         # [n_sextic, n_sextic_baryons]
    for sextic_index, sextic_value in enumerate(sextic_sweep):
        if sextic_value == 0.0:
            energies_sextic = np.array([skyrme_grid[0, index] for index in sextic_seed_indices])   # [n_sextic_baryons]
        else:
            pion_mass_sextic = sextic_pion_mass(float(sextic_value))
            dt_sextic = step_time / float(np.sqrt(1.0 + float(sextic_value) / 300.0 + 3.0 * pion_mass_sextic ** 2))
            sextic_fields, energies_extensor, _, _, _ = relax_sequence(
                geom_main, baryons_sextic, charges_sextic, pion_mass_sextic, float(sextic_value), 0.0,
                dt_sextic, n_relax_sextic, 0, 0, sextic_fields,
            )
            energies_sextic = energies_extensor.to_array()           # [n_sextic_baryons]
        _, binding_pct_sextic, _ = binding_energy_curve(
            baryons_sextic, charges_sextic, energies_sextic, np.zeros_like(energies_sextic), float(energies_sextic[0]),
        )
        sextic_binding_pct[sextic_index] = binding_pct_sextic
        sextic_energies[sextic_index] = energies_sextic

    # Charged sextic sequence confirms the preserved alpha jump and Coulomb turnover at realistic binding fraction.
    sextic_top = float(sextic_sweep[-1])
    pion_mass_top = sextic_pion_mass(sextic_top)
    dt_top = step_time / float(np.sqrt(1.0 + sextic_top / 300.0 + 3.0 * pion_mass_top ** 2))
    _, skyrme_sextic_charged, coulomb_sextic_charged, _, _ = relax_sequence(
        geom_main, baryons_sextic, charges_sextic, pion_mass_top, sextic_top, sextic_charged_alpha,
        dt_top, n_relax_coulomb, 14, 260, sextic_fields,
    )
    _, sextic_charged_pct, _ = binding_energy_curve(
        baryons_sextic, charges_sextic,
        skyrme_sextic_charged.to_array(), coulomb_sextic_charged.to_array(),
        float(sextic_energies[-1, 0]),
    )

    jax.clear_caches()
    gc.collect()

    # Live Coulomb-driven nuclear fission trajectory.
    topology_fission, vertices_fission = cubical_universe(n_axis_fission, focus_fission)
    geom_fission = core.simplicial_geometry(topology_fission, vertices_fission, study_radius, mv.t)
    cluster_radius = 2.40 / study_radius if fission_baryon == 8 else 2.05 / study_radius
    fission_start, fission_momentum = coulomb_fission_seed(
        geom_fission, study_pion_mass, 0.0, fission_baryon, cluster_radius, step_time, max(80, n_relax_neutral // 3),
    )
    fission_frames, fission_energies, fission_radii, fission_windings = run_fission_trajectory(
        geom_fission, study_pion_mass, 0.0, fission_alpha, fission_start, fission_momentum,
        fission_dt, fission_substeps, n_fission_frames, 36,
    )

    sextic_charged_label = rf"$c_6={sextic_top:.0f},\,\alpha={sextic_charged_alpha:.2g}$"
    chart_path, gallery_path, fission_path = save_study_outputs(
        geom_main, baryons_full, charges_full, neutral_fields,
        skyrme_grid, coulomb_grid,
        baryons_sextic, sextic_sweep, sextic_binding_pct, sextic_charged_pct, sextic_charged_label,
        coulomb_h3.to_array(), coulomb_he3.to_array(),
        geom_fission, fission_frames, n_gallery_frames,
    )

    elapsed = perf_counter() - started
    print(f"Completed nuclear binding study in {elapsed:.1f}s", flush=True)
    print(f"Outputs {chart_path}, {gallery_path}, {fission_path}", flush=True)

    # checks
    faddeev = np.array([core.bogomolny_bound(int(baryon), 0.0, 0.0) for baryon in baryons_full])   # [n_baryons]
    assert np.all(skyrme_grid[0] > faddeev)
    assert np.all(np.abs(windings_grid[0]) == baryons_full)
    assert skyrme_grid[0, 3] / 4 < skyrme_grid[0, 0]
    assert (q_he3 - 2.0).abs() < 0.08
    assert (q_h3 - 1.0).abs() < 0.08
    assert (strong_he3 - strong_h3).abs() < 1e-10
    assert (coulomb_he3[-1] - coulomb_h3[-1]) > 0
    assert mirror_gauss < 1e-11
    assert sextic_binding_pct[-1, 3] < sextic_binding_pct[0, 3]
    assert fission_radii[-1] > fission_radii[0]
    assert (fission_windings[-1].abs() - fission_baryon).abs() < 0.5
    assert ((fission_energies - fission_energies[0]).abs() / fission_energies[0]).max() < 2e-2

    return StudyResult(
        chart_path=chart_path,
        gallery_path=gallery_path,
        fission_path=fission_path,
        skyrme_energies=skyrme_grid,
        coulomb_energies=coulomb_grid,
        windings=windings_grid,
        sextic_binding_pct=sextic_binding_pct,
        sextic_charged_pct=sextic_charged_pct,
        mirror_charges=(float(q_h3.to_array()), float(q_he3.to_array())),
        mirror_coulomb_h3=coulomb_h3.to_array(),
        mirror_coulomb_he3=coulomb_he3.to_array(),
        fission_energies=fission_energies.to_array(),
        fission_radii=fission_radii.to_array(),
        fission_windings=fission_windings.to_array(),
    )


def calibrate_turnover_alphas(
    baryons: np.ndarray,
    charges: np.ndarray,
    strong_energies: np.ndarray,
    unit_coulomb_energies: np.ndarray,
    target_peaks: tuple[float, float, float],
) -> np.ndarray:
    """Bethe–Weizsäcker surface and unit-Coulomb fits determine three couplings whose turnovers sit near `target_peaks`."""
    mask = baryons >= 2                                              # [...]
    baryons_fit = baryons[mask]                                      # [...]
    charges_fit = charges[mask]                                      # [...]
    n_fit = len(baryons_fit)
    # Fit neutral surface coefficient and unit-coupling Coulomb coefficient directly on `B >= 2`.
    design = np.column_stack((np.ones(n_fit), baryons_fit ** (-1.0 / 3.0)))   # [n_fit, 2]
    volume_surface, _, _, _ = np.linalg.lstsq(design, strong_energies[mask] / baryons_fit, rcond=None)
    surface_coeff = max(float(volume_surface[1]), 1.0)
    coulomb_basis = (charges_fit ** 2 / baryons_fit) * (baryons_fit ** (-1.0 / 3.0))   # [n_fit]
    unit_per_baryon = unit_coulomb_energies[mask] / baryons_fit      # [n_fit]
    coulomb_coeff = max(float(np.dot(coulomb_basis, unit_per_baryon) / np.dot(coulomb_basis, coulomb_basis)), 1e-6)
    chosen = sorted(round(float(2.0 * surface_coeff / (peak * coulomb_coeff)), 1) for peak in target_peaks)
    if chosen[1] <= chosen[0] * 1.4:
        chosen[1] = round(chosen[0] * 2.0, 1)
    if chosen[2] <= chosen[1] * 1.4:
        chosen[2] = round(chosen[1] * 2.0, 1)
    return np.array([0.0, chosen[0], chosen[1], chosen[2]], dtype=np.float64)


def run_high_res_gpu_study(out_npz: Path, n_axis: int, focus: float) -> Path:
    """Runs the complete high-resolution focused three-sphere study on a GPU and writes archived fields and tables to `out_npz`."""
    from examples.standard_model.nuclear_skyrmions.binding_render import pack_chiral

    started = perf_counter()
    topology, vertices = cubical_universe(n_axis, focus)
    geom = core.simplicial_geometry(topology, vertices, study_radius, mv.t)
    V, E, F, T = topology.n_elements
    print(
        f"[GPU Study] n_axis={n_axis}, focus={focus}, R={study_radius}, m_pi={study_pion_mass}, "
        f"V={V}, T={T}, backend={jax.default_backend()}",
        flush=True,
    )

    # Neutral Skyrme sequence across `B = 1..16` with tight convergence and unit-alpha Coulomb evaluation.
    initial_seeds = rational_map_seeds(geom, baryons_full)
    neutral_fields, skyrme_neutral, _, winds_neutral, _ = relax_sequence(
        geom, baryons_full, charges_full, study_pion_mass, 0.0, 0.0,
        0.028, 720, 0, 0, initial_seeds,
    )
    skyrme_neutral_arr = skyrme_neutral.to_array()                   # [...]
    winds_neutral_arr = winds_neutral.to_array()                     # [...]

    # Compare the `B = 8` two-alpha cluster against the dihedral rational map.
    b8_index = int(np.where(baryons_full == 8)[0][0])
    seed_be8 = alpha_cluster_skyrmion(vertices, study_radius, 8, 2.40 / study_radius)   # Chiral+[V]
    field_be8, energy_be8 = core.relax_neutral(geom, study_pion_mass, 0.0, seed_be8, 0.026, 260)
    jax.block_until_ready((field_be8, energy_be8))
    winding_be8 = float(core.winding(topology, field_be8, target).to_array())
    energy_be8_val = float(energy_be8.to_array())
    print(
        f"[B=8 isomers] D_6d E/(12pi^2*8)={skyrme_neutral_arr[b8_index]/(96*np.pi**2):.4f} (w={winds_neutral_arr[b8_index]:+.0f}) vs "
        f"2-alpha E/(12pi^2*8)={energy_be8_val/(96*np.pi**2):.4f} (w={winding_be8:+.0f})",
        flush=True,
    )

    # Unit-coupling Coulomb energies on all ten relaxed neutral nuclei calibrate three Iron-peak couplings.
    n_baryons = len(baryons_full)
    coulomb_unit = np.zeros(n_baryons)                               # [n_baryons]
    rms_radii_neutral = np.zeros(n_baryons)                          # [n_baryons]
    integrated_charges = np.zeros(n_baryons)                         # [n_baryons]
    zero_potential = neutral_fields[0].select[0] * 0                 # Scalar+[V]
    for index, (baryon, charge, field) in enumerate(zip(baryons_full, charges_full, neutral_fields)):
        charge_fraction = float(charge) / float(baryon)
        charge_density = core.spherical_baryon_charge(geom, field, charge_fraction * core.chiral_unit, mv.t)   # Antiscalar-[V]
        potential, flux, _ = core.solve_coulomb_potential(geom, charge_density, zero_potential, 320)
        coulomb_unit[index] = float((2 * np.pi * (potential & charge_density).sites.sum()).to_array())
        rms_radii_neutral[index] = float(baryon_rms_radius(geom, field).to_array())
        integrated_charges[index] = float(charge_density.sites.sum().dual_inverse().to_array())
        gauss_err = float(
            (-(geom.topology.d[0].adjugate() * flux) - core.neutralize_charge(geom, charge_density))
            .dual_inverse().abs().batch().max().to_array()
        )
        epb = skyrme_neutral_arr[index] / (12 * np.pi ** 2 * int(baryon))
        bind = 100.0 * (skyrme_neutral_arr[0] - skyrme_neutral_arr[index] / int(baryon)) / skyrme_neutral_arr[0]
        print(
            f"  B={int(baryon):2d} (Q={integrated_charges[index]:.3f}) w={winds_neutral_arr[index]:+.0f}, "
            f"E/(12pi^2 B)={epb:.4f}, B_E/BM1={bind:5.2f}%, R_rms={rms_radii_neutral[index]:.2f}, "
            f"E_C(1)={coulomb_unit[index]:.3f}, Gauss={gauss_err:.1e}",
            flush=True,
        )

    # Self-consistent Coulomb Iron-peak sweep at three calibrated couplings.
    alphas_calibrated = calibrate_turnover_alphas(
        baryons_full, charges_full, skyrme_neutral_arr, coulomb_unit, (14.0, 7.5, 4.0),
    )                                                                # [4]
    print(f"[Coulomb sweep] calibrated alphas = {alphas_calibrated}", flush=True)
    n_alphas = len(alphas_calibrated)
    skyrme_grid = np.zeros((n_alphas, n_baryons))                    # [n_alphas, n_baryons]
    coulomb_grid = np.zeros((n_alphas, n_baryons))                   # [n_alphas, n_baryons]
    windings_grid = np.zeros((n_alphas, n_baryons))                  # [n_alphas, n_baryons]
    gauss_grid = np.zeros((n_alphas, n_baryons))                     # [n_alphas, n_baryons]
    skyrme_grid[0] = skyrme_neutral_arr
    windings_grid[0] = winds_neutral_arr

    charged_fields = neutral_fields
    for alpha_index in range(1, n_alphas):
        alpha_value = float(alphas_calibrated[alpha_index])
        charged_fields, skyrme_a, coulomb_a, winds_a, gauss_a = relax_sequence(
            geom, baryons_full, charges_full, study_pion_mass, 0.0, alpha_value,
            0.024, 280, 14, 320, charged_fields,
        )
        skyrme_grid[alpha_index] = skyrme_a.to_array()
        coulomb_grid[alpha_index] = coulomb_a.to_array()
        windings_grid[alpha_index] = winds_a.to_array()
        gauss_grid[alpha_index] = gauss_a.to_array()
        _, binding_pct, energy_per_baryon = binding_energy_curve(
            baryons_full, charges_full, skyrme_grid[alpha_index], coulomb_grid[alpha_index], skyrme_neutral_arr[0],
        )
        mask = baryons_full >= 2                                     # [n_baryons]
        coefficients, _ = fit_bethe_weizsacker(baryons_full[mask], charges_full[mask], energy_per_baryon[mask])
        peak_observed = int(baryons_full[int(np.argmax(binding_pct))])
        peak_bw = 2.0 * coefficients[1] / max(coefficients[2], 1e-9)
        print(
            f"  alpha={alpha_value:5.1f} B_peak={peak_observed:2d} (BW 2a_S/a_C={peak_bw:5.2f}), "
            f"a_V={coefficients[0]:.2f}, a_S={coefficients[1]:.2f}, a_C={coefficients[2]:.2f}, "
            f"BE%={np.round(binding_pct, 2)}, max_Gauss={gauss_grid[alpha_index].max():.1e}, "
            f"w={windings_grid[alpha_index].astype(int)}",
            flush=True,
        )

    # Mirror-nucleus Coulomb mass splitting on the relaxed `B = 3` tetrahedron.
    b3_index = int(np.where(baryons_full == 3)[0][0])
    mirror_sweep = np.linspace(0.0, float(alphas_calibrated[2]), 6)  # [6]
    q_h3, q_he3, strong_h3, strong_he3, rot_h3, rot_he3, coulomb_h3, coulomb_he3, mirror_gauss = mirror_nuclei_splitting(
        geom, neutral_fields[b3_index], study_pion_mass, 0.0, mirror_sweep, 320,
    )
    print(
        f"[Mirror ^3He vs ^3H] Q(^3H)={float(q_h3.to_array()):+.4f}, Q(^3He)={float(q_he3.to_array()):+.4f}, "
        f"|dE_strong|={abs(float((strong_he3 - strong_h3).to_array())):.2e}, "
        f"dE_C(alpha=1)={float(((coulomb_he3[-1] - coulomb_h3[-1]) / mirror_sweep[-1]).to_array()):.4f}, "
        f"Gauss={float(mirror_gauss.to_array()):.1e}",
        flush=True,
    )

    # Sextic BPS stabilization paired with constant-radius pion mass lowers overbinding toward realistic fractions.
    sextic_values = sextic_sweep.copy()                              # [4]
    sextic_pion_masses = np.array([sextic_pion_mass(float(val)) for val in sextic_values])   # [4]
    sextic_seed_indices = [int(np.where(baryons_full == baryon)[0][0]) for baryon in baryons_sextic]
    sextic_fields = [neutral_fields[index] for index in sextic_seed_indices]
    n_sextic, n_sextic_baryons = len(sextic_values), len(baryons_sextic)
    sextic_energies = np.zeros((n_sextic, n_sextic_baryons))         # [n_sextic, n_sextic_baryons]
    sextic_binding_pct = np.zeros((n_sextic, n_sextic_baryons))      # [n_sextic, n_sextic_baryons]
    sextic_windings = np.zeros((n_sextic, n_sextic_baryons))         # [n_sextic, n_sextic_baryons]
    for sextic_index, (sextic_value, pion_mass_value) in enumerate(zip(sextic_values, sextic_pion_masses)):
        if sextic_value == 0.0:
            energies_arr = np.array([skyrme_neutral_arr[index] for index in sextic_seed_indices])   # [n_sextic_baryons]
            windings_arr = np.array([winds_neutral_arr[index] for index in sextic_seed_indices])    # [n_sextic_baryons]
        else:
            dt_sextic = 0.024 / float(np.sqrt(1.0 + float(sextic_value) / 300.0 + 3.0 * float(pion_mass_value) ** 2))
            sextic_fields, energies_ext, _, windings_ext, _ = relax_sequence(
                geom, baryons_sextic, charges_sextic, float(pion_mass_value), float(sextic_value), 0.0,
                dt_sextic, 1050, 0, 0, sextic_fields,
            )
            energies_arr = energies_ext.to_array()                   # [n_sextic_baryons]
            windings_arr = windings_ext.to_array()                   # [n_sextic_baryons]
        _, binding_pct_sextic, _ = binding_energy_curve(
            baryons_sextic, charges_sextic, energies_arr, np.zeros_like(energies_arr), float(energies_arr[0]),
        )
        sextic_energies[sextic_index] = energies_arr
        sextic_binding_pct[sextic_index] = binding_pct_sextic
        sextic_windings[sextic_index] = windings_arr
        bogomolny_1 = core.bogomolny_bound(1, float(pion_mass_value), float(sextic_value)) / (12 * np.pi ** 2)
        print(
            f"[Sextic c6={sextic_value:6.0f}, m_pi={pion_mass_value:.2f}] w={windings_arr.astype(int)}, "
            f"E1/(12pi^2)={energies_arr[0]/(12*np.pi**2):.3f} (Bog={bogomolny_1:.3f}), BE%={np.round(binding_pct_sextic, 2)}",
            flush=True,
        )

    # Charged sextic curve verifies the preserved alpha jump and turnover at realistic binding fraction.
    sextic_top = float(sextic_values[-1])
    pion_mass_top = float(sextic_pion_masses[-1])
    coulomb_unit_sextic = np.zeros(n_sextic_baryons)                 # [n_sextic_baryons]
    for index, (baryon, charge, field) in enumerate(zip(baryons_sextic, charges_sextic, sextic_fields)):
        charge_density = core.spherical_baryon_charge(
            geom, field, (float(charge) / float(baryon)) * core.chiral_unit, mv.t,
        )                                                            # Antiscalar-[V]
        potential, _, _ = core.solve_coulomb_potential(geom, charge_density, zero_potential, 280)
        coulomb_unit_sextic[index] = float((2 * np.pi * (potential & charge_density).sites.sum()).to_array())
    # Pick a Coulomb coupling that keeps `B = 4` cleanly bound near 1.5 to 2.0 percent and turns down at `B = 7, 8`.
    alpha_sextic = 160.0
    for candidate in np.linspace(20.0, 900.0, 1760):
        _, pct_try, _ = binding_energy_curve(
            baryons_sextic, charges_sextic, sextic_energies[-1], candidate * coulomb_unit_sextic, float(sextic_energies[-1, 0]),
        )
        if int(baryons_sextic[int(np.argmax(pct_try))]) == 4 and 1.2 <= pct_try[3] <= 2.3 and pct_try[3] > pct_try[-1] + 1.5:
            alpha_sextic = round(float(candidate), 1)
            break
    dt_sextic_charged = 0.022 / float(np.sqrt(1.0 + sextic_top / 300.0 + 3.0 * pion_mass_top ** 2))
    _, skyrme_l6c, coulomb_l6c, winds_l6c, gauss_l6c = relax_sequence(
        geom, baryons_sextic, charges_sextic, pion_mass_top, sextic_top, alpha_sextic,
        dt_sextic_charged, 320, 14, 300, sextic_fields,
    )
    _, sextic_charged_pct, _ = binding_energy_curve(
        baryons_sextic, charges_sextic, skyrme_l6c.to_array(), coulomb_l6c.to_array(), float(sextic_energies[-1, 0]),
    )
    print(
        f"[Sextic+Coulomb c6={sextic_top:.0f}, alpha={alpha_sextic:.1f}] w={winds_l6c.to_array().astype(int)}, "
        f"BE%={np.round(sextic_charged_pct, 2)}, max_Gauss={float(gauss_l6c.max().to_array()):.1e}",
        flush=True,
    )

    # Live eight-dimensional Skyrme–Coulomb nuclear fission of the `B = 8` two-alpha cluster.
    fission_alpha = 220.0
    fission_dt, fission_substeps, n_fission_frames = 0.045, 3, 64
    zero_momentum = (field_be8 * 0).restrict[2].dual()               # Momentum-[V]
    fission_frames, fission_energies, fission_radii, fission_windings = run_fission_trajectory(
        geom, study_pion_mass, 0.0, fission_alpha, field_be8, zero_momentum,
        fission_dt, fission_substeps, n_fission_frames, 36,
    )
    fission_e_arr = fission_energies.to_array()                      # [n_fission_frames]
    fission_r_arr = fission_radii.to_array()                         # [n_fission_frames]
    fission_w_arr = fission_windings.to_array()                      # [n_fission_frames]
    energy_drift = float(np.max(np.abs(fission_e_arr / fission_e_arr[0] - 1.0)))
    print(
        f"[Live Fission ^8Be->2x^4He] alpha={fission_alpha}, R_rms {fission_r_arr[0]:.2f}->{fission_r_arr[-1]:.2f}, "
        f"dH/H={energy_drift:.2e}, wind_min/max={fission_w_arr.min():.0f}/{fission_w_arr.max():.0f}",
        flush=True,
    )

    # Pack gallery fields and fission trajectory for native local Metal WGSL rendering.
    field_by_baryon = {int(baryon): field for baryon, field in zip(baryons_full, neutral_fields)}
    gallery_packed = np.stack([pack_chiral(field_by_baryon[baryon]) for baryon in gallery_baryons], axis=0)   # [8, V, 4]
    fission_fields_packed = np.stack([pack_chiral(field) for field, _, _ in fission_frames], axis=0)          # [n_fission_frames, V, 4]
    fission_electric_packed = np.stack(
        [density.to_array().astype(np.float32) for _, _, density in fission_frames], axis=0,
    )                                                                # [n_fission_frames, V]

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        n_axis=np.array(n_axis),
        focus=np.array(focus),
        radius=np.array(study_radius),
        pion_mass=np.array(study_pion_mass),
        baryons_full=baryons_full,
        charges_full=charges_full,
        alpha_sweep=alphas_calibrated,
        e_skyrme_grid=skyrme_grid,
        e_coulomb_grid=coulomb_grid,
        windings_grid=windings_grid,
        gauss_max_grid=gauss_grid,
        e_coul_unit=coulomb_unit,
        r_rms_neutral=rms_radii_neutral,
        q_int_neutral=integrated_charges,
        e_be8_2a=np.array(energy_be8_val),
        w_be8_2a=np.array(winding_be8),
        baryons_sextic=baryons_sextic,
        charges_sextic=charges_sextic,
        sextic_sweep=sextic_values,
        l6_m_pi=sextic_pion_masses,
        l6_energies=sextic_energies,
        l6_binding_pct=sextic_binding_pct,
        l6_windings=sextic_windings,
        l6_charged_alpha=np.array(alpha_sextic),
        l6_charged_pct=sextic_charged_pct,
        l6_charged_es=skyrme_l6c.to_array(),
        l6_charged_ec=coulomb_l6c.to_array(),
        l6_charged_windings=winds_l6c.to_array(),
        mirror_alphas=mirror_sweep,
        mirror_q_h3=np.array(float(q_h3.to_array())),
        mirror_q_he3=np.array(float(q_he3.to_array())),
        mirror_es_h3=np.array(float(strong_h3.to_array())),
        mirror_es_he3=np.array(float(strong_he3.to_array())),
        mirror_er_h3=np.array(float(rot_h3.to_array())),
        mirror_er_he3=np.array(float(rot_he3.to_array())),
        mirror_ec_h3=coulomb_h3.to_array(),
        mirror_ec_he3=coulomb_he3.to_array(),
        mirror_gauss=np.array(float(mirror_gauss.to_array())),
        fis_alpha=np.array(fission_alpha),
        fis_energies=fission_e_arr,
        fis_radii=fission_r_arr,
        fis_winds=fission_w_arr,
        gallery_baryons=np.array(gallery_baryons),
        gallery_fields=gallery_packed,
        fis_fields=fission_fields_packed,
        fis_ue=fission_electric_packed,
    )
    print(f"[GPU Study] Saved {out_npz} in {perf_counter() - started:.1f}s", flush=True)
    return out_npz


def render_from_archive(npz_path: Path) -> tuple[Path, Path, Path]:
    """Reconstructs archived high-resolution GPU fields and writes the chart and both GIFs to shared `plots/`."""
    from examples.standard_model.nuclear_skyrmions import binding_render as render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    data = np.load(npz_path)
    n_axis = int(data["n_axis"])
    focus = float(data["focus"])
    radius = float(data["radius"])
    baryons_main = data["baryons_full"]                              # [...]
    charges_main = data["charges_full"]                              # [...]
    alphas = data["alpha_sweep"]                                     # [...]
    skyrme_grid = data["e_skyrme_grid"]                              # [..., ...]
    coulomb_grid = data["e_coulomb_grid"]                            # [..., ...]

    n_dense = 160
    residual_index = min(2, len(alphas) - 1)
    binding_curves, fit_curves, baryons_dense, residuals_pct = binding_summary_curves(
        baryons_main, charges_main, alphas, skyrme_grid, coulomb_grid, residual_index, n_dense,
    )
    sextic_top = float(data["sextic_sweep"][-1])
    alpha_sextic = float(data["l6_charged_alpha"])
    figure = render.draw_iron_peak_summary(
        baryons_main, alphas, binding_curves, fit_curves, baryons_dense,
        data["baryons_sextic"], data["sextic_sweep"], data["l6_binding_pct"],
        data["l6_charged_pct"], rf"$c_6={sextic_top:.0f},\,\alpha={alpha_sextic:.0f}$",
        data["mirror_alphas"], data["mirror_ec_h3"], data["mirror_ec_he3"], residuals_pct,
    )
    chart_path = save_figure(figure, "nuclear_binding_curve_iron_peak")

    topology, vertices = cubical_universe(n_axis, focus)
    coframe, volumes, cells, _, _ = core.tetrahedra(topology, vertices, radius)
    eye_by_baryon = {1: 0.56, 2: 0.68, 3: 0.78, 4: 0.88, 7: 1.08, 8: 1.16, 12: 1.38, 16: 1.54}
    dynamic_fields = data["gallery_dyn_fields"]                      # [8, ..., V, 4]
    gallery_items = []
    for index, baryon in enumerate(data["gallery_baryons"]):
        baryon_int = int(baryon)
        trajectory = []
        for packed in dynamic_fields[index]:
            field = render.unpack_chiral(packed)                     # Chiral+[V]
            baryon_field = core.baryon_density(topology, coframe, vertices, radius, field)   # [4] FourVolume+[T]
            trajectory.append((field, baryon_field))
        peak = float((trajectory[0][1] & mv.xyzw.dual()).abs().batch().max().to_array())
        floor_share = 0.20 if baryon_int <= 2 else (0.26 if baryon_int <= 8 else 0.17)
        scale_share = 0.40 if baryon_int <= 8 else 0.32
        gallery_items.append((trajectory, floor_share * peak, scale_share * peak, eye_by_baryon[baryon_int]))

    gallery_path = save_animation(
        render.animate_binding_gallery(
            topology, coframe, volumes, cells, gallery_items,
            field_of_view=np.radians(118),
            panel_shape=(190, 190), n_cols=4,
        ),
        "nuclear_binding_gallery",
        SMOOTH_DURATION_MS,
        colors=256,
    )

    fission_frames = []
    for packed_field, electric_array in zip(data["fis_fields"], data["fis_ue"]):
        field = render.unpack_chiral(packed_field)                   # Chiral+[V]
        baryon_field = core.baryon_density(topology, coframe, vertices, radius, field)   # [4] FourVolume+[T]
        electric_density = (mv.scalar() * electric_array.astype(np.float64)).field()     # Scalar+[V]
        fission_frames.append((field, baryon_field, electric_density))
    baryon_peak = float((fission_frames[0][1] & mv.xyzw.dual()).abs().batch().max().to_array())
    electric_reference = float(np.percentile(data["fis_ue"], 98.0))
    fission_path = save_animation(
        render.animate_fission(
            topology, coframe, volumes, cells, iter(fission_frames),
            eye_distance=1.88, field_of_view=np.radians(122),
            baryon_range=(0.085 * baryon_peak, 0.24 * baryon_peak),
            electric_scale=0.68 * max(electric_reference, 1e-6),
            panel_shape=(280, 280), alpha_scale=5.6, electric_opacity=1.25,
        ),
        "nuclear_binding_fission",
        SMOOTH_DURATION_MS,
        colors=256,
    )
    return chart_path, gallery_path, fission_path


def render_iron56_bracket_from_archive(npz_path: Path) -> tuple[Path, Path]:
    """Reconstructs archived Iron-56 bracket equilibria and writes the chart and locked-camera GIF to shared `plots/`."""
    from examples.standard_model.nuclear_skyrmions import binding_render as render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    data = np.load(npz_path)
    n_axis = int(data["n_axis"])
    focus = float(data["focus"])
    radius = float(data["radius"])
    baryons = data["bracket_b"].astype(np.float64)                   # [3]
    charges = data["bracket_z_real"].astype(np.float64)              # [3]
    light_baryons = data["light_b"].astype(np.float64)               # [3]
    light_radii = data["light_r"].astype(np.float64)                 # [3]
    neutron_mass = float(data["light_e"][0])
    proton_coulomb_unit = float(data["ec1_p1"])
    alpha_phys = float(data["alpha_phys"])

    neutral_energies = data["e_neut"].astype(np.float64)             # [3]
    neutral_radii = data["r_neut"].astype(np.float64)                # [3]
    coulomb_unit_valley = data["ec1_real"].astype(np.float64)        # [3]
    coulomb_unit_symmetric = data["ec1_sym"].astype(np.float64)      # [3]
    alphas_charged = data["alphas_sc"].astype(np.float64)            # [3]
    skyrme_charged = data["es_sc"].astype(np.float64)                # [3, 3]
    coulomb_charged = data["ec_sc"].astype(np.float64)               # [3, 3]

    def binding_pct_at(alpha_value: float, skyrme: np.ndarray, coulomb: np.ndarray) -> np.ndarray:
        proton_mass = neutron_mass + alpha_value * proton_coulomb_unit
        mean_nucleon_mass = 0.5 * (proton_mass + neutron_mass)
        free_mass = charges * proton_mass + (baryons - charges) * neutron_mass   # [3]
        return 100.0 * ((free_mass - (skyrme + coulomb)) / baryons) / mean_nucleon_mass

    all_alphas = np.concatenate(([0.0], alphas_charged))             # [4]
    binding_curves = [binding_pct_at(0.0, neutral_energies, np.zeros_like(neutral_energies))]
    for index, alpha_value in enumerate(alphas_charged):
        binding_curves.append(binding_pct_at(float(alpha_value), skyrme_charged[index], coulomb_charged[index]))
    binding_curves_arr = np.asarray(binding_curves, dtype=np.float64)   # [4, 3]

    saturation_baryons = np.concatenate((light_baryons, baryons))    # [6]
    saturation_radii = np.concatenate((light_radii, neutral_radii)) / (saturation_baryons ** (1.0 / 3.0))   # [6]
    coulomb_valley_pct = 100.0 * (alpha_phys * coulomb_unit_valley) / (baryons * neutron_mass)     # [3]
    coulomb_symmetric_pct = 100.0 * (alpha_phys * coulomb_unit_symmetric) / (baryons * neutron_mass)   # [3]

    figure = render.draw_iron56_bracket(
        baryons, all_alphas, binding_curves_arr, alpha_phys,
        saturation_baryons, saturation_radii, coulomb_valley_pct, coulomb_symmetric_pct,
    )
    chart_path = save_figure(figure, "nuclear_binding_iron56_bracket")

    topology, vertices = cubical_universe(n_axis, focus)
    coframe, volumes, cells, _, _ = core.tetrahedra(topology, vertices, radius)
    dynamic_fields = data["dyn_fields"]                              # [3, ..., V, 4]
    eye_by_baryon = {48: 1.08, 56: 1.15, 64: 1.22}
    bracket_items = []
    for index, baryon in enumerate(data["bracket_b"]):
        baryon_int = int(baryon)
        trajectory = []
        for packed in dynamic_fields[index]:
            field = render.unpack_chiral(packed)                     # Chiral+[V]
            baryon_field = core.baryon_density(topology, coframe, vertices, radius, field)   # [4] FourVolume+[T]
            trajectory.append((field, baryon_field))
        peak = float((trajectory[0][1] & mv.xyzw.dual()).abs().batch().max().to_array())
        bracket_items.append((trajectory, 0.14 * peak, 0.30 * peak, eye_by_baryon.get(baryon_int, 1.15)))

    gif_path = save_animation(
        render.animate_binding_gallery(
            topology, coframe, volumes, cells, bracket_items,
            field_of_view=np.radians(118),
            panel_shape=(240, 240), n_cols=3,
        ),
        "nuclear_binding_iron56_bracket",
        SMOOTH_DURATION_MS,
        colors=256,
    )
    return chart_path, gif_path


def write_polyhedral_gallery(
    topology: Simplicial,
    vertices: core.Point,
    coframe: core.Plane,
    volumes: core.Scalar,
    cells: core.Scalar,
    radius: float,
    poly_baryons: tuple[int, ...],
    fields: list[core.Chiral],
) -> Path:
    """Renders the static two-by-three polyhedral nuclei gallery (`B = 1, 2, 3, 4, 7, 12`) to shared `plots/`."""
    from PIL import Image
    from examples import PLOT_DIR
    from examples.standard_model.nuclear_skyrmions import binding_render as render
    from examples.util.animation import kept

    eye_by_baryon = {1: 0.45, 2: 0.56, 3: 0.65, 4: 0.72, 7: 0.88, 12: 1.18}
    floor_by_baryon = {1: 0.28, 2: 0.40, 3: 0.40, 4: 0.46, 7: 0.46, 12: 0.32}
    scale_by_baryon = {1: 0.24, 2: 0.22, 3: 0.22, 4: 0.20, 7: 0.19, 12: 0.21}
    items = []
    for baryon, field in zip(poly_baryons, fields):
        baryon_field = core.baryon_density(topology, coframe, vertices, radius, field)   # [4] FourVolume+[T]
        peak = float((baryon_field & mv.xyzw.dual()).abs().batch().max().to_array())
        items.append((field, baryon_field, floor_by_baryon[baryon] * peak, scale_by_baryon[baryon] * peak, eye_by_baryon[baryon]))

    grid = render.render_polyhedral_gallery(
        topology, coframe, volumes, cells, items,
        field_of_view=np.radians(114),
        panel_shape=(256, 256), n_cols=3,
        azimuth=0.58, elevation=0.64, alpha_scale=7.4,
    )                                                                # [..., ..., 3]
    out_path = PLOT_DIR / "nuclear_binding_polyhedra.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(out_path)
    return kept(out_path)


def save_polyhedral_gallery(n_axis: int, focus: float) -> Path:
    """Relaxes and renders the static two-by-three polyhedral nuclei gallery (`B = 1, 2, 3, 4, 7, 12`)."""
    poly_baryons = (1, 2, 3, 4, 7, 12)
    topology, vertices = cubical_universe(n_axis, focus)
    geom = core.simplicial_geometry(topology, vertices, study_radius, mv.t)
    baryon_array = np.array(poly_baryons)                            # [6]
    charge_array = np.array([1.0, 1.0, 1.5, 2.0, 3.5, 6.0])          # [6]
    seeds = rational_map_seeds(geom, baryon_array)
    fields, _, _, _, _ = relax_sequence(geom, baryon_array, charge_array, study_pion_mass, 0.0, 0.0, 0.024, 160, 0, 0, seeds)
    return write_polyhedral_gallery(
        topology, vertices, geom.coframe, geom.volumes, geom.cells, study_radius, poly_baryons, fields,
    )


def save_polyhedral_gallery_from_archive(npz_path: Path) -> Path:
    """Reconstructs archived nuclei and renders the static two-by-three polyhedral gallery (`B = 1, 2, 3, 4, 7, 12`)."""
    from examples.standard_model.nuclear_skyrmions import binding_render as render

    poly_baryons = (1, 2, 3, 4, 7, 12)
    data = np.load(npz_path)
    n_axis = int(data["n_axis"])
    focus = float(data["focus"])
    radius = float(data["radius"])
    topology, vertices = cubical_universe(n_axis, focus)
    coframe, volumes, cells, _, _ = core.tetrahedra(topology, vertices, radius)
    packed_by_baryon = {int(baryon): packed for baryon, packed in zip(data["gallery_baryons"], data["gallery_fields"])}
    fields = [render.unpack_chiral(packed_by_baryon[baryon]) for baryon in poly_baryons]
    return write_polyhedral_gallery(topology, vertices, coframe, volumes, cells, radius, poly_baryons, fields)


def main() -> None:
    """Runs the complete nuclear binding curve, sextic stabilization, mirror splitting, and Coulomb fission scenarios."""
    if jax.default_backend() == "gpu":
        run_study(
            n_axis_main=11,
            focus_main=study_focus,
            n_relax_neutral=720,
            n_relax_coulomb=280,
            n_relax_sextic=1050,
            step_time=0.026,
            n_axis_fission=11,
            focus_fission=study_focus,
            fission_baryon=8,
            fission_alpha=220.0,
            fission_dt=0.045,
            fission_substeps=3,
            n_fission_frames=64,
            n_gallery_frames=64,
        )
    else:
        run_study(
            n_axis_main=7,
            focus_main=study_focus,
            n_relax_neutral=120,
            n_relax_coulomb=60,
            n_relax_sextic=120,
            step_time=0.026,
            n_axis_fission=7,
            focus_fission=study_focus,
            fission_baryon=8,
            fission_alpha=220.0,
            fission_dt=0.050,
            fission_substeps=2,
            n_fission_frames=48,
            n_gallery_frames=48,
        )


if __name__ == "__main__":
    main()
