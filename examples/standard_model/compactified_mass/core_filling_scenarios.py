"""Filling four vortex cores along a third internal direction can restore a uniform mass.
The signs of the fillings determine how the mass direction covers the sphere.
"""

from __future__ import annotations

import numpy as np

from examples.standard_model.compactified_mass import core_filling
from numga import stack
from numga.chains import MultiChain
from numga.topology import Cubical

mv = core_filling.mv

# Periodic cubical torus size (divisible by 4 so equatorial creases sit on vertices), unit spacing, and bulk mass.
n_sites, spacing = 20, 1.0
mass = 0.45
# Stage 1 fills the depleted planar vortex cores (`s in [0, 1]`); Stage 2 deforms toward uniform `+d` (`s in (1, 2]`).
n_fillings = 21
n_unwind = 20
n_stages = n_fillings + n_unwind
fillings = np.linspace(0.0, 1.0, n_fillings)                                  # [n_fillings]
unwind_angles = np.linspace(0.0, 0.5 * np.pi, n_unwind + 1)[1:]               # [n_unwind]
stages = np.concatenate((fillings, 1.0 + unwind_angles / (0.5 * np.pi)))      # [n_stages]
# Lowest four levels nearest zero energy (`64` states) and the four-core bound multiplet (`32` states).
n_levels = 4
n_states = n_levels * core_filling.n_copies
n_bound = 2 * core_filling.n_copies
# Smooth animation delay in milliseconds (`25` frames per second).
frame_duration_ms = 40
# Periodic image sum half-width for the two-core smooth meron pair comparison.
n_images = 3


def torus_vortex_parts(cubical: Cubical, grid_spacing: float) -> tuple[tuple[np.ndarray, ...], ...]:
    """Per-grade `(s_part, a_part, d_part)` arrays (`[V]`, `[E]`, `[F]`) of the four-core
    torus-filling texture on `u, v in [-pi/2, 3 pi/2)`, centred so all four cores lie cleanly
    inside the four quadrants while satisfying `s_part^2 + a_part^2 + d_part^2 == 1` everywhere."""
    period_x, period_y = cubical.shape[0] * grid_spacing, cubical.shape[1] * grid_spacing
    s_grades, a_grades, d_grades = [], [], []
    for coords in core_filling.cell_centre_coordinates(cubical, grid_spacing):
        # Shifting by `pi / 2` places the four cores at quadrant centres and aligns `cos(u) = 0, cos(v) = 0` on vertices.
        u = 2.0 * np.pi * coords[:, 0] / period_x - 0.5 * np.pi               # [N[k]]
        v = 2.0 * np.pi * coords[:, 1] / period_y - 0.5 * np.pi               # [N[k]]
        su, sv, cucv = np.sin(u), np.sin(v), np.cos(u) * np.cos(v)            # [N[k]]
        denom = np.sqrt(su ** 2 + sv ** 2 + cucv ** 2)                        # [N[k]]
        s_grades.append(su / denom)
        a_grades.append(sv / denom)
        d_grades.append(cucv / denom)
    return tuple(s_grades), tuple(a_grades), tuple(d_grades)


def torus_filling_masses(
    cubical: Cubical,
    grid_spacing: float,
    bulk_mass: float,
    filling_values: np.ndarray,
    same_sign: bool,
) -> list[MultiChain]:
    """Graded internal mass fields (`list[MultiChain(MassVector+)]`) across `filling_values` for
    the four-core torus-filling texture, filling all cores along `+d` when `same_sign` is true
    (`Q = 0` at `filling = 1`) or opposite signs along `+d` and `-d` when false (`Q = 2`)."""
    s_grades, a_grades, d_grades = torus_vortex_parts(cubical, grid_spacing)
    cases = []
    for filling in filling_values:
        grades = []
        for s_part, a_part, d_part in zip(s_grades, a_grades, d_grades):
            signed_d = np.abs(d_part) if same_sign else d_part
            vec = bulk_mass * (s_part * mv.s + a_part * mv.a + filling * signed_d * mv.d)   # [N[k]] MassVector+
            grades.append(vec.field())                                        # MassVector+[N[k]]
        cases.append(MultiChain(*grades))
    return cases


def unwound_same_masses(
    filled_same: MultiChain,
    bulk_mass: float,
    angles: np.ndarray,
) -> list[MultiChain]:
    """Rotates the constant-magnitude `Q = 0` texture (`m_d >= 0` everywhere) continuously toward
    uniform `bulk_mass * d` across `angles` while maintaining `|m(x)| == bulk_mass` at every cell."""
    unit_same = filled_same.map(lambda chain: chain / bulk_mass)
    cases = []
    for alpha in angles:
        mixed = unit_same.map(lambda chain: np.cos(alpha) * chain + np.sin(alpha) * mv.d)
        cases.append(mixed.map(lambda chain: bulk_mass * chain.normalized()))
    return cases


def pulled_opposite_masses(
    filled_opposite: MultiChain,
    bulk_mass: float,
    angles: np.ndarray,
) -> list[MultiChain]:
    """Linearly pulls the `Q = 2` baby Skyrmion toward uniform `bulk_mass * d` across `angles`,
    forcing the `-d` antivortex cores to pass through `|m| = 0` at `alpha = pi / 4` as the winding tears."""
    return [
        filled_opposite.map(lambda chain: np.cos(alpha) * chain + np.sin(alpha) * (bulk_mass * mv.d))
        for alpha in angles
    ]


def pair_filling_masses(
    cubical: Cubical,
    grid_spacing: float,
    bulk_mass: float,
    core_radius: float,
    filling_values: np.ndarray,
    same_sign: bool,
) -> list[MultiChain]:
    """Graded internal mass fields (`list[MultiChain(MassVector+)]`) for a smooth two-core
    vortex-antivortex pair with disjoint compact core bumps of radius `core_radius`, giving `Q = 0`
    when `same_sign` is true and `Q = 1` when false at `filling = 1`."""
    period = cubical.shape[0] * grid_spacing
    middle = (period / 2.0 + grid_spacing / 4.0) * (1.0 + 1j)
    centres = (middle - period / 4.0, middle + period / 4.0)
    shifts = period * np.arange(-n_images, n_images + 1)[:, None]             # [2 * n_images + 1, 1]
    angles_per_grade, sin_per_grade, cos1_per_grade, cos2_per_grade = [], [], [], []
    for coords in core_filling.cell_centre_coordinates(cubical, grid_spacing):
        places = coords[:, 0] + 1j * coords[:, 1]                             # [N[k]]
        first, second = (np.sinh(np.pi * (places - centre - shifts) / period).prod(axis=0) for centre in centres)
        angles = np.angle(first / second)                                     # [N[k]]
        radii = []
        for centre in centres:
            dx = (coords[:, 0] - centre.real + period / 2.0) % period - period / 2.0
            dy = (coords[:, 1] - centre.imag + period / 2.0) % period - period / 2.0
            radii.append(np.hypot(dx, dy))
        u1 = np.clip(radii[0] / core_radius, 0.0, 1.0)
        u2 = np.clip(radii[1] / core_radius, 0.0, 1.0)
        theta1 = 0.5 * np.pi * (2.0 * u1 - u1 ** 2)
        theta2 = 0.5 * np.pi * (2.0 * u2 - u2 ** 2)
        angles_per_grade.append(angles)
        sin_per_grade.append(np.sin(theta1) * np.sin(theta2))
        cos1_per_grade.append(np.cos(theta1))
        cos2_per_grade.append(np.cos(theta2))

    cases = []
    for filling in filling_values:
        grades = []
        for angles, planar_amp, bump1, bump2 in zip(angles_per_grade, sin_per_grade, cos1_per_grade, cos2_per_grade):
            directions = (mv.sa * (-angles / 2.0)).exp() >> mv.s              # [N[k]] MassVector+
            d_part = bump1 + bump2 if same_sign else bump1 - bump2
            vec = bulk_mass * (planar_amp * directions + filling * d_part * mv.d)   # [N[k]] MassVector+
            grades.append(vec.field())                                        # MassVector+[N[k]]
        cases.append(MultiChain(*grades))
    return cases


def mass_magnitude_floors(masses: list[MultiChain]) -> core_filling.Scalar:
    """The minimum mass magnitude (`[n_cases] Scalar+`) across all cells of every grade for each mass field."""
    floors = []
    for mass_chain in masses:
        grade_minima = stack([chain.scalar_norm_squared().square_root().min() for chain in mass_chain])   # [3] Scalar+
        floors.append(grade_minima.min())
    return stack(floors)                                                      # [n_cases] Scalar+


def main() -> None:
    import matplotlib.pyplot as plt

    from examples.standard_model.compactified_mass import core_filling_render as render
    from examples.util.animation import save_animation, save_figure

    cubical = Cubical.torus((n_sites, n_sites))
    V, E, F = cubical.n_elements
    positions = core_filling.smv.vector(cubical.coordinates.astype(float) * spacing).dual().field()   # SpacePoint-[V]

    same_fill = torus_filling_masses(cubical, spacing, mass, fillings, same_sign=True)
    opp_fill = torus_filling_masses(cubical, spacing, mass, fillings, same_sign=False)
    same_masses = same_fill + unwound_same_masses(same_fill[-1], mass, unwind_angles)
    opp_masses = opp_fill + pulled_opposite_masses(opp_fill[-1], mass, unwind_angles)

    same_energies, same_modes = core_filling.filling_levels(cubical, spacing, same_masses, n_states)
    opp_energies, opp_modes = core_filling.filling_levels(cubical, spacing, opp_masses, n_states)

    same_densities = stack([
        core_filling.band_density(cubical, modes, energies, n_bound)
        for modes, energies in zip(same_modes, same_energies)
    ])                                                                        # [n_stages] Scalar+[V]
    opp_densities = stack([
        core_filling.band_density(cubical, modes, energies, n_bound)
        for modes, energies in zip(opp_modes, opp_energies)
    ])                                                                        # [n_stages] Scalar+[V]
    same_ipr = V * core_filling.inverse_participation(same_densities)         # [n_stages] Scalar+
    opp_ipr = V * core_filling.inverse_participation(opp_densities)           # [n_stages] Scalar+
    same_floors = mass_magnitude_floors(same_masses)                          # [n_stages] Scalar+
    opp_floors = mass_magnitude_floors(opp_masses)                            # [n_stages] Scalar+

    q_same = core_filling.skyrmion_winding(same_fill[-1][0], cubical).sites.sum()   # [] Scalar+
    q_opp = core_filling.skyrmion_winding(opp_fill[-1][0], cubical).sites.sum()     # [] Scalar+

    # Print quantitative summary at key stages.
    print(f"Grid {n_sites}x{n_sites} (V={V}, E={E}, F={F}), mass={mass}, Q_same={float(q_same.to_array()):.6f}, Q_opp={float(q_opp.to_array()):.6f}")
    for index in (0, n_fillings // 2, n_fillings - 1, n_fillings - 1 + n_unwind // 2, len(stages) - 1):
        es = np.sort(np.abs(same_energies[index].to_array())) / mass
        eo = np.sort(np.abs(opp_energies[index].to_array())) / mass
        print(
            f"  s={stages[index]:.2f}: "
            f"SAME min|m|/M={float(same_floors[index].to_array())/mass:.3f} |E|/M={es[0]:.4f} (next {es[n_bound]:.4f}) V*IPR={float(same_ipr[index].to_array()):.3f} | "
            f"OPP min|m|/M={float(opp_floors[index].to_array())/mass:.3f} |E|/M={eo[0]:.4f} (next {eo[n_bound]:.4f}) V*IPR={float(opp_ipr[index].to_array()):.3f}"
        )

    levels_fig = render.levels_figure(
        stages, same_energies, opp_energies, same_floors, opp_floors, same_ipr, opp_ipr, mass, n_bound,
    )
    save_figure(levels_fig, "compactified_mass_core_filling_levels")
    plt.close(levels_fig)

    same_vertex_masses = stack([case[0] for case in same_masses])             # [n_stages] MassVector+[V]
    opp_vertex_masses = stack([case[0] for case in opp_masses])               # [n_stages] MassVector+[V]
    save_animation(
        render.modes_animation(cubical, positions, same_vertex_masses, opp_vertex_masses, same_densities, opp_densities, mass),
        "compactified_mass_core_filling_modes",
        frame_duration_ms,
    )

    # checks
    # At `filling = 1`, both mass textures have strictly constant magnitude `mass` on every cell grade.
    for case in (same_fill[-1], opp_fill[-1]):
        for chain in case:
            assert ((chain.scalar_norm_squared().square_root() - mass).abs() < 1e-12).all()
    # Discrete `S^2` Skyrmion winding vanishes for same-sign filling and equals `+2` for opposite-sign filling.
    assert q_same.abs() < 1e-4
    assert (q_opp - 2.0).abs() < 1e-3
    # At `filling = 0`, all `n_bound` vortex modes sit at zero energy; at `filling = 1`, opposite-sign binds deeper.
    assert (same_energies[0].abs().min() < 1e-3 * mass)
    assert opp_energies[n_fillings - 1].abs().min() < same_energies[n_fillings - 1].abs().min()
    assert same_energies[n_fillings - 1].abs().min() < 0.8 * mass
    # Unwinding the `Q = 0` texture keeps `|m(x)| == mass` everywhere and merges every bound state into the bulk gap edge.
    assert ((same_floors[n_fillings - 1 :] - mass).abs() < 1e-12).all()
    assert (same_energies[-1].abs().min() - mass).abs() < 1e-6
    assert (same_ipr[-1] - 1.0).abs() < 1e-6
    # Pulling the `Q = 2` baby Skyrmion toward uniform `+d` forces `min|m|` to zero halfway through the pull.
    assert opp_floors[n_fillings - 1 + n_unwind // 2] < 1e-10


if __name__ == "__main__":
    main()
