"""Folding the mass direction back on itself removes its winding around four cores.
The mass and the lengths of its differences between incident cells remain unchanged.
"""

from __future__ import annotations

import numpy as np

from examples.standard_model.compactified_mass import planar
from numga import stack, where
from numga.chains import MultiChain
from numga.topology import Cubical

mv = planar.mv

# Square periodic cubical torus of even side length so all four mass zeros sit directly on vertices.
n_sites, spacing = 32, 1.0
mass = 0.5
case_names = ("uniform", "folded", "winding")
# Four unit-winding cores hold two copies of `planar.n_copies` near-zero states; solve eight levels nearest zero.
n_levels = 8
n_states = n_levels * planar.n_copies
# Near-zero energy window separating topologically bound zero modes from gapped well and bulk states.
near_zero_cutoff = 0.2 * mass


# --- plumbing -------------------------------------------------------------------------
def torus_angles(cubical: Cubical) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Per-grade angular coordinates `(u, v)` (`[N[k]]`, `[N[k]]`) in `[0, 2 * pi)` across vertices,
    edges, and faces of `cubical`, aligned so `(0, 0)`, `(0, pi)`, `(pi, 0)`, and `(pi, pi)` sit
    directly on vertices when `cubical.shape` is even."""
    periods = np.asarray(cubical.shape, dtype=float) * spacing                # [2]
    scales = 2.0 * np.pi / periods                                            # [2]
    return tuple(
        (scales[0] * coords[:, 0], scales[1] * coords[:, 1])
        for coords in planar.cell_centre_coordinates(cubical, spacing)
    )


# --- math -----------------------------------------------------------------------------
def comparison_masses(cubical: Cubical) -> list[MultiChain]:
    """The three graded internal mass vector fields (`list[MultiChain(MassVector+)]`), `uniform`,
    `folded`, and `winding`, share the same pointwise magnitude on every vertex, edge, and face,
    while `folded` and `winding` also share the same difference magnitude across every coboundary
    link."""
    angles = torus_angles(cubical)
    amplitude = mass / np.sqrt(2.0)
    winding = MultiChain(*(
        (amplitude * (mv.s * np.sin(u) + mv.a * np.sin(v))).field()
        for u, v in angles
    ))
    # Reflecting across `a` folds the negative-`a` half-torus onto `a >= 0` along the vertex creases `v = 0, pi`.
    folded = winding.map(lambda field: where(mv.a.scalar_product(field) < 0, mv.a >> field, field))
    # Carrying the identical magnitude along `s` removes both turning and topological winding.
    uniform = winding.map(lambda field: (field.norm() * mv.s).cast(planar.MassVector))
    return [uniform, folded, winding]


def main() -> None:
    import matplotlib.pyplot as plt

    from examples.standard_model.compactified_mass import winding_folding_render as render
    from examples.util.animation import save_figure

    cubical = Cubical.torus((n_sites, n_sites))
    masses = comparison_masses(cubical)
    uniform, folded, winding = masses
    energies, electron_sets = planar.winding_mass_levels(cubical, spacing, masses, n_states)

    in_gap = energies.abs() < near_zero_cutoff                                # [3, n_states]
    bound = stack([
        (in_gap[case] * planar.vertex_densities(cubical, electrons)).sum(axis=0)
        for case, electrons in enumerate(electron_sets)
    ])                                                                        # [3] Scalar+[V]

    vertex_masses = stack([case[0] for case in masses])                       # [3] MassVector+[V]
    masses_fig = render.masses_figure(cubical, vertex_masses, mass)
    save_figure(masses_fig, "compactified_mass_winding_vs_folded_masses")
    plt.close(masses_fig)
    levels_fig = render.levels_figure(case_names, energies, mass)
    save_figure(levels_fig, "compactified_mass_winding_vs_folded_levels")
    plt.close(levels_fig)
    bound_fig = render.densities_figure(cubical, bound)
    save_figure(bound_fig, "compactified_mass_winding_vs_folded_bound")
    plt.close(bound_fig)

    # Readout of pointwise magnitude agreement, linkwise difference agreement, and spectral gaps.
    max_mag_diff = max(
        float((case[grade].norm() - winding[grade].norm()).abs().batch().max().to_array())
        for case in (uniform, folded)
        for grade in range(3)
    )
    max_link_diff = max(
        float((
            (folded[grade + 1][None] - cubical.incidence[grade + 1, grade] * folded[grade]).norm()
            - (winding[grade + 1][None] - cubical.incidence[grade + 1, grade] * winding[grade]).norm()
        ).abs().batch().max().to_array())
        for grade in range(2)
    )
    max_edge_diff = float(
        ((cubical.d[0] * folded[0]).norm() - (cubical.d[0] * winding[0]).norm()).abs().batch().max().to_array()
    )
    print(f"max pointwise |m| diff (all grades):              {max_mag_diff:.3e}")
    print(f"max coboundary |dm| diff (folded vs winding):     {max_link_diff:.3e}")
    print(f"max vertex-edge d0 |dm| diff (folded vs winding): {max_edge_diff:.3e}")
    energy_values = np.asarray(energies.to_array())                           # [3, n_states]
    for index, name in enumerate(case_names):
        abs_e = np.sort(np.abs(energy_values[index]))
        n_near = int(in_gap[index].sum())
        print(
            f"{name:8s}: min |E| = {abs_e[0]:.6e} ({abs_e[0] / mass:.6f} * mass), "
            f"n(|E| < {near_zero_cutoff:.2f}) = {n_near}, "
            f"16th |E| = {abs_e[15]:.6e}, 17th |E| = {abs_e[16]:.6f}"
        )

    # checks
    # Pointwise `|m(x)|` agrees across all three fields on vertices, edges, and faces, and linkwise
    # `|m(higher) - m(lower)|` agrees between `folded` and `winding` on every coboundary pair.
    assert max_mag_diff < 1e-12
    assert max_link_diff < 1e-12
    assert max_edge_diff < 1e-12
    # Four unit-winding cores bind `2 * planar.n_copies = 16` near-zero states in `winding`,
    # whereas `uniform` and `folded` stay gapped away from zero energy.
    lowest_abs = energies.abs().min(axis=-1)                                  # [3] Scalar+
    assert int(in_gap[2].sum()) == 2 * planar.n_copies
    assert (energies[2].abs()[in_gap[2]] < 0.01 * mass).all()
    assert (energies[2].abs()[~in_gap[2]] > 0.5 * mass).all()
    assert int(in_gap[0].sum()) == 0
    assert int(in_gap[1].sum()) == 0
    assert (lowest_abs[1] > 0.25 * mass) and (lowest_abs[1] < lowest_abs[0])


if __name__ == "__main__":
    main()
