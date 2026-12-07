"""Checks of the planar page's programs and settings against `numga`, off the page: the programs `planar_web.contents`
compiles for `planar_electron_webgpu.html`, run through `wgpu` with the page's buffers and uniforms, and the exact modes
of `numga`'s leapfrog in the page's wells.

On a machine with a GPU,

    python -m examples.standard_model.fine_structure.planar_web_frames check
    python -m examples.standard_model.fine_structure.planar_web_frames levels
    python -m examples.standard_model.fine_structure.planar_web_frames sweep

checks the page's step against `numga`'s leapfrog with its potential on the time links, and its half turn and mirror
against `staggered.reflection_pullback`; or prints the energies of `numga`'s Hamiltonian and of the leapfrog's exact
modes in the lowest shell of the field scene, with their spins, for the page's level diagram to be read against; or finds the
separations at which the splitting of the two wells' lowest shell is three quarters, a half and a quarter of the level
spacing, against those the page's scenes are set at, the splitting drawn as a chart to
`plots/staggered_electron/planar_page/page_splitting_sweep`.
"""

from __future__ import annotations

import sys

import numpy as np

from examples.standard_model.fine_structure import planar
from examples.standard_model.fine_structure import planar_web as web

folder = "staggered_electron/planar_page"


# --- plumbing -------------------------------------------------------------------------
def scene_wells(scene: int) -> tuple[float, float]:
    """The page's scene numbered `scene` at its speed, the page's own: the separation of its wells, and its field in
    flux quanta."""
    return float(web.scene_separations[scene] * web.ell), float(web.scene_fields[scene])


def numga_scene(scene: int) -> tuple:
    """`numga`'s scene numbered `scene` (`numga_wells`)."""
    return numga_wells(*scene_wells(scene))


def numga_wells(separation: float, flux: float) -> tuple:
    """`numga`'s wells `separation` apart in a uniform field of `flux` quanta, at the page's scenes' speed:
    the torus, the electric potential of its wells at the middles of the cells, the lower of their periodic harmonic
    dips capped at `web.voltage_cap` times the mass, and its Hamiltonian without the potential, which the leapfrog puts
    on the time links."""
    from numga import where
    from numga.chains import MultiChain
    from numga.topology import Cubical

    cubical = Cubical.torus(web.box_shape)
    half = 0.5 * separation
    middle = (np.array(cubical.shape) // 2) * web.spacing
    box = planar.smv.vector(np.array(cubical.shape) * web.spacing).dual()
    positions = planar.smv.vector(cubical.coordinates * web.spacing - middle).dual().field()
    centres = planar.smv.vector([[-half, 0.0], [half, 0.0]]).dual()          # [2] SpacePoint-
    cap = web.voltage_cap * web.mass

    def dip(centre: planar.SpacePoint) -> planar.SpaceScalar:
        # The lower of the wells' periodic harmonic dips at the cells' middles `centre`, capped.
        nearest = planar.periodic_displacements(centre - centres[0], box).antinorm().squared()
        for other in range(1, len(centres)):
            reach = planar.periodic_displacements(centre - centres[other], box).antinorm().squared()
            nearest = where(reach < nearest, reach, nearest)
        voltage = 0.5 * web.mass * web.omega ** 2 * nearest
        return where(voltage < cap, voltage, 0 * voltage + cap)

    well = MultiChain(*(planar.ctx.include_from_algebra(dip(centre)) for centre in planar.cell_centres(cubical, positions, box)))
    masses = MultiChain(*(planar.mv.scalar(np.full((count, 1), web.mass)).field() for count in cubical.n_elements))
    hamiltonian = planar.mass_well_hamiltonian(cubical, web.spacing, masses, planar.uniform_field_coboundary(cubical, (0, 1), flux))
    return cubical, well, hamiltonian


# --- checks -------------------------------------------------------------------------
def levels() -> None:
    """The energies of `numga`'s Hamiltonian with the potential, `hamiltonian + well`, nearest the lowest shell of the
    page's field scene, each with its characters under the magnetic half turn and the mirror and its spin
    (`planar.spins`), and of the exact modes of its leapfrog made from the lowest shell's, for the page's level
    diagram to be read against."""
    import jax
    from examples.standard_model.compactified_mass import numerical as chain_numerical
    from examples.util import exact_modes, staggered
    from numga.chains import ChainMap, MultiChain

    mv = planar.mv
    scene = len(web.scene_names) - 1
    _, flux = scene_wells(scene)
    cubical, well, hamiltonian = numga_scene(scene)
    middle = (np.array(cubical.shape) // 2) * web.spacing
    box = planar.smv.vector(np.array(cubical.shape) * web.spacing).dual()
    positions = planar.smv.vector(cubical.coordinates * web.spacing - middle).dual().field()
    star = planar.hodge_star(cubical, positions, web.spacing, box)
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)
    symmetries = (planar.uniform_half_turn(cubical, (0, 1), flux), staggered.reflection_pullback(cubical, (0,)))

    def characters(states: MultiChain) -> str:
        rows = np.asarray(states.pack(), dtype=np.float64)                   # [n_states, dof]
        images = [np.asarray(operator(states).pack(), dtype=np.float64) for operator in symmetries]
        return str([tuple(np.round((rows * image).sum(axis=1) / (rows * rows).sum(axis=1), 2)) for image in images])

    # Nearest the ground shell, three quarters of the spacing above the mass, away from the antiparticles on the capped
    # plateau below the mass.
    energies, states = chain_numerical.chain_eigsh(hamiltonian + well, template, 64, web.mass + 0.75 * web.omega)
    print("the Hamiltonian's energies", np.round(np.asarray(energies.to_array()).ravel(), 4).tolist(), flush=True)
    print("   their half turn and mirror", characters(states), flush=True)
    print("   their spins", np.round(np.asarray(planar.spins(star, states).to_array()).ravel(), 2).tolist(), flush=True)
    split = ChainMap.parity(cubical.n_elements) * (mv.t * planar.Electron * mv.t.inverse())
    half_turns = well.map(lambda energy: ((mv.sa * (-0.5 * web.step)) * energy).exp())
    stepped = jax.jit(exact_modes.time_link_stepped(-mv.sa * hamiltonian, half_turns, split, web.step))
    shell = states.map(lambda chain: chain[:16])
    found, modes, residuals = exact_modes.step_modes(shell, energies[:16], stepped, split, mv.sa, web.step, 2048, 4)
    print("the leapfrog's exact modes", np.round(np.asarray(found.to_array()).ravel(), 4).tolist(), flush=True)
    print("   their residuals", np.round(np.asarray(residuals.to_array()).ravel(), 6).tolist(), flush=True)
    print("   their half turn and mirror", characters(modes), flush=True)


def check() -> None:
    """The page's step against `numga`'s leapfrog, and its magnetic half turn and mirror against
    `planar.uniform_half_turn` and `staggered.reflection_pullback`, from a state held in sixteen bits, in two wells
    in a uniform quantized field."""
    from examples.util import exact_modes, staggered
    from numga.chains import ChainMap, MultiChain
    from numga.wgsl import Shader

    mv = planar.mv
    scene = len(web.scene_names) - 1
    cubical, well, hamiltonian = numga_scene(scene)
    n_cells = 4 * cubical.n_vertices
    separation, flux = scene_wells(scene)
    half = 0.5 * separation
    quarter_flux = np.float32(2 * np.pi * flux / (4 * np.prod(web.box_shape)))
    kinds = web.kind_constants(cubical)
    setting = Shader(kinds + web.setting_source, planar.space, dict(Point=web.Point, Plane=planar.space.gatype.vector()),
                     dict(planes=web.planes, directions=web.directions))
    laid = setting((n_cells,), extent=np.array(web.box_shape, dtype=np.uint32), n_sites=np.uint32(cubical.n_vertices),
                   spacing=np.float32(web.spacing), stiffness=np.float32(web.mass * web.omega ** 2),
                   cap=np.float32(web.voltage_cap * web.mass), first=web.space.vector([-half, 0.0]).dual(),
                   second=web.space.vector([half, 0.0]).dual(), reach=np.float32(web.reach),
                   quarter_flux=quarter_flux, oscillator=np.float32(web.ell))
    # numga's wells of the electric potential at the middles of the cells, its field and its leapfrog.
    numga_potentials = np.concatenate([np.asarray(chain.batch().to_array()).ravel() for _, chain in well.items()])
    print(f"the page's potentials against numga's: largest difference {np.abs(laid['potentials'].ravel() - numga_potentials).max():.1e}", flush=True)
    assert np.abs(laid["potentials"].ravel() - numga_potentials).max() < 1e-5
    split = ChainMap.parity(cubical.n_elements) * (mv.t * planar.Electron * mv.t.inverse())
    half_turns = well.map(lambda energy: ((mv.sa * (-0.5 * web.step)) * energy).exp())
    numga_step = exact_modes.time_link_stepped(-mv.sa * hamiltonian, half_turns, split, web.step)

    constants = dict(one=mv.scalar())
    types = dict(Electron=planar.Electron, Turn=web.Turn)
    turns = Shader(web.linking_source, planar.ga, types, constants)((2 * n_cells,), n_cells=np.uint32(n_cells), halves=laid["halves"])["turns"]
    template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)
    noise = np.random.default_rng(7).standard_normal(template.pack().shape)
    held = noise.astype(np.float16)                                           # [dof], sixteen bits a component
    state = template.unpack(planar.ctx.xp.asarray(held.astype(np.float32)))
    uniforms = dict(extent=np.array(web.box_shape, dtype=np.uint32), n_sites=np.uint32(cubical.n_vertices), n_threads=np.uint32(n_cells),
                    step_size=np.float32(web.step), spacing=np.float32(web.spacing), mass=np.float32(web.mass),
                    potentials=laid["potentials"].ravel(), turns=turns)
    page_state = held.view(np.uint32).reshape(n_cells, 2)
    for entry in (web.resting_entry, web.moving_entry):
        page_state = Shader(web.step_source(cubical) + entry, planar.ga, types, constants)((n_cells,), source=page_state, **uniforms)["onward"]
    numga_state = np.asarray(numga_step(state).pack())
    page_values = np.ascontiguousarray(page_state).view(np.float16).astype(np.float64).ravel()
    difference = np.abs(page_values - numga_state).max() / np.abs(numga_state).max()
    print(f"the page's step against numga's: largest difference {difference:.1e} of the largest component", flush=True)
    assert difference < 2e-3
    # The magnetic half turn and the mirror, each read alone by its row of characters.
    projecting = Shader(kinds + web.spin_constants(cubical) + web.projecting_source + web.project_entry, planar.ga, types, constants)
    half_turn = planar.uniform_half_turn(cubical, (0, 1), flux)
    for label, operator, row in (("magnetic half turn", half_turn, [0, 1, 0, 0]),
                                 ("mirror", staggered.reflection_pullback(cubical, (0,)), [0, 0, 1, 0])):
        image = projecting((n_cells,), extent=np.array(web.box_shape, dtype=np.uint32), n_sites=np.uint32(cubical.n_vertices),
                           n_threads=np.uint32(n_cells), quarter_flux=quarter_flux,
                           source=held.view(np.uint32).reshape(n_cells, 2),
                           characters=np.array([row], dtype=np.float32))["onward"]
        reflected = np.asarray(operator(state).pack())
        image_values = np.ascontiguousarray(image).view(np.float16).astype(np.float64).ravel()
        print(f"the page's {label} against numga's: largest difference {np.abs(image_values - reflected).max():.1e}", flush=True)
        assert np.abs(image_values - reflected).max() < 1e-2
    # The magnetic half turn commutes with the step in the uniform quantized field.
    commuted = np.abs(np.asarray(numga_step(half_turn(state)).pack()) - np.asarray(half_turn(numga_step(state)).pack())).max()
    print(f"the magnetic half turn against the step in the field: largest difference {commuted:.1e}", flush=True)
    assert commuted < 1e-4 * np.abs(numga_state).max()


def sweep() -> None:
    """The gap between the upper and the lower four of the lowest eight exact modes of the leapfrog, each beside its
    quarter turn, as the wells pull apart at the page's scenes' speed: for two wells the splitting of the bonding and
    the antibonding states of their ground shell, for wells at one place its spacing from `1s` to `1p`. The separations, in the ground state's size, at
    which the splitting is three quarters, a half and a quarter of one well's spacing, against those the page's
    scenes are set at, and the splitting against the separation as a chart."""
    import jax
    from examples.standard_model.compactified_mass import numerical as chain_numerical
    from examples.util import charts, exact_modes
    from examples.util.animation import save_figure
    from numga.chains import ChainMap, MultiChain

    mv = planar.mv

    def spread(separation: float) -> float:
        cubical, well, hamiltonian = numga_wells(separation * web.ell, 0.0)
        template = MultiChain.zeros(planar.ctx, cubical.n_elements, planar.Electron)
        # Nearest the ground shell, three quarters of the spacing above the mass: the antiparticles on the capped
        # plateau lie below the mass, and nearer it than the ground shell does.
        energies, states = chain_numerical.chain_eigsh(hamiltonian + well, template, 16, web.mass + 0.75 * web.omega)
        split = ChainMap.parity(cubical.n_elements) * (mv.t * planar.Electron * mv.t.inverse())
        half_turns = well.map(lambda energy: ((mv.sa * (-0.5 * web.step)) * energy).exp())
        stepped = jax.jit(exact_modes.time_link_stepped(-mv.sa * hamiltonian, half_turns, split, web.step))
        found, _, residuals = exact_modes.step_modes(states, energies, stepped, split, mv.sa, web.step, 2048, 3)
        values = np.asarray(found.to_array()).ravel()
        print(f"separation {separation} ℓ: exact modes {np.round(values[::2], 4).tolist()}, "
              f"largest residual {float(np.asarray(residuals.to_array()).max()):.1e}", flush=True)
        lowest = np.sort(values[::2])                                         # [8]
        return float(lowest[4:].mean() - lowest[:4].mean())

    spacing = spread(0.0)
    separations = np.arange(0.0, 5.25, 0.25)                                   # [n_separations]
    shares = np.array([spread(float(separation)) for separation in separations]) / spacing
    targets = np.array([0.75, 0.5, 0.25])
    # The splitting falls as the wells pull apart from where it is widest: each share is read between the two
    # separations it lies between.
    widest = int(np.argmax(shares))
    found = np.interp(targets, shares[widest:][::-1], separations[widest:][::-1])
    print("one well's spacing", round(spacing, 4), "the splittings over it", np.round(shares, 3).tolist(), flush=True)
    print("separations at three quarters, a half and a quarter of the spacing", np.round(found, 2).tolist(), "against the page's",
          np.round([web.three_quarters_separation, web.halfway_separation, web.quarter_separation], 2).tolist(), flush=True)
    with charts.style():
        figure, axis = charts.subplots(380, 260, layout="constrained")
        axis.plot(separations, shares, "o-", color="#0f172a")
        axis.plot(found, targets, "o", color="#ea580c")
        axis.axhline(0.0, color="#0f172a", linewidth=charts.FRAME_WIDTH)
        axis.set_xlabel("separation of the wells / ℓ")
        axis.set_ylabel("splitting / 1s–1p spacing")
        axis.spines[["top", "right"]].set_visible(False)
        save_figure(figure, f"{folder}/page_splitting_sweep")


def main() -> None:
    {"check": check, "levels": levels, "sweep": sweep}[sys.argv[1]]()


if __name__ == "__main__":
    main()
