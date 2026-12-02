# Handoff: branch `staggered-electron`

This document records the state of branch `staggered-electron` (checkout `wt-staggered-electron`) on Dec 2 2026 and how to resume the work on it. The branch moves the electron of three examples of the standard model from the vertices of a cubical torus, where space was differentiated by a Fourier derivative, to a staggered lattice, where the components of the electron sit on the vertices, edges, faces and volumes of the torus and space is differentiated by the coboundary. The conversions follow an audit of every example that computes on a cubical grid. The work was parked on the owner's word before it was finished. This is a working document, to be removed before the branch is merged. Every path is given from the workspace root.

Two short names are used throughout. "The cells" are the cells of every grade together, vertices, edges, faces and volumes. "The vertex scheme" is an example as it stood before its conversion, with every component at the vertices and a Fourier derivative.

## Origin and changes

The branch was cut on Dec 1 2026 from `standard-model` at `6a1cd11b`. Its working tree carried that day's uncommitted full-even-field edits, which take the sector projection out of `molecular_orbitals`, `compactified_mass`, `fine_structure` and `hydrogen_molecule`. The commit that adds this document holds those edits and the staggered work together. `fine_structure` holds only the earlier edits. The staggered work changed three examples and added one utility module.

- `wt-staggered-electron/examples/util/staggered.py` is new and holds the shared readout and picture code for a field on the cells. `colocated` takes a `MultiChain` and returns the whole even field of the joined algebra at each vertex, by half-cell shifts in the Fourier basis. `brought_to_sites` does the same shift for the plain samples of a picture, with finer reading in the same pass. `displayed_state` is a port of `exact_modes.constrained_pick(..., travelling=True)` from `/Users/eelco/development/hobby/geometric_calculus`.
- `wt-staggered-electron/tests/examples/test_staggered.py` is new. On a torus with odd vertex counts it checks to round-off that the co-located image of the cells' spatial operator is `-t` times the sum over the axes of each axis times the half-step difference of the co-located field.
- `wt-staggered-electron/examples/standard_model/molecular_orbitals` is fully on the cells. The electron is one `MultiChain` of even elements of `t- s+ a+`. Space is differentiated by the gauged coboundary less the coboundary run back. The well is read at each cell's middle. The levels come from `solvers.lobpcg` on the squared Hamiltonian, solved in sixteen exact symmetry blocks, and time is stepped by `evolve_strang_leapfrog`. The `J_x` labels, the shell names, the gallery and the three-panel chart are readouts on co-located states. The notebook and the test file were rewritten.
- `wt-staggered-electron/examples/standard_model/hydrogen_molecule` is converted in its three-dimensional path. The electron is on the cells and steps by the leapfrog inside the unchanged composition around the protons' step. The Poisson solve is the lattice Laplacian's, and every spectral derivative is gone. The protons stay a rotor field on the vertices. The planar path and the notebook were not touched.
- `wt-staggered-electron/examples/standard_model/compactified_mass` is converted in part, in its three-dimensional path. The film's electron and quark are on the cells. The signed sweep of a quark's levels against the size of its winding (`scenarios.spectral_flow_sweep`, `core.solve_compactified_modes`) is still the vertex scheme. The seven-dimensional Hestenes-form benchmark was removed. The planar path and the five notebooks were not touched.
- `wt-staggered-electron/examples/README.md` has the entry of `molecular_orbitals` brought in line with the example.

## Audit

The audit was written before any code changed. Its full table, with the reason that each example's code or commits state and a judgement of that reason, heads `plots/staggered_electron/log.md`. The table below gives its conclusions.

| class | examples and paths |
| --- | --- |
| staggered in space and time | `electromagnetism/yee`; `standard_model/aharonov_bohm`; the planar paths of `compactified_mass`, `domain_wall`, `fine_structure` and `hydrogen_molecule`; `three_generations` on the torus (an eigen-solve only); `qcd_dynamics` and the bosons of `electroweak_higgs` (second-order form) |
| staggered in space, and in time for the field only | `two_way_qed`, planar, whose electron steps by implicit midpoint |
| staggered in time only, with no compelling reason | `molecular_orbitals`, the three-dimensional electron of `hydrogen_molecule` and the three-dimensional path of `compactified_mass` (converted here, the last in part); the fermions of `electroweak_higgs` on a one-dimensional torus (not converted) |
| co-located, with a reason | the protons of `hydrogen_molecule` and the pion field of `nuclear_skyrmions` (rotor fields); `relativity/dynamical_gravity` (a Hamiltonian that does not separate); `thermodynamics/lattice_conduction` (dissipative) |

## The owner's rulings

The rulings are recorded in `CANDIDATE_RULES.md`, in the section "On a cubical grid the default is a staggered leapfrog scheme; anything else states its reason". The quotations below are the owner's words.

- On Dec 1 he set the default: "there's got to be a really compelling reason why something that's happening on a cubical grid isn't actually a staggered scheme. By default, it should be a leapfrog staggered scheme. I'm kind of distrustful of not doing it that way, and if it has to be done that way, I'd like to know the reason why."
- On Dec 2 he set the scope: "The simulation runs staggered. That is the preferred format where it is at all viable for the simulation. As far as setup and readout code goes, go wild." Fourier transforms are accordingly fine inside a solver's internals, in the Poisson solve of `hydrogen_molecule`, in the display pick and in half-cell shifts.
- On Dec 2 he ruled that the `J_x` labels and the fine-structure panels of `molecular_orbitals`, which the first pass had dropped, are readouts and return: "we're not doing XY times electron, man. That's a readout. Yeah, the readouts are fine."
- On Dec 2 he asked for co-location by shifts: "we should have probably an FFT shifting utility, so we can FFT shift half cells to co-locate the variables for readouts, rather than doing interpolation, which is jankier. Also for rendering ... If you read everything on the vertex or everything on the cell, whereas the actual variables are staggered, the visual is noticeably broken."
- On Dec 2 he accepted co-located rotor fields where they have a reason: "it's great to know that we can also do co-located stuff ... I just want to be kind of informed and deliberate about all of this."
- On Dec 2 he overruled the widened nuclei of the first pass: "they need to be well enough resolved. That isn't unimportant, but I don't know if the animation was broken before."
- On Dec 2 he asked about the signed levels of `compactified_mass`, without ruling: "Handedness has no place on the cells. Well, does it have a place in our narrative? Or are we pinning the quirky bullshit feature of a broken discretization as somehow being worth maintaining?"

## Open questions

Each question below needs the owner. Each is followed by the evidence for it and the picture that shows it.

### The phase that signs a level in `compactified_mass`

Should the energy of a level be read by the turning in `sa`, or by `chiral_phase = xyzt * Fermion * sade` as the vertex scheme reads it? Read by `chiral_phase`, a winding of `B = +1` pulls one level through zero in one sense and its mirror pulls it in the other (`plots/staggered_electron/compactified_mass_spectral_flow.png`, crossing at `M R = 1.94`). Left multiplication by `xyzt` carries a component to the complementary cell, so the cells cannot have `chiral_phase` as a term of the simulation. Read by `sa`, the plane that the potential turns, the cells show the levels in pairs of opposite sign, and the pairs are the same for a winding and its mirror (`plots/staggered_electron/compactified_mass_levels_vertex_vs_staggered.png` and `plots/staggered_electron/compactified_mass_sweep_vertex_vs_staggered.png`). On seven vertices a side the vertex scheme gives +0.2455, -0.0217 and -0.1947 through the crossing, and the cells give ±0.0920, ±0.0964 and ±0.2328 for both windings. On eleven vertices a side the pair on the cells meets near `M R = 1.87`.

The algebra behind this was confirmed by the probes quoted in `plots/staggered_electron/log_compactified_mass.md` and by hand. The map `K = sa * chiral_phase(.)` is an involution that commutes with the vertex scheme's generator, and the energy read by `sa` is `-K` applied to the energy read by `chiral_phase`. A quark level of sixteen states is eight in each sector of `K`, because `t * fermion * t.inverse()` carries one sector onto the other within a level. The pairs of opposite sign therefore come from the choice of phase and belong to neither discretization. The electron's levels agree with this. Read by `sa`, its bound levels have no partners at the opposite energy, and the cells show its lowest level as 32 states near 0.52 where the vertex scheme, reading by `chiral_phase`, found 16 states at +0.5295. The partners at the opposite energy were never solved for in the vertex scheme. The map that carries one sector of the electron onto the other is right multiplication by `x * ade`; it was worked out by hand and not run.

Two refinements apply. The sign of `K` on the positive level flips where the pair closes, so the signed level is `-K * E` at every radius, and one sign for each winding does not describe it. Nothing on the cells conserves `K`, so the pair may miss zero by about the spread of a level's copies. Step E of the plan follows from this reading and was not started.

### The atom of `molecular_orbitals` and its resolution

Is the atom as it now stands what is wanted, at its cost? The first pass widened the nuclei until a level's copies agreed, to mass 0.8, charge 0.9 and radius 2.0 on 16 vertices a side over a box of 24. That nucleus is 1.33 cells wide and `1 / (mass * charge)` is 0.93 cells, which is a soft well where the vertex scheme had an atom (pictures `plots/staggered_electron/previous_molecular_orbitals_*`). A second pass, by an agent dispatched for it after the owner's ruling, put the vertex scheme's atom back (mass 1.6, charge 0.62 and 0.78, radius 0.55, separation 4.2) at a spacing of 0.406 on a torus of 45 by 41 by 41 vertices. There the nucleus is 1.35 cells wide, `1 / (mass * charge)` is 2.5 cells, and every level's copies lie within 4.7e-5, against fine-structure differences of 5.3e-3 and 8.0e-3 (`plots/staggered_electron/molecular_orbitals_copy_spread.png`).

With the nuclei resolved the numbers moved from the vertex scheme's. The difference between `1s sigma_g` and `1s sigma_u*` was 0.003 there and is 0.071 here, and the fine structure of `2p pi_u` was 0.0014 there and is 0.0080 here. The box shapes the upper levels. The difference `2s_1/2 - 2p_1/2` falls with the nuclear radius where the vertex scheme's chart had it rise, and its offset is not converged in the box (`plots/staggered_electron/molecular_orbitals_spectrum.png`, and the section "What the owner has not seen" of `plots/staggered_electron/log_molecular_orbitals.md`). The scenario's `main` took 2160 s on an A100. The notebook, on 33 vertices a side, took 212 s on that GPU and 856 s on eight cores.

### Solving in symmetry blocks

Is it acceptable to solve the levels block by block, and in sixteen blocks? The brief for the second pass allowed two blocks, by inversion. The agent found that the mirror of the torus in each axis and the internal map `rest_parity = -(tsa * Electron * s)` each commute with the Hamiltonian to round-off, and it solves all sixteen blocks. Each level is one state and its quarter turn in each of the eight blocks of its parity. Every block is solved, so no part of the field is left out, and the notebook says that the levels are solved block by block.

### The Hestenes-form benchmark of `compactified_mass`

Should the benchmark come back? `core.solve_reference_chiral_quarks` checked that the eight-dimensional valence level equals the level of the classic seven-dimensional chiral-quark model to 1e-4. Its kinetic term is `(t * derivative) * xy`, a right multiplication by a spatial blade, which has no staggered form, and the conversion removed it from this checkout. Under the ruling on setup and readouts it could return as a check on co-located states, but that was not ruled on. The function is in this branch's parent commit `6a1cd11b` and in `wt-standard-model` and `wt-full-even-field`.

### The fermions of `electroweak_higgs`

Do the fermions of `electroweak_higgs` have a reason to stay at the vertices? They sit on the vertices of a one-dimensional torus with a centred difference, and only their time is staggered (`core.neutral_current_evolution`, `core.chiral_barrier_evolution`, `core.massive_neutrino_evolution`). No reason is stated in the code or its commits. Their weak coupling is by handedness, through `xyzt * fermion * sade`, which may be a reason of the same kind as in the first question. It was not examined.

### The implicit midpoint in `two_way_qed`

Is the implicit midpoint needed? In the planar `two_way_qed` the electron is on the cells and steps by implicit midpoint. The stated reason is Gauss's law, kept because the current that sources the field is the derivative of one energy at the midpoint state. Nothing in the code or its notes shows that a bipartite leapfrog cannot give such a current.

### The coupling between cells and vertices in `hydrogen_molecule`

Is corner averaging the coupling that is wanted inside the simulation? The gather of the electron's charge density is the adjugate of the lift of the potential by construction, because both are `cubical.vertex_average` (`wt-staggered-electron/examples/standard_model/hydrogen_molecule/core.py`, in `vertex_densities` and in the `well` lines of `solve_electron_orbital` and `advance_coupled`). That settles whether the two are adjugates of each other. The lift averages the corners of a cell, which is an interpolation inside the simulation, and the owner's preference for half-cell shifts over interpolation was given for readouts and pictures.

### Planar renders that average onto corners

Should the planar renders move to the half-cell shift, and which of them? Three places read staggered values by averaging onto vertices: `wt-staggered-electron/examples/standard_model/hydrogen_molecule/planar_render.py` (line 62, through `planar.vertex_densities`), `wt-staggered-electron/examples/standard_model/compactified_mass/planar_render.py` (lines 181 to 186, with magnitudes taken before the averaging) and `wt-staggered-electron/examples/standard_model/aharonov_bohm` (`core.grade_strengths` and the notebook's copy of it). Step F of the plan moves them and was not started. The same pattern is likely in the planar renders of `fine_structure`, `domain_wall`, `two_way_qed` and `three_generations`, which were not looked at.

## Plan A to F

The plan was agreed with the coordinating agent on Dec 2 after the owner's rulings. No step was in flight when the work was parked.

Step A, typed co-location, is done. It is `half_steps_back` and `colocated` in `wt-staggered-electron/examples/util/staggered.py`, with `wt-staggered-electron/tests/examples/test_staggered.py`. No action remains. Two helpers of `wt-staggered-electron/examples/standard_model/molecular_orbitals/numerical.py` are candidates to move into the utility: `reflection_pullback`, of which `hydrogen_molecule` keeps a copy in its core, and `fourier_slope`.

Step B, `molecular_orbitals` with the vertex scheme's atom, the symmetry blocks and the readouts, was done by the second pass and has not been reviewed line by line. Its files are everything in `wt-staggered-electron/examples/standard_model/molecular_orbitals` and `wt-staggered-electron/tests/examples/standard_model/test_molecular_orbitals.py`, and its log is `plots/staggered_electron/log_molecular_orbitals.md`. Its departures from its brief are the second and third questions above. The `--cinema` flag of its scenarios was never run. The next action is the owner's look at the pictures and the departures, and then a review of the code against `CHECKLIST.md`; a mechanical scan for array extraction and sector projectors found nothing.

Step C, the comment above `n_copies`, is done (`wt-staggered-electron/examples/standard_model/molecular_orbitals/core.py`, lines 55 to 59).

Step D, moving one-off scripts onto the branch, is done in part. `scenarios.store_spreads` and `scenarios.draw_spreads` of `molecular_orbitals` replace `taste_splitting_probe.py`, and `scenarios.solve_levels` replaces the two level scripts. The old scripts remain in `plots/staggered_electron/` (`coarse_levels_staggered.py`, `taste_splitting_probe.py`, `molecular_orbitals_levels_staggered.py`) and no longer run, because they call `scenarios.solve_orbitals`, which no longer exists. `molecular_orbitals_levels_vertex.py` and `molecular_orbitals_levels_chart.py` need a checkout of the vertex scheme and stay there, quoted in `plots/staggered_electron/log.md`. The one-off scripts of the other two examples are quoted in their logs and were not moved. The next action is to move those that a kept picture depends on into the scenarios of their example.

Step E, the sweep of `compactified_mass` on the cells with `sa` as its phase, was not started. The next action is a readout test on seven vertices a side. Solve the positive level nearest zero for `B = +1` and for `B = -1` at radii 0.95, 1.25 and 1.55 with `core.fermion_levels`. Co-locate the level's states with `staggered.colocated(states, cubical, stack((mv.x, mv.y, mv.z)), mv.t)`. Read `K = sa * chiral_phase(.)` as a matrix on the span of the level, and draw `-K * E` for both windings into `plots/staggered_electron/`. If the readout separates a winding from its mirror, draw `compactified_mass_spectral_flow.png` from the cell solve and that readout, with the lump of `B = 0` unsigned, and take `solve_compactified_modes`, `_apply_hamiltonian`, `_apply_precond` and the spectral helpers of `numerical.py` out. If the pair misses zero by the spread of the copies, show that in the picture and say so. If the readout does not separate them, leave the vertex sweep in place and report what `K` read.

Step F, the planar renders on the half-cell shift, was not started. Its files are named in the last question above. Each picture it changes is to be written to `plots/staggered_electron/` beside a copy of the previous one.

## Pictures and runs

All pictures of this work are in `plots/staggered_electron/`. The vertex scheme's pictures of the same scenarios are in `plots/molecular_orbitals_full_field/` and `plots/full_even_field/`. Each row of the table names pictures in `plots/staggered_electron/` and the run that wrote them.

| pictures | run |
| --- | --- |
| `molecular_orbitals_2p_gallery.gif`, `molecular_orbitals_2p_closeup.gif`, `molecular_orbitals_spectrum.png`, `molecular_orbitals_copy_spread.png` | `python -m examples.standard_model.molecular_orbitals.scenarios`, 2160 s on an A100, every check passed; redrawn from the stored states by the same module with `--stored`, 244 s; the states are in `states/` (668 MB) |
| `molecular_orbitals_2p_ring.gif` | the notebook `molecular_orbitals.ipynb`, 212 s on the A100 and 856 s on eight cores |
| `previous_molecular_orbitals_2p_gallery.gif`, `previous_molecular_orbitals_2p_closeup.gif`, `previous_molecular_orbitals_2p_ring.gif`, `previous_molecular_orbitals_spectrum.png` | the first pass with the widened nuclei, 16 vertices a side, `main` 1854 s on eight cores |
| `previous_molecular_orbitals_copy_spread.png` | an earlier spread chart of the second pass |
| `molecular_orbitals_levels_vertex_vs_staggered.png` | the first pass's one-off scripts: energies state by state, vertex scheme against cells, for the narrow nuclei on 11 vertices a side and the widened ones on 16 |
| `hydrogen_molecule_covalent_bond.gif`, `hydrogen_molecule_bonding_vs_antibonding.gif`, `hydrogen_molecule_morse_curve.png` | `python -m examples.standard_model.hydrogen_molecule.scenarios`, 31 vertices a side, 24 frames, 2509 s on eight cores, every check passed |
| `film/hydrogen_molecule_covalent_bond.gif`, `film/hydrogen_molecule_bonding_vs_antibonding.gif` | `python -m examples.standard_model.hydrogen_molecule.scenarios film`, run separately by the coordinating agent: 75 frames each, 8602 s, 10 GB at its peak, exit 0, with `film/run.log` beside them |
| `hydrogen_molecule_coarse_preview.gif`, `vertex_hydrogen_molecule_coarse_preview.gif`, `hydrogen_molecule_levels_vertex_vs_staggered.png` | cells and vertex scheme on 15 and 9 vertices a side, by one-off scripts quoted in `log_hydrogen_molecule.md` |
| `compactified_mass_electron_to_baryon.gif` | `python -m examples.standard_model.compactified_mass.scenarios film`, 11 vertices a side, 1040 s, every check passed |
| `compactified_mass_spectral_flow.png`, `compactified_mass_relation.png` | `python -m examples.standard_model.compactified_mass.scenarios`, 1704 s; the sweep in it is the vertex scheme's |
| `compactified_mass_coarse_preview.gif`, `compactified_mass_coarse_preview_run1.gif`, `compactified_mass_coarse_preview_run2.gif`, `vertex_compactified_mass_coarse_preview.gif`, `compactified_mass_levels_vertex_vs_staggered.png`, `compactified_mass_sweep_vertex_vs_staggered.png` | cells and vertex scheme on seven and eleven vertices a side, by one-off scripts quoted in `log_compactified_mass.md` |

In the antibonding panel of `plots/staggered_electron/film/hydrogen_molecule_bonding_vs_antibonding.gif` the cloud's shape and brightness change strongly between sampled frames. This was not compared against the vertex scheme.

Four logs in `plots/staggered_electron/` say more: `log.md` (the audit, the first pass of `molecular_orbitals` and the level tables), `log_molecular_orbitals.md` (the second pass), `log_hydrogen_molecule.md` and `log_compactified_mass.md`.

## Verification

Every run was on Google Colab, and nothing ran on the owner's machine. The tests below ran on the session `staggered-electron` (8 cores, jax 0.11.1, numpy 2.4.6) from an upload of the working tree as it is committed.

| test files | outcome |
| --- | --- |
| `tests/examples/test_staggered.py`, `tests/examples/standard_model/test_molecular_orbitals.py` | 5 passed in 36 s |
| `tests/examples/standard_model/test_hydrogen_molecule.py` | 4 passed in 79 s |
| `tests/examples/standard_model/test_compactified_mass.py` | 11 passed in 194 s |
| `tests/test_notebooks_are_clean.py -k "molecular_orbitals or hydrogen_molecule or compactified_mass"` | 7 passed |
| `tests/examples/test_math_without_plotting.py` | 1 passed in 62 s |

The notebooks were executed headlessly from their own folders. The notebook of `molecular_orbitals` ran at its second pass, which is its committed state. The notebook of `hydrogen_molecule` and the five notebooks of `compactified_mass` ran after the first pass; their examples' code has not changed since, and `staggered.py` has since gained only `half_steps_back` and `colocated`, which they do not use.

Several things were not verified. Nothing ran with the package versions of the owner's environment (jax 0.6.0, numpy 2.2.5). The `--cinema` flag of `molecular_orbitals` was never run. The code of the two dispatched conversions (`hydrogen_molecule`, `compactified_mass`) and of the second pass of `molecular_orbitals` was scanned mechanically for sector projectors, conditions on `zt` or `yx`, and array extraction in a core or in the math of a scenario, and was not reviewed line by line against `CHECKLIST.md`. The pinned pictures in the checkout were not replaced. `fine_structure` was not touched by this work, and its tests were not rerun.

## Remote runs

Nothing computational runs on the laptop; every run goes to a Colab session through `~/.local/bin/colab`. The steps below are the recipe this work used.

1. Start a session with `colab new -s <name> --high-mem` (8 cores, 50 GB) or with `--gpu L4`, `--gpu T4` or `--gpu A100`. A 503 on a GPU request often clears on a retry, and the account holds about four sessions at once.
2. Pack the checkout from inside it with `COPYFILE_DISABLE=1 tar --no-xattrs --exclude='__pycache__' --exclude='*.gif' --exclude='*.png' -czf <scratch>/checkout.tar.gz numga examples tools tests pyproject.toml`. Without those two settings macOS sidecar files make `test_notebooks_are_clean` fail. Send it with `colab upload -s <name>` and unpack it to `/content/checkout`.
3. Once on a new machine, run `apt-get install -y mesa-vulkan-drivers libvulkan1` and `pip install wgpu psutil pytest nbclient nbformat ipykernel`.
4. Run with the working directory `/content/checkout` and the environment `PYTHONPATH=/content/checkout MPLBACKEND=Agg NUMGA_PLOTS=/content/plots NUMGA_PLOTS_DUMP=/content/plots_dump JAX_ENABLE_X64=1`, either through `colab exec -s <name> -f <script.py> --timeout <seconds>` with a script that runs the command and prints the tail of its log, or through `colab ssh -s <name> -- "<command>"`. A long module run goes through the pool, `python -m tools.pool run --memory <GB> -- python -u -m <module>`. A notebook runs from its own folder with `jupyter execute <notebook>`.
5. Fetch the pictures with `colab download` into `plots/staggered_electron/`, and end with `colab stop -s <name>`. A session left idle for a few hours is taken away with its files.
