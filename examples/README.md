# Examples

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for how examples and notebooks are organized.

## Geometry

- [Projection](geometry/projection/) — Pinhole cameras, shadows and stereo correspondences use the same join-and-meet construction.
- [Scenegraph](geometry/scenegraph/) — Composed maps carry an articulated scene through its camera and onto the image plane.
- [Fitting](geometry/fitting/) — An eigenproblem fits points, lines and planes to noisy samples.
- [Registration](geometry/registration/) — Rotor and motor eigenproblems align corresponding point clouds.
- [Pose from three markers](geometry/three_point_pose/) — Three point, line and plane matches determine an object's rigid pose.
- [Rational Bézier curves](geometry/bezier/) — Weighted control points trace a conic and its cone of rays.
- [Sundials](geometry/sundial/) — The sun's motion determines hour lines and seasonal shadow paths on a horizontal dial.
- [Origami](geometry/origami/) — Crease intersections and rigid folds turn a sheet of paper into a Kabuto helmet.
- [Rubik's cube](geometry/rubiks_cube/) — The same quarter-turn maps move, draw and solve the cube's stickers.

## Estimation

- [Camera pose fitting](estimation/camera_fit.py) — JAX differentiates through a motor and camera map to recover pose from image measurements.
- [Kalman pose filter](estimation/kalman/) — A moving body's pose and uncertainty are updated from motion and measurement estimates.
- [Epipolar reconstruction](estimation/epipolar/) — Corresponding sight rays recover two cameras' relative pose and the points they observe.
- [Multi-view reconstruction](estimation/multiview/) — Sight cones with image uncertainty determine landmarks and camera poses together.
- [Odometry](estimation/odometry/) — Relative pose measurements and loop closure determine a robot's most likely trajectory and its uncertainty.
- [Station keeping](estimation/pose_diffusion/) — A covariance describes how far gusts push a vessel from its controlled position and heading.
- [Riccati feedback](estimation/riccati/riccati.ipynb) — Optimal feedback docks a vessel with three thrusters while balancing accuracy and effort.
- [Fuel-optimal rocket hover-slam](estimation/rocket_lander/hover_slam.ipynb) — Planar projective geometry joined with degenerate velocity, fuel, and nozzle-heat directions plans a non-metric Pontryagin hover-slam.
- [Thermal-limited rocket landing](estimation/rocket_lander/thermal_landing.ipynb) — Penalizing quadratic nozzle heating in the same non-metric Pontryagin algebra spreads thrust earlier and reverses the shadow price of fuel at launch.

## Surfaces

- [Quadric error metrics](surfaces/qem/) — Summed face quadrics place edge contractions, from a single ridge to progressive simplification of the bunny.
- [Skinning](surfaces/skinning/) — Blending motors and blending their maps produce different deformations of a jointed surface.
- [Surface curvature](surfaces/surface_curvature/) — A quadric's polarity determines its tangent planes, principal curvatures and curvature directions.
- [As-rigid-as-possible deformation](surfaces/arap/) — Moving a few vertices bends a mesh while keeping each neighbourhood close to a rigid rotation.
- [Projective Loop subdivision](surfaces/projective_loop/) — Subdivision averages homogeneous points whose weights control how strongly they pull the surface.
- [Motor Loop subdivision](surfaces/motor_loop/) — Subdivision averages and normalizes motors to refine a field of rigid frames.
- [Weighted dual meshes](surfaces/weighted_dual/) — A convex polyhedron and its polar dual produce paired meshes on the sphere.
- [Koebe polyhedra](surfaces/koebe/) — Circle tangencies construct polyhedra whose edges all touch the unit sphere.
- [Lifts and reciprocal diagrams](surfaces/reciprocal/) — Heights on a planar mesh determine crease stresses and a reciprocal diagram.
- [Spin transformations](surfaces/spin_transformations/) — A field of scaled rotors deforms a surface to change its mean curvature while preserving angles.
- [Spinor waves](surfaces/dirac_waves/) — A sparse Dirac map propagates a spinor field over a triangulated sphere.
- [Surface connections](surfaces/connections/) — Parallel transport constructs tangent fields, their singularities and stripe patterns on curved surfaces.
- [Developable surfaces](surfaces/developability/) — A mesh flows towards patches that can be flattened without stretching.
- [Discrete K-surfaces](surfaces/k_surfaces/) — Compatible reflections grow saddle surfaces and their Bäcklund partners.
- [Whitney forms](surfaces/whitney_forms/) — Corner hat functions and edge one-forms interpolate vertex and edge cochains across triangles and tetrahedra and pull material conductivity back to the mesh.
- [Regge calculus](surfaces/regge_calculus/) — Edge-length readings define triangle correlations, corner turns reveal intrinsic curvature, and an adjugate assembles the conduction response.
- [Dirac–Kähler mixed-grade fields](surfaces/dirac_kahler/) — A geometric derivative couples wave components on an annulus; coloured reliefs show their propagation and conversion at the boundary.
- [Smooth frame fields](surfaces/frame_fields/) — Interpolated rotors split turning from chord stretch; a disk wraps a director sphere, and coloured ribbons reveal a relaxing frame field.
- [Minimal surfaces and conjugates](surfaces/minimal_surfaces/) — Quarter-turned triangle sides relax a domed disk onto a soap film, boundary side sums recover harmonic conjugate minimal surfaces, and Bonnet's circle uncurls a catenoid into a helicoid.

## Quadrics

- [Projective quadrics](quadrics/quadrics/) — Plane-to-point maps describe ellipsoids, their tangent planes and their rigid motions.
- [Gaussian fitting](quadrics/gaussian/) — Homogeneous point moments determine a Gaussian and its one-standard-deviation quadric.
- [Spherical quadrics](quadrics/spherical_quadrics/) — A quadratic cone cuts the sphere into a conic described by points or tangent great circles.
- [Conformal spherical quadrics](quadrics/cga_spherical_quadrics/) — Conformal motions deform spherical regions defined by quadric maps.
- [Sphere rendering](quadrics/conformal_elliptical/) — Planes across the cube's rotation axes draw a symmetric pattern of great circles on the sphere.
- [Quadric collision](quadrics/quadric_collision/) — Blends of dual ellipsoids determine separation, contact and overlap.
- [Cayley–Klein geometry](quadrics/cayley_klein/) — A chosen absolute quadric supplies distances, angles and perpendiculars to projective geometry.
- [Spherical rigid-body dynamics](quadrics/elliptic_physics/) — The same construction moves and collides quadric bodies on the two- and three-sphere.
- [Rendering on the three-sphere](quadrics/s3_raytracer/) — Projected quadrics give the visible outlines of bodies in spherical space.
- [Cyclides on the three-sphere](quadrics/cyclides/) — Great-circle rays intersect Dupin cyclides in the conformal model of spherical space.
- [Solids cut from quadrics](quadrics/csg_raytracer/) — Intersections and differences of quadrics form solids for ray tracing.
- [Glass cyclide](quadrics/glass_cyclide/) — Reflection and refraction reveal a glass Dupin cyclide represented by a conformal quadric.

## Mechanics

- [Inertia](mechanics/inertia.py) — Two eigenproblems recover a body's principal frame and its pose motor from its inertia.
- [Simplex moments](mechanics/simplex.py) — Weighted points integrate the second moments and inertia of simplices in arbitrary dimensions.
- [Stiffness and normal modes](mechanics/modes/) — Stiffness and inertia maps determine the vibration modes of a suspended plate.
- [Tennis racket instability](mechanics/tennis_racket/) — A freely spinning body tumbles when its rotation starts near the intermediate principal axis.
- [Lie integrators](mechanics/lie_integrators.py) — Rigid-body time integration evolves pose motors and motion rates under applied loads.
- [Rigid-body chains](mechanics/xpbd/) — Position-based constraints keep a moving chain's rigid links joined at their anchors.
- [Flexible bodies, rigidly joined](mechanics/modal_xpbd/) — Low vibration modes let connected girders bend while their point constraints stay closed.
- [Robot arm kinematics](mechanics/robot_arm/) — Joint motors and carried axes determine gripper motion, joint torques and target tracking.
- [Arm manipulability](mechanics/manipulability/) — Joint axes determine the gripper's velocity and force ellipsoids as the arm changes pose.
- [Articulated robot dynamics](mechanics/articulated/) — Brax's humanoid in reduced coordinates: inverse and forward dynamics, its mass matrix pulled back through the map from hinge speeds to link rates, and an implicit step with the ground's contact as extra inertia, as it drops limp onto the ground; compiled with JAX.
- [Spinning top](mechanics/spinning_top/) — A top built from ellipsoids moves in contact with a concave bowl.
- [Asymmetric hollow spinning top](mechanics/hollow_top/hollow_top.ipynb) — An asymmetric hollow spinning top flips upside down onto its stem for one spin direction while the opposite spin stays upright.
- [Rolling ball](mechanics/rolling_ball/) — A ball's orientation changes as it rolls around a closed path on a table.
- [Tricycle](mechanics/tricycle/) — Wheel constraints determine steering motion in the plane and in space.
- [Hanging chain](mechanics/hanging_chain/) — Newton's method balances the forces on a chain suspended between two pins.
- [Kepler motion](mechanics/kepler/) — A scaled position spinor regularizes close passages in a Kepler orbit.
- [Foucault's pendulum](mechanics/foucault/) — Earth's rotation turns a pendulum's swing plane relative to its floor.
- [Tides](mechanics/tides/) — Soft gravitational masses produce a tidal map that stretches a cluster of stars.
- [Rattleback](mechanics/rattleback/) — An asymmetric rolling body exchanges rocking and spin, reversing its spin back and forth.

## Elasticity and materials

- [Stress in an elastic cube](mechanics/stress/) — Strain and stress maps determine face tractions, principal directions and Mohr's circle.
- [Area transport](mechanics/area_transport/) — A deformation carries edges, oriented areas and volumes through a complete flattening.
- [Composite strip](mechanics/composite_strip/) — Fibre directions couple axial extension to twist in a laminated strip.
- [Piezoelectric bimorph](electromagnetism/piezoelectric/piezoelectric.ipynb) — One constitutive coupling bends a layered continuum under voltage and generates an electrical signal under load.
- [Crystal waves](mechanics/crystal_waves/) — Crystal stiffness determines elastic wave speeds, polarizations and energy focusing.
- [Seismic waves](mechanics/seismic_waves/) — Constant-strain triangles carry P, S and surface waves through a solid shell around a liquid core, which casts a shadow for the S waves.
- [Beam bending](mechanics/bending/) — Loads on thin-walled cantilevers produce bending and torsion according to the cross-section's geometry.
- [Elastica](mechanics/elastica/) — End loads bend elastic rods into buckled shapes, curls and helices.
- [Crystal slip](mechanics/slip_systems/) — Applied tension selects slip systems and turns a metal crystal as it yields.
- [Earthquake beachballs](mechanics/earthquake/) — Fault slip determines a moment map, seismic radiation and its beachball diagram.
- [FreeForm elasticity](mechanics/freeform/) — Blending a few affine motions deforms an elastic solid without a simulation mesh.
- [Odd elasticity](mechanics/odd_elasticity/) — Active bonds exert sideways forces under extension and exchange work over deformation cycles.
- [Discrete shells](mechanics/shells/) — Edge stretching and hinge bending determine the deformation of thin triangle meshes.

## Fluids and floating bodies

- [Joukowski wing](fluids/wing/) — A potential flow bends around a wing with vanishing divergence and curl outside it.
- [Leapfrogging vortices](fluids/vortices/) — Planar vortices move one another through the velocity fields they induce.
- [Jeffery orbits](fluids/jeffery/) — Rigid ellipsoids tumble in a shear flow according to their shape and orientation.
- [Nematic liquid crystals](fluids/liquid_crystals/) — A bivector derivative reads orientational torque; half-charge defects relax and move under active stress.
- [Hydrostatic stability](fluids/floating/) — Water pressure determines restoring loads on floating bodies from small tilts to capsizing.
- [Kirchhoff's equations](fluids/kirchhoff/) — Added fluid inertia changes the motion of an ellipsoid through still ideal fluid.
- [Smoke rings](fluids/smoke_rings/) — Vortex filaments evolve under their own curvature and the flow induced by neighbouring rings.
- [Vortices on the sphere](fluids/sphere_vortices/) — Point vortices carry circulation and induce motion on a spherical surface.
- [Swimming without inertia](fluids/stokes_swimmer/) — Cyclic shape changes propel a swimmer while fluid forces and torques balance at every instant.
- [Stokes flow on a mesh](fluids/dec_stokes/) — Incidence and diagonal Hodge maps determine pressure and flux through a channel around an obstacle.
- [Diffusion on a sphere of rays](fluids/projective_sphere_flow/) — Homogeneous corner weights vary rational interpolation and the polar dual while diffusion stays on a fixed sphere; the same quotient works in the affine plane.
- [Laplacian eigenfunction fluids](fluids/eigen_fluids/) — Whitney gradients and precomputed mode interactions evolve vortices on the Stanford bunny and shear layers on a sphere.
- [Magnetohydrodynamics on a sphere](fluids/mhd_sphere/mhd_sphere.ipynb) — In spacetime, a frozen-in field is one whose flux function's gradient pairs to nothing with every worldline; a differential rotation winds it up until its current gathers in thin sheets and reconnects into magnetic islands.
- [Electrokinetic transport](fluids/electrokinetics/) — Pressure and electric potential as one field in spacetime joined with a direction for volume drive flow and current through wavy charged channels, reciprocally, while the double layer's osmotic pressure and field balance across them.
- [Capillary electrophoresis](fluids/electrokinetics/electrophoresis.ipynb) — A pressure drop draws a band of dye into a parabola while a field carries it as a plug, and dyes of opposite charge part into two plugs.
- [Rayleigh–Bénard convection](fluids/convection/) — Volume, mass and entropy as three degenerate directions joined to the plane: gravity's commutator with a parcel pulls its mass alone, buoyancy turns a heated layer over in rolls, and a step at the midpoint closes the energy budget to round-off while the entropy rises.
- [Salt fingers](fluids/saltfingers/) — Volume, mass, entropy and salt as four degenerate directions joined to the plane: one flux of whole parcels carries heat and salt alike, salt spreads a tenth as fast as heat, and warm salty water over cold fresh water grows fingers across its interface.
- [Superfluid helium](fluids/superfluid/) — Mass and entropy as two degenerate directions joined to the plane: one commutator pushes the superfluid and the normal fluid, one eigenproblem gives second and fourth sound against measurement, and a heat pulse rings as second sound against a wall of powder that passes pressure but no heat.

## Relativity

- [Radar ranging](relativity/radar/radar.ipynb) — Echo times recover a moving reflector's range and velocity in projective spacetime.
- [Satellite navigation](relativity/gps/gps.ipynb) — Light-cone correlations recover a receiver's position and clock error, while timing readouts determine its uncertainty.
- [Distributed impulses](relativity/impulse/) — Continuous worldlines expose the strains behind the ladder paradox and Bell's spaceships.
- [Gravitational-wave curvature](relativity/curvature/) — A spacetime curvature map determines the tidal deformation caused by a passing wave.
- [Dirac electron](relativity/dirac/) — A spacetime spinor carries the electron's density, current and spin through its action as a map.
- [Dirac, Weyl and Majorana spinors](relativity/spinors/) — Three kinds of particle state occupy one real spacetime spinor space.
- [Gravitational lensing](relativity/gravitational_lensing/) — Point masses bend sightlines to produce multiple images of a source.
- [Inside a closed universe](relativity/gravitational_waves/rendering.ipynb) — Rays walked from tetrahedron to tetrahedron, straight across each one's chart, show the round three-sphere from inside, through the 600-cell and an irregular mesh.
- [Gravitational waves of a closed universe](relativity/gravitational_waves/waves.ipynb) — Regge calculus on the 600-cell rings the closed universe's slowest wave past soft, tuned and stiff crystals, seen from inside through the waves.
- [Gravitational waves below the Hopf circles](relativity/gravitational_waves/hopf_projection.ipynb) — A travelling quadrupole, the same all along the Hopf circles, stretches the sphere below them, rings triangles of atoms and bends a bundle of light.
- [Nonlinear gravitational waves in coframe gravity](relativity/gravitational_waves/coframe_waves.ipynb) — A vertex coframe and its Maurer–Cartan background curl on the 600-cell evolve nonlinear quadrupole waves, clock-rate modulation and closed-universe expansion with a local symplectic midpoint stepper.
- [Dynamical gravity](relativity/dynamical_gravity/dynamical_gravity.ipynb) — One dimension-agnostic symplectic Hamiltonian evolves nonlinear colliding gravitational waves across spacetime dimensions and fuses two self-gravitating three-dimensional Skyrmions into a toroidal baryon-two state seen through curved light rays. The [compact-circle scenarios](relativity/dynamical_gravity/compact_scenarios.py) compare the spread of two pulses, follow a collision and solve for radial profiles of a gravitational wave in its own potential well.
- [Kerr ray tracing in GTG](relativity/kerr/kerr.ipynb) — Gauge theory gravity transports light and polarization past a rotating black hole.
- [Kerr ray tracing with a metric](relativity/kerr/kerr_metric.ipynb) — The metric and connection describe light and polarization in the same black-hole scene.
- [Kerr ray tracing with a coframe connection](relativity/kerr/kerr_coframe.ipynb) — Exterior derivatives of a coframe potential determine the connection and turn light and polarization by one bivector commutator.
- [Kerr metric, gauge, and coframe formulations side by side](relativity/kerr/kerr_comparison.ipynb) — Equatorial rays and polarized accretion-disk images compare the metric, gauge, and coframe-connection formulations directly.
- [Kerr ray tracing on the GPU](relativity/kerr/kerr_gpu.ipynb) — A WebGPU shader traces camera rays and polarization backward past a rotating black hole and its accretion disk.
- [LIGO antenna patterns](relativity/ligo/) — Detector arms respond differently to gravitational waves arriving from different directions and polarizations.
- [Twistors and linked light](relativity/twistors/) — Twistors describe light rays and a twisting family of rays filling spacetime.
- [Terrell rotation](relativity/terrell/) — Light travel times determine photographs of bodies passing a camera near the speed of light.
- [Thomas precession](relativity/thomas_precession/) — Successive boosts turn a particle's frame and contribute to the spin motion measured in muon experiments.
- [Waves off a moving mirror](relativity/moving_mirror/) — A mesh of spacetime, solved over the whole history at once, follows a scalar pulse reflecting from an advancing mirror.

## Quantum

- [Magnetic resonance](quantum/magnetic_resonance/) — Driven and relaxing spins produce nutation, resonance line shapes and spin echoes.
- [A rotating Bose–Einstein condensate](quantum/condensate/) — The condensate as a vector in a plane of its own joined to the trap's plane, the trap's turning and the wave's two bivectors kept apart: stirred in real time by a rotating elliptical trap, with a little damping, it draws quantized vortices in from its rim into a lattice as dense as Feynman's rule asks.
- [Magnetic skyrmions](quantum/skyrmions/) — Exchange carried across each bond by a rotor twisted about it is the Dzyaloshinskii–Moriya interaction: on a triangular lattice the spins crystallize into a lattice of skyrmions, vanish into a ferromagnet and give way to a spiral as the field is swept, and drift at the skyrmion Hall angle under a current.
- [Graphene](quantum/graphene/) — Electron hopping produces Dirac cones, pseudospin textures and a Berry phase around each cone.
- [Graphene edge states](quantum/kane_mele/) — Spin-orbit coupling produces boundary states in a finite graphene flake.
- [Two spins](quantum/two_spins/) — Exchange interactions entangle a pair of spins and change their Bell correlations.
- [Quantum process tomography](quantum/process_tomography/) — Prepared states and measured probabilities reconstruct a noisy qubit gate.
- [Stabilizer code](quantum/stabilizer/) — Four physical qubits encode two logical qubits while detecting single-qubit bit and phase errors.
- [Hubbard dimer](quantum/hubbard_dimer/) — Two electrons hop between two sites while paying an energy cost for sharing a site.
- [Hubbard ring](quantum/hubbard_ring/) — Exterior products enforce exclusion and exchange signs for four electrons on a four-site ring.
- [Kitaev wire](quantum/kitaev_wire/) — A moving gate transports Majorana modes at the boundaries of a topological segment.
- [Superconducting condensate](quantum/superconductivity/) — Coupled Anderson pseudospins produce oscillations of a superconducting gap.
- [Neutrino flavour](quantum/neutrino_isospin/) — Coherent evolution and decoherence change neutrino flavour probabilities during propagation.
- [Affine E8 Toda theory](quantum/affine_toda/) — Derivatives of a root-based potential determine masses and three-mode interactions.
- [Spin(10) particle charges](quantum/particle_charges/) — Gauge actions on a spinor distinguish its particle sectors and their charges.

## Standard Model

- [The staggered leapfrog](standard_model/staggered_leapfrog/) — The explicit leapfrog of the Yee scheme steps fields of every grade on the cells of cubical tori of one, two and three dimensions, each half of a field updated from the other because the rate anticommutes with `split = parity * (t * Field * t.inverse())`. The step keeps the scalar part of `duality(field) & (field + step * rate_moving(field))`, and with a potential on the edges along time the same form with half turns inside it; it commutes with a change of gauge and grows without bound past `2 / (4 * n_dim / spacing**2 + mass**2) ** 0.5`. A compact direction of two cells gives waves that travel inside the light cone with the mass `2 / spacing`, held in a well where the compact direction is longer. A companion pure-NumPy notebook, [`staggered_stencil.ipynb`](standard_model/staggered_leapfrog/staggered_stencil.ipynb), writes the same sixteen-blade `x+ y+ z+ t-` leapfrog, its Yee bivector slice, and the two-cell compact-dimension mass isomorphism directly with `np.roll` finite-difference stencils and zero framework machinery.
- [The Aharonov–Bohm effect](standard_model/aharonov_bohm/) — A `MultiChain` electron pulse splits around a ring on a cubical torus and meets itself on the far side, with a tube of magnetic flux through the ring modelled as edge rotors in `sa`. No field reaches the electron, yet the brightness where the halves meet follows `(1 + (sa * flux).exp()) / 2`.
- [Compactified mass](standard_model/compactified_mass/) — A free fermion has the same dispersion for every direction of its mass vector. Planar examples explore Landau levels, spin–orbit splitting, trembling motion and binding by a vortex.
- [The direction of mass](standard_model/compactified_mass/winding_vs_folding.ipynb) — A winding and a fold give different spectra even when the mass and the lengths of its local differences agree. Further examples vary the [separation of the cores](standard_model/compactified_mass/vortex_separation.ipynb), [fill the cores along a third direction](standard_model/compactified_mass/core_filling.ipynb) and compare [a baryon with its mirror](standard_model/compactified_mass/mirror_baryon_scenarios.py).
- [Fine structure and the Zeeman effect](standard_model/fine_structure/) — A planar `MultiChain` electron orbits in a round well on a cubical torus with a magnetic field as rotors on the edges. The level that circles with its spin splits, the one that circles against it does not, and a dumbbell's two spin parts turn opposite ways until a field holds one still. A second planar scenario follows the lowest shells of an electron in a harmonic well of its mass as its speed grows, where spin and orbit split them, and as a magnetic field fans them out. The entry point computes the levels of an electron about a point charge in space through the Paschen–Back crossover. A live WebGPU page, [`electron_webgpu.html`](standard_model/fine_structure/electron_webgpu.html), steps the electron on the cells of a three-dimensional torus with the same leapfrog, in two harmonic wells of the electric potential and a field along their axis, its sliders the wells' separation in the ground state's size, the ground state's v/c and the field's cyclotron frequency over the level spacing; a solve that runs on behind the picture draws its levels by the symmetries of the turns about the wells' axis and the mirror between them, each spin of a level a field splits its own, and the reader flies through it. Its planar companion, [`planar_electron_webgpu.html`](standard_model/fine_structure/planar_electron_webgpu.html), steps the planar electron in two harmonic wells of the electric potential and a magnetic field across the plane, its sliders the wells' separation in the ground state's size, the ground state's v/c and the field's cyclotron frequency over the level spacing; a solve that runs on behind the picture and carries each level's name through the sliders' changes draws its levels by the symmetries of the half turn about the middle and the mirror between the wells, and refines the shown state onto a pure mode.
- [Two charges and their field](standard_model/two_way_qed/) — Two charged `MultiChain` electron pulses on a cubical torus interact through the electromagnetic field between them, with edge rotors carrying the potential and the coboundary edge pairing giving the discrete Noether current. Opposite charges draw together and like charges part while discrete Gauss's law holds at every site; the entry point computes spontaneous radiative decay, retarded scattering, and helium screening on simplicial topologies.
- [A self-interacting electron in its own field](standard_model/self_field/) — A staggered `MultiChain` electron in a harmonic well couples to its own dynamical electromagnetic field on a periodic cubical torus strictly in `float32`: the notebook walks through the symplectic Yee + Cayley implicit-midpoint scheme and exact variational Noether current on a fast planar torus, while `scenarios.py` exposes 3D GPU entry points (`core`, `triggered`, `zeeman`, `larmor`, `double_well`, `settling`, `all`) establishing electrostatic swelling, stimulated-emission resonance, Dirac `g = 2` Zeeman splitting and helical polarization, Larmor `omega^3` scaling, and double-well two-electron Breit spin–spin interactions.
  - [Stimulated emission](standard_model/self_field/stimulated_emission.ipynb) — A pulse passes through a well containing one excited electron. A second run without the pulse shows how the light changes the ground-state population and the energy radiated by the electron.
- [Nuclear skyrmions](standard_model/nuclear_skyrmions/) — Topological nuclei are modelled as chiral pion fields on a simplicial three-sphere and a planar cubical torus. Five notebooks compute hollow polyhedral nuclei from `B = 1` to `B = 12`, spin-isospin repulsion and deuteron fusion, charged radiative nuclei, nuclear binding across the periodic table, and a struck nucleus alongside an interactive WebGPU page.
- [Neutral atoms on a three-sphere](standard_model/atoms/) — Real `MultiChain` electrons bind to a topological `B = 1` proton or cubic `B = 4` alpha Skyrmion on a closed simplicial three-sphere, showing the finite-nuclear-size `2s - 2p` shift and live `1s + 2p` dipole emission conserving discrete Gauss's law.
- [A covalent hydrogen molecule](standard_model/hydrogen_molecule/) — Two protons sharing a `MultiChain` electron on a planar cubical torus yield a bound Morse well in the symmetric `sigma_g` orbital and monotonic repulsion with a midpoint node in `sigma_u*`; the entry point couples two 3D Skyrmion protons to a relativistic electron.
- [Molecular orbitals](standard_model/molecular_orbitals/) — A relativistic `MultiChain` electron on the cells of a planar cubical torus binds to two nuclei in bonding and antibonding orbitals. The half turn about the middle of the bond sorts them into gerade and ungerade, the mirror across the bond into σ and π, and each orbital steps by the staggered leapfrog through its phase in the charge plane `sa`. The entry points compute the orbitals on a three-dimensional torus, solved in the sixteen blocks of its mirrors and the electron's parity and named `1s sigma_g`, `2p pi_u` and so on by the angular momentum about the bond.
- [Electroweak symmetry breaking](standard_model/electroweak_higgs/) — A Higgs vector in four internal directions settles at a fixed length, leaving one massless photon and lifting the massive `W`, `Z`, and radial Higgs bosons with custodial ratio one. Five notebooks follow the mass spectrum, the Higgs line ripples with and without gauge forces, mirror-asymmetric weak flavour conversion across a `W` barrier, neutral-current `Z` drifts across a generation, and massive neutrinos with a sterile right-handed share `(1 - v) / 2`.
- [Colour charge](standard_model/colour_charge/) — Three colours, each with its phase, span six dimensions; the rotations that leave three quarks of different colours unchanged turn in eight planes, the gluons. Three notebooks compute those eight planes, the charges that quarks, antiquarks and gluons carry on the two planes that turn no colour into another, and which combinations of colour attract.
- [Live 3D QCD dynamics](standard_model/qcd_dynamics/) — Fixing a baryon volume inside six internal colour-phase directions `r+ g+ b+ u+ v+ w+` isolates the eight gluon planes for three-dimensional symplectic Yang–Mills gluon collisions (`[rg, gb] -> rb` against a linear Maxwell control) and coupled three-colour quark scattering conserving discrete non-abelian Gauss's law. A third notebook runs three quarks through a gluon pulse twice, the second time after a different turn of colour at every site; the quarks' colours differ while their singlet density stays unchanged.
- [A lepton as a fourth colour](standard_model/fourth_colour/) — With a lepton beside the three colours, the rotations that leave four fermions unchanged turn in fifteen planes, comprising the eight gluons, six that turn a quark into a lepton, and one that reads baryon number less lepton number. A second notebook follows that one plane to the charges of a generation, reading a third on each quark against minus one on the lepton, the electric charges, and the sums in which quarks and leptons cancel.
- [A generation of fermions in a magnetic spectrometer](standard_model/spectrometer/) — One generation of sixteen fermions and their antiparticles arises from a fourteen-dimensional algebra with their electric, weak and colour charges. A second notebook sends an up quark, a neutrino, a down quark and an electron through a uniform magnetic field, where they curve in proportion to their charges, a weak barrier turns a left-handed down quark into an up quark, and a gluon barrier turns a red quark green.
- [A toy universe](standard_model/toy_universe/) — An atom and every force acting on it evolve as fields on one simplicial three-sphere, accompanied by a live WebGPU page. One notebook sends a `W` packet that turns the bound electron into an escaping neutrino, and a second notebook evolves a quark through its colours under a live gluon field beside an unaffected electron.
- [A wall where the mass changes sign](standard_model/domain_wall/) — On a cubical torus whose mass changes sign across two walls, each wall binds one chiral half of a `MultiChain` fermion, which runs along it at the speed of light. A second notebook finds the bound fermion's mass falling by the same factor for every step between the walls, across the masses of the charged leptons. The entry point computes the two handednesses on a triangulated strip with a weak field on one wall.
- [Three generations from flux through a torus](standard_model/three_generations/) — Each quantum of magnetic flux through an internal cubical torus gives one light chiral `MultiChain` fermion below the Landau gap. Two notebooks compute the three light levels and the masses and mixing between generations from the overlaps of their modes.

## Electromagnetism

- [Yee scheme](electromagnetism/yee/) — A `MultiChain` electromagnetic field on a cubical torus steps its electric edges and magnetic faces in turn, and encloses no charge at any step.

- [Constitutive maps](electromagnetism/constitutive/) — A material response maps electromagnetic fields to their excitations in spacetime algebra.
- [Moving charges](electromagnetism/moving_charge/) — Derivatives of a moving charge's potential determine its electromagnetic field.
- [Fresnel wave surfaces](electromagnetism/fresnel/) — A crystal's constitutive map determines the directions and speeds of light propagation.
- [Induced dipoles](electromagnetism/induced_dipoles/) — Atoms polarize in response to an applied field and to one another's dipoles.
- [Induced surface charge](electromagnetism/induced_charge/) — Finite conductivity moves charge towards the surfaces of oppositely charged conductors; each keeps its initial total as the applied field turns.
- [Electrostriction](electromagnetism/electrostriction/) — An elastic lattice deforms while its induced dipoles reach electrical and mechanical equilibrium.
- [Eddy-current braking](electromagnetism/eddy_brake/) — Directional conductivity determines currents and braking torque in a rotating disc.
- [Magnetic materials](electromagnetism/magnetic_materials/) — A permanent magnet, soft iron and a conductor share one field; a coil pulse changes the induced magnetization and drives eddy currents.
- [The Meissner effect](electromagnetism/superconductor/) — A superconductor's canonical momentum is the spacetime gradient of one phase, so its exterior derivative vanishes: London's two equations in one, which expel a field from a rod cooled in it where a perfect conductor freezes the field in, and integrate around a ring to whole flux quanta.
- [Fluxons in a Josephson junction](electromagnetism/josephson/) — The phase difference as a direction in a plane joined to the junction's spacetime: one wedge is the tunnelling torque and the field's tension, a boost makes a moving fluxon from a resting one, and lines of flux contract as Lorentz says, collapse as rings and reflect from the junction's edge as antifluxons.
- [Second-harmonic generation](electromagnetism/second_harmonic/) — A crystal's quadratic field response generates light at twice the driving frequency.
- [Magnetic bottle](electromagnetism/magnetic_bottle/) — Charged particles spiral, bounce or escape in the field between two coils.
- [Magnetic flux advection](electromagnetism/lie_advection/) — Swept edge patches and Cartan's decomposition transport magnetic circulation and conserve total flux across a swirling conductor.
- [Force-free Beltrami fields](electromagnetism/beltrami_fields/) — Tetrahedral Whitney forms carry magnetic energy and helicity; selective modal decay at fixed helicity reveals a force-free state inside a torus.
- [A dynamo in a planet's core](electromagnetism/dynamo/dynamo.ipynb) — A stirred fluid shell in a conducting ball grows a seed field until the field's force on the current, the adjugate of the motional map, brakes the flow; flow and field then trade energy back and forth.
- [Twisted symplectic orbits](electromagnetism/vlasov/twisted_orbits.ipynb) — Joining planar spacetime with two degenerate momentum directions adds the magnetic field directly to the canonical symplectic bivector, driving charged-particle cyclotron drift while conserving twisted loop area across a magnetic gradient.
- [Electrostatic two-stream instability](electromagnetism/vlasov/two_stream.ipynb) — In the unmagnetized limit of the joined spacetime-momentum algebra, two counter-streaming electron beams roll into cat's-eye phase-space vortices and coalesce under self-consistent Gauss's law.
- [Magnetized diocotron vortices](electromagnetism/vlasov/diocotron.ipynb) — In the strong-field limit of the same twisted symplectic bivector, a hollow electron ring inside a circular conducting trap breaks into orbiting plasma vortices that merge and filament.

## Optics

- [Thin lenses](optics/thin_lens/) — Maps on rays compose into optical trains and determine their imaging properties.
- [Lens camera](optics/lens_camera/) — A lens train carries aperture cones to image cones to produce zoom and depth of field.
- [Optical coatings](optics/coating/) — Constitutive maps determine coupled polarization propagation through layered materials.
- [Photoelasticity](optics/photoelasticity/) — Polarized light reveals the stress around a circular hole in a loaded plate as fringes of colour in white light; the scenarios add a squeezed disk and a box of beads pressed by a lid, its force chains lit bead by bead.
- [Crystal diffraction](optics/crystal_diffraction/) — Deformation carries atoms and diffraction peaks through paired maps that preserve phase.
- [Black polarization sandwiches](optics/black_sandwich/) — A wave plate between crossed polarizers produces a nonzero optical map whose square vanishes.
- [Rainbow](optics/rainbow/) — Refraction and internal reflection in a raindrop concentrate sunlight into rainbow angles.
- [Specular caustics](optics/specular_caustics/) — Refraction through a rippled surface concentrates light on a flat receiver.

## Thermodynamics

- [Crystal heat conduction on a cubical grid](thermodynamics/lattice_conduction/) — A crystal conductivity turned against a cubical grid is pulled back through the temperature's slope read at each cell's corners.
- [Constrained heat capacity](thermodynamics/state_space/) — Constraints on a gas's state determine how much its temperature rises under heating.
- [Carnot cycle](thermodynamics/heat_cycles/) — A gas exchanges heat and work around a cycle between hot and cold reservoirs.
- [Legendre transformation](thermodynamics/contact_geometry/) — Contact geometry changes the controlled variable from entropy to temperature while preserving equilibrium relations.
- [Entropy production](thermodynamics/entropy_production/) — A mobility map transfers heat between two bodies while increasing their total entropy.
- [Damping as heating](thermodynamics/generic/) — Reversible motion and friction exchange mechanical and thermal energy in one GENERIC system.
- [Critical fluctuations](thermodynamics/ruppeiner/) — A fluid's thermodynamic metric and its curvature describe fluctuations near the critical point.
- [Air conditioning](thermodynamics/property_charts/) — Cooling, condensation and reheating trace a path across the psychrometric chart.
- [Boiling](thermodynamics/phase_change/) — A common-tangent construction determines coexisting phases and boiling at fixed pressure.
- [Snowflake](thermodynamics/snowflake/) — A phase field with a six-fold surface energy grows a seed of ice in undercooled water into a six-armed dendrite.
- [Cellular flame](thermodynamics/flame/) — Flames spreading from sparks through a lean mixture merge and break into cells where the fuel spreads faster than the heat.
- [Rubber band heat engine](thermodynamics/rubber_band/) — A rubber band warmed by a lamp pulls harder and lifts a weight, its pull and the heat its motion moves read off one pairing.
- [Thermocouple](thermodynamics/thermocouple/) — Heat at the junction of two metals gives a voltage and a current through it cools it, both read off one response, `advection(mobility(advection.adjugate()))`, and tied over the whole hairpin because its conductance, `gradient.adjugate()(response(gradient))`, is its own adjugate.
- [Adiabatic demagnetization](thermodynamics/paramagnetic_salt/) — The rubber band's magnetic twin: a paramagnetic salt's energy is its lattice's heat alone, so the field it holds its magnetization against comes from its entropy, and a crystal of it taken around the magnetic refrigerator's cycle cools from a kelvin to millikelvins, warmth and cold running in fronts from the end in contact.
- [Galvanomagnetic and thermomagnetic effects](thermodynamics/magnetotransport/) — Electrons and holes drift through a conductor in a magnetic field each turned by its own rotor, the inverse of one less the mobility times the field: one sum of turned drifts, read for charge and for entropy, gives a Hall voltage that vanishes at compensation exactly where the Nernst voltage peaks, along a bar and around a Corbino ring, as the balance of the carriers runs from electrons only to holes only; with no field, spin-up and spin-down electrons turned opposite ways by their spins' scattering give a magnetized conductor's anomalous Hall voltage and an unmagnetized one's spin Hall effect.
- [Semiconductor devices](thermodynamics/semiconductor_devices/) — Electrons and holes drift and diffuse under one drive, on a mesh of simplices of any dimension: a p–n junction forms, follows Shockley's diode law under a bias and runs recombination backward under light as a solar cell; a MOSFET's gate gathers a channel whose current saturates as it pinches off near the drain; and a solar cell's holes rise to its junction and run along its thin top layer to the nearest finger, its power peaking at the fingers' spacing that balances their shade against the top layer's resistance.

## Symmetry

- [Material symmetry](mechanics/symmetry/) — Averaging over symmetry groups restricts heat conduction, crystal elasticity and optical activity.

## Orientation

- [A circle constructed twice](orientation/conformal_circle/) — Ordered points and intersecting surfaces give a conformal circle distinct orientations under reflection.
- [Mechanical work in a mirror](orientation/mechanical_work/) — A crank's load and motion pair to the same work in a reflected experiment.
- [Energy in a mirror](orientation/mirror_energy/) — Reflected motion and mass distributions retain the same positive kinetic energy.
- [A spinning wheel in the plane and in space](orientation/spinning_wheel/) — A wheel's angular momentum, kinetic energy, torque and power come from the same expressions in two and three dimensions, and for its mirror image.
- [Surface normals](orientation/normals/) — Chosen sides and vertex winding determine different behaviours of normals under reflection.
- [Optical rotation](orientation/optical_rotation/) — Round trips distinguish polarization rotation by an optically active medium from rotation by a magnetic field.
- [Wu experiment](orientation/wu_experiment/) — Electron emission from polarized cobalt-60 distinguishes an experiment from its mirror image.

## Mathematics

- [Hopf fibration](math/hopf/) — Spinors with the same spin direction form linked circles on the three-sphere.
- [Spin groups](math/spin_groups/) — Rotors of every signature up to six dimensions are compared inside one algebra.
- [Invariant decomposition](math/invariant_decomposition/) — A six-dimensional rotation separates into three commuting plane rotations.
- [Klein quadric](math/klein_quadric/) — The quadric of lines determines the two lines meeting four given lines in space.
- [Pascal's theorem](math/pascal/) — Five points determine a quadric whose inscribed hexagons exhibit Pascal's collinearity.
- [Poncelet's porism](math/poncelet/) — Tangent steps between two quadrics close into polygons independently of their starting point.
- [Reflections](math/reflections/) — Composed mirrors generate kaleidoscopes, polyhedra and tilings in three signatures.
- [Fractals](math/fractals/) — Iteration in even subalgebras produces escape-time fractal images.
- [Octonions](math/octonions/) — An eight-component product gives a concrete construction of its exceptional symmetry group G2.
- [Extensor representations](math/extensor_representations/) — Blade charts realize faithful Clifford actions on their smallest real state spaces.
- [Doubled algebra](math/doubled_algebra/) — Products in Cl(2,2) represent wedge, contraction and every linear map on planar multivectors.
- [E8 reflections](math/e8/) — Coxeter orbits generated by eight mirrors produce all 240 roots of E8.
- [The E series](math/e_series/) — Nested sets of mirrors generate the roots and rotation planes of E6, E7 and E8.
- [Eight-conic theorem](math/eight_conics/) — Compatible contacts between seven quadrics determine an eighth quadric in three equivalent ways.
- [Octonionic rolling](math/g2_rolling/) — Split-octonion multiplication plans a ball's rolling motion over a sphere three times its radius.
- [Isospectral drums](math/isospectral_drums/) — Sparse maps transplant vibration modes between differently shaped drums with the same frequencies.
- [Penrose tilings](math/penrose/) — A plane cutting a five-dimensional integer lattice produces a nonperiodic rhombus tiling.
- [Spherical synchronization](math/spherical_synchronization/) — Interacting directions on a sphere evolve through one common Möbius transformation.
- [Spin(8) triality](math/triality/) — Octonion multiplication links three rotations whose common subgroup is G2.

## Benchmarks

- [Motor map timings](../benchmarks/motor_map.py) — Benchmarks compare ways of applying motor sandwiches and their compiled maps.

Run an example from the repository root with `python -m examples.<topic>.<name>.scenarios`.

Notebooks sit next to their examples. Open one in Jupyter from inside the repository, or use the Open in Colab badge at its top. `python -m tools.notebooks` runs them as many at once as the machine's pool for heavy runs admits (`tools/pool.py`), all of them or those whose paths hold a string, that use a module (`--touching numga.topology`) or that a change touched (`--changed main`); `--list` shows the selection without running it.
