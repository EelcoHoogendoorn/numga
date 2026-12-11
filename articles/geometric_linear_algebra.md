# Geometric linear algebra

This document examines linear algebra operating directly on the typed elements and maps of an oriented geometric algebra with [extensors](multiple_lenses.md). Because coordinate arrays and numerical factorizations sit inside the solver interface, geometry and linear algebra share the same side of the boundary, keeping grades, orientations and coupled [site axes](fields.md) intact through every solve, spectral decomposition and trace.

Typing draws a clear line between what the algebra enforces and what the model must choose. When a matrix operation compares incompatible spaces, the types refuse it and name the missing geometric object. An inertia map refuses standalone eigenvalues until paired with a second energy map for a generalized eigenproblem, summing a diagonal separates into the metric-free trace and metric contraction, and conjugate gradients on dual residuals requires a duality-map preconditioner. Where an operation remains well-typed yet mixes physical units, such as underdetermined least squares over rigid-motion twists, the model supplies an explicit physical step metric to fix what small means. Solving for maps and coupled blocks, degenerate projective metrics and rotation manifolds then stay inside the same typed algebra.

## Maps and their spectra

With [extensors](multiple_lenses.md), linear and multilinear maps live inside the geometric algebra, carrying their input space, output space and [intrinsic or extrinsic orientation](orientation.md) directly into numerical routines. Across spectral decompositions, traces, least squares and iterative solvers, each type refusal names the geometric ingredient the model must supply. Determinants, eigenvalues and singular values then separate cleanly across three classes of maps.

An eigenvalue equation `A(v) == s * v` compares a map's output directly with its input, which is meaningful only when `A` is an endomorphism mapping a space back into itself. On an endomorphism, determinant and eigendecomposition stay invariant under basis reordering or sign flips on that space. On a cross-space map, such as a rigid-body inertia mapping motion twists to momenta, eigenvalues have no geometric meaning because a twist cannot equal a scalar multiple of a momentum. Such a map also lacks a canonical scalar determinant on its own, because its top-grade action maps volume elements of one space to volume elements of the other and yields a scalar ratio only against a second map between the same spaces.

Symmetric bilinear scalar maps, such as an elastic stiffness energy or a kinetic energy, take two identical arguments to a scalar and likewise carry no standalone eigenvalues. Their spectra and determinants are defined only relative to a second bilinear map on the same space, through the generalized eigenproblem `energy(v) == s * metric(v)` ([rigid bodies on the sphere](../examples/quadrics/elliptic_physics/s2_physics.ipynb)). On an indefinite space such as spacetime, the metric itself is not positive-definite, so real symmetric diagonalization does not apply even though general eigenvalues and relative determinants remain defined. In a [normal modes](../examples/mechanics/modes/modes.ipynb) example, pairing a body's stiffness and inertia maps with a second motion twist produces two symmetric bilinear energy maps whose generalized eigensolve yields squared frequencies and typed mode twists directly:

```python
potential_energy = Twist & stiffness                     # [] Scalar+ <- (Bivector+, Bivector+)
kinetic_energy = Twist & inertia                         # [] Scalar+ <- (Bivector+, Bivector+)
values, modes = potential_energy.eigh(kinetic_energy)    # [3] Scalar+, [3] Bivector+
```

Singular value decomposition fills the complementary role for linear maps between unrelated spaces of any grade or dimension, returning typed output and input multivectors `(u_i, v_i)` and scalar factors `s_i` satisfying `A(v_i) == s_i * u_i`. Rank and null space belong to the map alone, whereas nonzero singular values depend on metrics on both spaces. That distinction lets singular value decomposition locate propagating wave speeds and transverse polarizations directly where Maxwell's source-free wave operator drops rank on spacetime bivectors ([Maxwell wave speeds by singular value decomposition](#maxwell-wave-speeds-by-singular-value-decomposition)).

In matrix notation, determinants and eigenvalues accept any $n \times n$ array, whereas typing separates the standard eigenproblem $Av = \lambda v$ on an endomorphism, the generalized pencil $Kv = \lambda Mv$ on symmetric bilinear forms, and the singular value decomposition $A = U \Sigma V^{\mathsf H}$ on rectangular maps, with the matrix rows of $V^{\mathsf H}$ unpacked manually back into input vectors.

## Traces and metric contractions

Reducing a map or bilinear pairing to a scalar separates into a metric-free trace and a metric contraction once orientations and metrics remain explicit.

The metric-free trace pairs an endomorphism's output directly against its matching input, or pairs two complementary inputs through [the regressive product](regressive_product.md), to form a basis-independent scalar. When a map carries only one matching pairing, `.trace()` binds it directly; when several pairings are valid, positional arguments keep each remaining input's type in place and mark the paired input or inputs with `...` ([Extensors and tensors](extensors_and_tensors.md#tensor-products-on-top-of-geometric-algebra)). Because no metric enters, this trace works identically in Euclidean space, spacetime and degenerate projective space. In a [spin groups](../examples/math/spin_groups/spin_groups.ipynb) example, tracing the output bivector of a double commutator against its third input builds the Lie algebra's invariant Killing form without a metric:

```python
killing = Bivector.commutator(Bivector.commutator(Bivector)).trace(Bivector, Bivector, ...)  # [] Scalar+ <- (Bivector+, Bivector+)
```

The same metric-free regressive trace recovers the Levi-Civita spin connection in curved spacetime ([Levi-Civita spin connection by regressive trace](#levi-civita-spin-connection-by-regressive-trace)).

A cross-space map between non-matching spaces refuses `.trace()` because no metric-free diagonal exists between them. In an [elastic stress](../examples/mechanics/stress/stress.ipynb) example, a linear strain maps intrinsic displacements to extrinsic planes, so computing volumetric dilatation requires supplying the Euclidean metric dual `Plane.dual()` explicitly to close the map into an endomorphism:

```python
dilatation = strain(Plane.dual()).trace()                                 # [] Scalar+
```

Similarly, metric contraction pairs two arguments of the same space through its inner product, summing `operator(e_k, e^k)` over basis blades and their metric reciprocals. Metric contraction exists only on nondegenerate spaces where the metric is invertible, refusing degenerate directions such as the null plane `w` of projective space, so separating it from the metric-free trace keeps every metric dependency visible in the expression itself.

In matrix notation, summing the diagonal entries of a square matrix conflates both operations and leaves implicit whether a metric entered the sum.

## Explicit metrics and dual spaces

A least-squares problem requires two measures, one weighing the residual misfit and, whenever the system is underdetermined or gauge-singular, a second weighing the size of the step. Each measure is a symmetric bilinear map that the model supplies. On mixed geometric spaces, where a rigid-body motion twist combines angular velocities in radians per second with linear velocities in metres per second and a spatial force combines torques with forces, squaring raw coordinates adds incompatible units and changes value whenever the coordinate origin moves. Types prevent comparing a momentum with a twist, yet they cannot decide how costly a metre of translation is relative to a radian of rotation. Supplying both measures as explicit physical bilinear maps keeps least squares, singular-mode truncation and iterative solvers independent of units and coordinate origin.

When every component shares one homogeneous unit, an unweighted solve minimizes the residual directly, as in spatial surface simplification ([quadric error metrics](../examples/surfaces/qem/qem.ipynb)), while a geometric residual energy supplies the misfit measure directly in [rigid point-cloud registration](#degeneracy-homogeneity-and-manifolds). When the unknown spans a mixed space with an unobservable gauge direction, passing a positive-definite physical metric on the solution space supplies the second measure, selecting the minimum-energy step and truncating null modes by generalized eigenvalues ([rocket landing](../examples/estimation/rocket_lander/hover_slam.ipynb)). In an [epipolar geometry](../examples/estimation/epipolar/epipolar.ipynb) example, two cameras have an unobservable baseline-scale mode; measuring camera twists against the second camera's rigid-body kinetic energy isolates that zero-curvature direction cleanly:

```python
step_metric = kinetic_energy(motor << Twist, motor << Twist)   # [] Scalar+ <- (Bivector+, Bivector+)
step_twist = curvature.lstsq(descent, step_metric)             # [] Bivector+
```

The same discipline governs iterative linear solvers across dual spaces. In a [pose-graph odometry](../examples/estimation/odometry/odometry.ipynb) example, pose corrections are extrinsic twists, objective gradients and residuals are intrinsic forques, and the coupled normal-equation operator maps twists to forques. Unpreconditioned conjugate gradients squares the residual against itself, which is ill-typed here because two intrinsic forques have no scalar pairing without a metric. Supplying a block-diagonal duality map `preconditioner` from twists to forques turns preconditioning from an optional numerical speedup into the duality map that makes conjugate gradients well-typed. It converts each forque residual back into a twist direction, so every scalar product in the loop is a metric-free mechanical energy pairing:

```python
direction = preconditioner.solve(residual)                      # [V] Bivector+
residual_energy = (direction & residual).sum(axis=-1)           # [] Scalar+
direction_forques = information_product(poses, direction, ...)  # [V] Antibivector-
step = residual_energy / (direction & direction_forques).sum(axis=-1)  # [] Scalar+
```

Every scalar pairing in the iteration combines a twist with a forque through the regressive product, requiring no coordinate dot product and keeping angles and lengths separated by their types.

In matrix notation, unweighted least squares minimizes $\|Ax - b\|_2$ and $\|x\|_2$ in raw coordinates, metric least squares corresponds to the weighted pseudoinverse $x = L^{-\mathsf T}(L^{-1} H L^{-\mathsf T})^{+} L^{-1} g$ for a Cholesky factor $M = L L^{\mathsf T}$, and conjugate gradients replaces the untyped residual norm $r_k^{\mathsf T} r_k$ with $z_k = M^{-1} r_k$ and $r_k^{\mathsf T} z_k$, where the matrix spelling hides that $r_k$ and $z_k$ belong to dual spaces.

## Linear systems, map equations and coupled blocks

Applying a linear map `A` to an input `x` produces an output `A(x)`, and solving `A(x) == rhs` finds the input `x` mapped to `rhs`. Typing checks the geometry before any factorization runs. The right-hand side must lie in `A`'s output subspace and share its orientation, and the solution returns directly in `A`'s input subspace and orientation.

Solving applies equally when the right-hand side `B` is itself a linear or multilinear map. Solving `A(Y) == B` preserves the domain of `B` on the solution `Y`, so `A.solve(A(Y)) == Y` applies to maps just as to elements. The inverse of an invertible map is then the solution against the identity map of its output space, and solving one map against another directly yields a typed map between their spaces. In a [Kalman filter](../examples/estimation/kalman/kalman.ipynb) example, for instance, a pose covariance `sigma` is a [duality map](complementarity.md) from readout lines to motion twists, and the Kalman gain is one ratio of covariance maps:

```python
gain = sigma((sigma + measurement_noise).solve(Twist))   # [] Bivector+ <- Bivector+
```

The same rule governs bilinear scalar maps and higher-arity map equations. A bilinear map `F` taking two arguments to a scalar evaluates partially on its first argument into a linear readout `F(x)` on the second, and solving `F(x, y) == g(y)` across all test inputs `y` inverts that partial evaluation (`F.solve(F(x)) == x`) while preserving any additional arguments carried by `g`. That single operation computes a Newton step from a quadratic curvature and gradient, computes a feedback gain map in [optimal control](../examples/estimation/riccati/riccati.ipynb), constructs the [adjugate](adjugate.md) by solving one regressive pairing against another, and computes Schur elimination maps across coupled blocks. When an equation is linear in an unknown map, solving directly over the map's input and output subspaces returns a typed map without manual vectorization, as when solving a trilinear Lyapunov balance for a stationary pose covariance ([Steady-state pose covariance from a trilinear Lyapunov solve](#steady-state-pose-covariance-from-a-trilinear-lyapunov-solve)).

Every linear-algebra operation in this document extends unchanged to [field maps](fields.md). When an operator couples a discrete set of sites, solving, least squares, determinants, traces, eigendecompositions and singular values treat site and blade structure together as one typed operator and return coupled fields in their proper spaces. Combining map-valued solves with coupled field maps turns block elimination and Schur complements into direct typed compositions. In an [articulated robot dynamics](../examples/mechanics/articulated/articulated.ipynb) example, decoupling a humanoid's floating root body from its actuated joints takes one typed elimination:

```python
reduced = joint_block - coupling(root_block.solve(coupling.adjugate()))   # (Antiscalar- <- Scalar+)[joints <- joints]
```

In that elimination, `root_block` maps the floating root's twist to its forque, `coupling.adjugate()` maps joint speeds to root forques, and `coupling` maps root twists back to joint torques. Reading the expression from inside out eliminates the root and leaves the exact coupled joint inertia map with no index bookkeeping.

In matrix notation, `A.solve(B)` computes $A^{-1} B$ with implicit column spaces, higher-arity map equations flatten into Kronecker-vectorized systems such as $I \otimes A + A \otimes I$, and block elimination becomes a manually sliced Schur complement $D - C A^{-1} B$.

## Degeneracy, homogeneity and manifolds

Geometric models regularly involve degenerate metrics whose ideal blades square to zero, homogeneous elements whose scalar multiples represent the same object, and rotation groups that form curved manifolds. When linear-algebra operations act directly on geometric subspaces, these three properties are handled inside the algebra.

Degenerate metrics arise directly in plane-based projective geometry (`w0 x+ y+ z+`), where ideal translation planes have zero metric weight, making the canonical metric on motors positive-semidefinite. Solving a quadratic cost on motors against that degenerate metric eliminates the zero-weight translation subspace by a Schur complement that makes the cost stationary along every translation for each rotational mode. In a [point-cloud registration](../examples/geometry/registration/registration.ipynb) example, aligning source points onto target points through the linear motor residual `target * Motor - Motor * source` builds the quadratic misfit measure directly over projective motors. A single eigensolve then recovers both the optimal rotation and the optimal translation together without subtracting centroids or choosing an origin:

```python
residual = target * Motor - Motor * source                        # [...] Odd- <- Even+
misfit = (residual.scalar_norm_squared()
          + residual.dual().scalar_norm_squared()).sum(axis=0)    # [] Scalar+ <- (Even+, Even+)
values, motors = misfit.eigh()                                    # [4] Scalar+, [4] Even+
```

In three-dimensional Euclidean space, every unit element of the even rotor subspace is already a proper rotation, so running spectral decompositions directly on that subspace stays on the rotation manifold without separate determinant checks ([Proper rotations on a rotor subspace](#proper-rotations-on-a-rotor-subspace)).

Homogeneous elements draw a clean line between linear solving and nonlinear stepping. In projective space, a scalar multiple of a point or a motor represents the same geometric object, so solving linearly for a homogeneous element requires fixing its scale once. In a [multiview reconstruction](../examples/estimation/multiview/multiview_reconstruction.ipynb) example, each camera pulls a pixel's uncertainty disc back through `camera.adjugate()` into a projective sight cone, and summing cones across views builds a fused landmark quadric whose polar plane vanishes at the landmark centre. Adding one dyad on the plane at infinity `w` fixes the homogeneous weight so a single linear solve triangulates every landmark in closed form:

```python
centres = (splats + w * (w & Point)).solve(w).normalized()   # [...] Antivector-
```

During iterative nonlinear refinement, however, stepping an object in its full homogeneous coordinates allows the update to drift along the redundant scale direction. In a coupled camera-and-landmark step, permitting landmark updates to carry non-zero weight lets point scale absorb the entire camera motion, collapsing the reduced camera system to zero. Updating each homogeneous object strictly in its non-homogeneous tangent space avoids that redundancy by type. Landmarks step by weightless directions, while camera poses step by extrinsic twists mapped back onto the motor manifold through the bivector exponential.

In matrix notation, separating linear weight pinning from tangent updates corresponds to imposing a linear normalization constraint $e_4^{\mathsf T} x = 1$ in triangulation while parameterizing iterative bundle adjustment over $\mathbb{R}^3$ displacements and $\mathfrak{se}(3)$ Lie-algebra increments updated by the matrix exponential.

## Conclusion

Linear maps built from the products of an oriented geometric algebra keep a model's subspaces, orientations and pairings intact across the numerical boundary. Keeping grades, orientations, explicit metrics and coupled site axes inside linear solving, least squares, spectral decompositions and traces turns ill-typed matrix shortcuts into concrete type refusals that name the geometric ingredient missing from the model.

Because those operations act directly on typed maps and coupled fields, geometric modelling and numerical computation share one language. Generalized eigenproblems on energy pairs, metric-weighted least squares, duality-preconditioned conjugate gradients, rotor-based alignment, Kalman filtering and typed Schur complements then assemble from the algebra's own products without packing and unpacking coordinate arrays.

## Appendix: further worked examples

This appendix works out four examples whose setup takes more space than a main-text illustration, showing the same typed linear-algebra primitives across spacetime electromagnetism, coframe general relativity, Euclidean surface deformation and stochastic pose dynamics.

### Maxwell wave speeds by singular value decomposition

In a [constitutive media](../examples/electromagnetism/constitutive/constitutive.ipynb) example, Maxwell's source-free equations for a plane wave with wavevector `wavevectors` in an anisotropic or moving medium assemble into one linear map `wave` from spacetime field bivectors (`Bivector+`) to odd spacetime multivectors (`Odd+`):

```python
wave = (wavevectors ^ Field) + (wavevectors ^ media).dual()   # [...] Odd+ <- Bivector+
_, singular_values, fields = wave.svd()                       # [..., 6] Scalar+, [..., 6] Bivector+
```

Because `wave` maps between two distinct subspaces of spacetime, eigenvalues do not apply. The algebra's own spacetime metric is indefinite, so nonzero singular values depend on the inner products chosen on the two spaces, whereas the kernel of `wave` depends on the map alone. Propagating wave speeds appear where the map drops rank and the smallest singular value vanishes, and the corresponding transverse electromagnetic polarizations arrive directly as typed spacetime bivectors in `fields[..., -1]`.

### Levi-Civita spin connection by regressive trace

In a [coframe gravitational waves](../examples/relativity/gravitational_waves/coframe_waves.ipynb) example, spacetime geometry is modelled by a symmetric coframe map on spacetime steps, whose pullback of the local Lorentzian dual defines the spacetime metric. Applying the exterior derivative to the coframe and lowering its plane argument onto spacetime steps with that metric forms a map `lowered_field` from spacetime steps (`Antivector-`) to spacetime bivectors (`Bivector+`). Contracting complementary spacetime planes against spacetime steps via the metric-free regressive trace recovers the torsion-free Levi-Civita spin connection without choosing a coordinate basis or reciprocal frame:

```python
# Trace the complementary spacetime-plane and spacetime-step arguments via the regressive product.
connection = 0.5 * (lowered_field + (SpacetimePlane ^ (lowered_field & SpacetimeStep)).trace(..., ..., SpacetimeStep))  # [...] Bivector+ <- Antivector-
```

### Proper rotations on a rotor subspace

In an [as-rigid-as-possible surface deformation](../examples/surfaces/arap/arap.ipynb) example, each vertex seeks the rigid rotation that best aligns its rest-shape incident edges with its deformed edges. Sandwiching each rest edge with the rotor space `Rotor` (`Scalar+ + Bivector+`) and pairing it with the deformed edge builds one symmetric quadratic cost on Euclidean rotors at every vertex. In three-dimensional Euclidean space, every unit even multivector is a proper rotor, so diagonalizing that cost on the rotor subspace returns proper rotations directly as eigenvectors, avoiding the reflection branch and determinant sign check required by matrix Kabsch–Umeyama alignment.

### Steady-state pose covariance from a trilinear Lyapunov solve

In a [pose diffusion](../examples/estimation/pose_diffusion/station_keeping.ipynb) example, a vessel maintains position under a linear controller drift `dynamics` (`Bivector+ <- Bivector+`) while random gusts inject covariance at rate `noise` (`Bivector+ <- Antibivector-`). Expanding an unknown covariance duality map on dyads of twists and readout lines turns its drift rate into one trilinear operator `lyapunov` acting on both twist factors and the line argument:

```python
# Expanding the covariance on dyads turns its drift rate into a linear map on both twist factors and the line.
lyapunov = dynamics(Twist) * (Twist & Line) + Twist * (dynamics(Twist) & Line)  # [] Bivector+ <- (Bivector+, Bivector+, Antibivector-)
# Matching the line input against -noise solves for both twist factors; Line.dual() feeds a line in as a twist.
steady = lyapunov.lstsq(-noise)(Line.dual())                                    # [] Bivector+ <- Antibivector-
```

Solving `lyapunov.lstsq(-noise)` matches the readout-line argument against `-noise` and returns a linear map on twists (`Bivector+ <- Bivector+`) without flattening the equation into Kronecker products. Evaluating that map on `Line.dual()` maps each readout line into a twist, returning the stationary covariance duality map directly in its own spaces.

## Companion documents

- [Extensors through multiple lenses](multiple_lenses.md): multilinear maps built by partial application of geometric-algebra products.
- [Complementarity](complementarity.md): the metric-free regressive pairing and duality maps across geometry, mechanics and estimation.
- [The adjugate](adjugate.md): metric-free map reversal across the regressive pairing contrasted with the metric adjoint and matrix transpose.
- [Fields and field maps](fields.md): coupled site axes, field operators and global adjugates that lift linear-algebra operations across collections.
- [Extensors, linear algebra, tensors and forms](frameworks.md): containment relationships between geometric algebra, linear algebra, tensors and exterior forms.
- [Extensors and tensors](extensors_and_tensors.md): finite-dimensional equivalence alongside the software and pedagogical divide between extensors and tensors.
- [Extensors and common practice](common_practice.md): domain-by-domain comparisons between conventional coordinate formulations and extensor models.
- `numga` reference and tutorials: [unary maps](../docs/extensor_syntax.md#unary-maps), [bilinear and quadratic forms](../docs/extensor_syntax.md#bilinear-and-quadratic-forms), [fields and field maps](../docs/fields.md#dense-field-maps-and-linear-algebra), [conventions](../docs/conventions.md#maps), [solving](../docs/tutorial/extensors/07-solving.md), [eigenvalues and singular values](../docs/tutorial/extensors/11-eigenvalues-and-singular-values.md) and [trace and contraction](../docs/tutorial/extensors/12-trace-and-contraction.md).
