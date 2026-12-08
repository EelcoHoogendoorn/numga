# Geometric linear algebra

This document examines linear algebra operating directly on the typed elements and maps of an oriented geometric algebra with [extensors](multiple_lenses.md). Traditional linear algebra narrows its focus to grade-one vectors and inner products between them, reducing geometric relations early to untyped coordinate matrices. In geometric algebra, linear maps can be constructed from any product of the algebra across grades, orientations and coupled [site axes](fields.md). Those maps still execute as coordinate contractions and numerical factorizations underneath. When solver and decomposition primitives accept them without premature reduction to untyped matrices, the boundary between geometry and linear algebra dissolves.

Linear solving, least squares, spectral decompositions, singular values and traces then preserve geometric invariants and distinguish operations that look identical on raw matrices. Explicit metrics replace hidden coordinate dot products, degenerate projective spaces and rotation manifolds remain intact inside spectral problems, and higher-arity equations and coupled block systems solve without flattening into index tables or Kronecker products.

## The boundary between geometry and linear algebra

Scientific and engineering pipelines routinely divide a problem into two separate languages. Geometry describes points, planes, rotations, rigid motions, quadrics and physical constraints, while linear algebra solves equations, minimizes quadratic costs, eliminates blocks and extracts spectra. Because standard matrix libraries accept only untyped arrays of real numbers, every model crosses a boundary between the two worlds. Geometric objects are unpacked into flat coordinate columns, handed to solvers that know nothing about grades, units or reflections, and reassembled afterwards into points, rotations or physical fields.

Crossing that boundary carries a cost. An untyped matrix solver treats every square array of numbers alike, so it happily computes eigenvalues of a map whose output does not belong to its input space, adds squared forces to squared torques in a coordinate dot product, drifts away from proper rotations into reflections, or spends iterative steps scaling homogeneous coordinates that carry no physical degree of freedom. Practitioners then repair those artifacts outside the solver with determinant sign checks, hand-derived Jacobians, manual unit scaling and Kronecker-product vectorizations.

With [extensors](multiple_lenses.md), linear and multilinear maps already live inside the geometric algebra, and [field maps](fields.md) extend those same maps across coupled collections of sites. In a chosen basis, any linear extensor can still be flattened into a matrix product. For a fixed vector `w`, applying the wedge map `w ^ Vector` to a vector executes underneath as a linear contraction over coordinates, and the underlying numerical routines still factorize, solve and diagonalize arrays of real numbers. Keeping expressions in typed extensor form avoids reducing them prematurely to untyped matrices, so every input, output, pairing and coupling carries its subspace, orientation and site axis straight into the linear-algebra primitive and back out in its result.

## Linear-algebra operations on typed maps

When linear-algebra operations know the algebraic types of their operands, a small set of mathematical primitives covers linear maps, bilinear scalar pairings, higher-arity constructions and coupled fields while ruling out calls that have no geometric meaning.

### Linear systems and map equations

Applying a linear map `A` to an input `x` produces an output `A(x)`, and solving `A(x) == rhs` finds the input `x` mapped to `rhs`. Typing checks the geometry before any factorization runs. The right-hand side must lie in `A`'s output subspace and share its [intrinsic or extrinsic orientation](orientation.md), and the solution returns directly in `A`'s input subspace and orientation.

Solving applies equally when the right-hand side `B` is itself a linear or multilinear map. Solving `A(Y) == B` preserves the domain of `B` on the solution `Y`, so `A.solve(A(Y)) == Y` holds for maps just as for elements. The inverse of an invertible map is then the solution against the identity map of its output space, and solving one map against another directly yields a typed map between their spaces. In a [Kalman filter](../examples/estimation/kalman/kalman.ipynb) example, for instance, a pose covariance `sigma` is a [duality map](complementarity.md) from readout lines to motion twists, and the Kalman gain is one ratio of covariance maps:

```python
gain = sigma((sigma + measurement_noise).solve(Twist))   # [] Bivector+ <- Bivector+
```

The same rule governs bilinear scalar maps. A bilinear map `F` taking two arguments to a scalar evaluates partially on its first argument into a linear readout `F(x)` on the second. Solving `F(x, y) == g(y)` across all test inputs `y` inverts that partial evaluation (`F.solve(F(x)) == x`) while preserving any additional arguments carried by `g`. That single operation computes a Newton step from a quadratic curvature and gradient, computes a feedback gain map in optimal control, constructs the [adjugate](adjugate.md) by solving one regressive pairing against another, and computes Schur elimination maps across coupled blocks.

In matrix notation, `A.solve(B)` computes $A^{-1} B$ for a matrix $B$ of right-hand sides, while the matrix representation leaves the spaces and orientations of the columns of $B$ implicit in array dimensions.

### Endomorphisms, bilinear maps and singular values

On raw square matrices, determinants and eigenvalues accept any $n \times n$ array. Typing separates three geometrically distinct spectral problems that matrix syntax lumps together.

An eigenvalue equation `A(v) == s * v` compares a map's output directly with its input, which is meaningful only when `A` is an endomorphism mapping a space back into itself. On an endomorphism, determinant and eigendecomposition stay invariant under basis reordering or sign flips on that space. On a cross-space map, such as a rigid-body inertia mapping motion twists (`Bivector+`) to momenta (`Antibivector-`), eigenvalues and determinants have no geometric meaning, because a twist cannot equal a scalar multiple of a momentum.

Symmetric bilinear scalar maps, such as an elastic stiffness energy or a kinetic energy, take two identical arguments to a scalar and likewise carry no standalone eigenvalues. Their spectra and determinants are defined only relative to a second bilinear map on the same space, through the generalized eigenproblem `energy(v) == s * metric(v)`. On an indefinite space such as spacetime, the metric itself is not positive-definite, so real symmetric diagonalization does not apply even though general eigenvalues and relative determinants remain defined. In a [normal modes](../examples/mechanics/modes/modes.ipynb) example, pairing a body's stiffness and inertia maps with a second motion twist produces two symmetric bilinear energy maps whose generalized eigensolve yields squared frequencies and typed mode twists directly:

```python
potential_energy = Twist & stiffness                     # [] Scalar+ <- (Bivector+, Bivector+)
kinetic_energy = Twist & inertia                         # [] Scalar+ <- (Bivector+, Bivector+)
values, modes = potential_energy.eigh(kinetic_energy)    # [3] Scalar+, [3] Bivector+
```

Singular value decomposition fills the complementary role for linear maps between unrelated spaces of any grade or dimension, returning typed output and input multivectors `(u_i, v_i)` and scalar factors `s_i` satisfying `A(v_i) == s_i * u_i`. In a [constitutive media](../examples/electromagnetism/constitutive/constitutive.ipynb) example, Maxwell's source-free equations in an anisotropic or moving medium assemble into one linear map from spacetime field bivectors (`Bivector+`) to odd spacetime multivectors (`Odd+`):

```python
wave = (wavevectors ^ Field) + (wavevectors ^ media).dual()   # [...] Odd+ <- Bivector+
_, singular_values, fields = wave.svd()                       # [..., 6] Scalar+, [..., 6] Bivector+
```

Propagating wave speeds appear where the smallest singular value vanishes, and the corresponding transverse electromagnetic polarizations arrive directly as typed spacetime bivectors in `fields[..., -1]`.

In matrix notation, these distinctions correspond to separating the standard eigenproblem $Av = \lambda v$ on an endomorphism, the generalized pencil $Kv = \lambda Mv$ on symmetric bilinear forms, and the singular value decomposition $A = U \Sigma V^{\mathsf H}$ on rectangular maps, with the matrix rows of $V^{\mathsf H}$ unpacked manually back into input vectors.

### Traces and metric contractions

Summing the diagonal entries of a raw square matrix conflates two distinct geometric operations that separate cleanly once types record orientations and metrics.

The metric-free trace pairs two complementary spaces through [the regressive product](regressive_product.md), or pairs an endomorphism's output directly against its own input to form a basis-independent scalar. Because no metric enters, this trace works identically in Euclidean space, spacetime and degenerate projective space. In a [coframe gravitational waves](../examples/relativity/gravitational_waves/coframe_waves.ipynb) example, the Levi-Civita spin connection follows in one algebraic contraction tracing complementary spacetime planes against spacetime steps without introducing a coordinate basis or reciprocal frame:

```python
# Trace the complementary spacetime-plane and spacetime-step arguments via the regressive product.
connection = 0.5 * (lowered_field + (SpacetimePlane ^ (lowered_field & SpacetimeStep)).trace(1, 2))  # [...] Bivector+ <- Antivector-
```

By contrast, metric contraction pairs two arguments of the same space through its inner product, summing `operator(e_k, e^k)` over basis blades and their metric reciprocals. Metric contraction exists only on nondegenerate spaces with no null blades, so separating it from the metric-free trace keeps every metric dependency visible in the expression itself.

Every linear-algebra operation above extends unchanged to [field maps](fields.md). When an operator couples a discrete set of sites, solving, least squares, determinants, traces, eigendecompositions and singular values treat site and blade structure together as one typed operator and return coupled fields in their proper spaces.

## Explicit metrics and dual spaces

Untyped linear algebra relies on an invisible Euclidean coordinate inner product at almost every turn. Minimizing $\|Ax - b\|_2$, choosing the minimum-norm solution $\|x\|_2$ of an underdetermined system, discarding small singular values below a relative threshold, and computing step lengths via $r^{\mathsf T} r$ in conjugate gradients all assume that squaring and summing raw coordinates produces a meaningful scalar.

On mixed geometric spaces, that assumption fails immediately. A rigid-body motion twist combines angular velocities in radians per second with linear velocities in metres per second; a spatial force combines torques with forces. Taking a coordinate sum of squares mixes incompatible physical units and changes its answer whenever the coordinate origin moves.

Dissolving the boundary between geometry and linear algebra replaces those hidden coordinate norms with explicit physical metrics and dual pairings. For an underdetermined or gauge-singular linear system, an unweighted least-squares solve applies where components share one homogeneous unit, as when minimizing pure spatial displacements (`Direction-`) during surface simplification in a [quadric error metrics](../examples/surfaces/qem/qem.ipynb) example. When the unknown spans a mixed space with a gauge nullspace, least squares pairs the symmetric curvature with an explicit positive-definite physical metric on the solution space, selecting the solution of minimum physical energy and truncating singular modes by generalized eigenvalues so both gauge projection and regularization stay independent of units and basis choice. In an [epipolar geometry](../examples/estimation/epipolar/epipolar.ipynb) example, two cameras have an unobservable baseline-scale mode; measuring camera twists against the second camera's rigid-body kinetic energy isolates that zero-curvature direction cleanly:

```python
step_metric = kinetic_energy(motor << Twist, motor << Twist)   # [] Scalar+ <- (Bivector+, Bivector+)
step_twist = curvature.lstsq(descent, step_metric)             # [] Bivector+
```

The same discipline governs iterative linear solvers across dual spaces. In a [pose-graph odometry](../examples/estimation/odometry/odometry.ipynb) example, pose corrections are extrinsic twists (`Bivector+`), objective gradients and residuals are intrinsic forques (`Antibivector-`), and the coupled normal-equation operator maps twists to forques. Standard unpreconditioned conjugate gradients forms the squared residual norm $r^{\mathsf T} r$, which is geometrically ill-typed here because two intrinsic forques have no scalar pairing without a metric. Supplying a block-diagonal duality map `preconditioner` (`Antibivector- <- Bivector+`) turns preconditioning from an optional numerical speedup into the duality map that makes conjugate gradients well-typed, converting each forque residual back into a twist direction so every scalar product in the loop is a metric-free mechanical energy pairing:

```python
direction = preconditioner.solve(residual)                      # [V] Bivector+
residual_energy = (direction & residual).sum(axis=-1)           # [] Scalar+
direction_forques = information_product(poses, direction, ...)  # [V] Antibivector-
step = residual_energy / (direction & direction_forques).sum(axis=-1)
```

Every inner product in the iteration pairs a twist with a forque through the regressive product, requiring no coordinate dot product and keeping angles and lengths separated by their types. In optimal control, a [rocket landing](../examples/estimation/rocket_lander/hover_slam.ipynb) example applies the same principle to non-convex curvature regularization, diagonalizing control curvature against a positive-definite physical control metric so damping shifts eigenvalues in physical control units before solving for the step.

In matrix notation, metric least squares corresponds to the weighted pseudoinverse $x = L^{-\mathsf T}(L^{-1} H L^{-\mathsf T})^{+} L^{-1} g$ for a Cholesky factor $M = L L^{\mathsf T}$, and preconditioned conjugate gradients computes $z_k = M^{-1} r_k$ and $r_k^{\mathsf T} z_k$, where the matrix spelling hides that $r_k$ and $z_k$ belong to dual spaces.

## Degeneracy, homogeneity and manifolds

Geometric models regularly involve degenerate metrics whose ideal blades square to zero, homogeneous elements whose scalar multiples represent the same object, and rotation groups that form curved manifolds. When linear-algebra operations act directly on geometric subspaces, these three properties are handled inside the algebra.

Degenerate metrics arise directly in plane-based projective geometry (`w0 x+ y+ z+`), where ideal translation planes have zero metric weight, making the canonical metric on motors positive-semidefinite. Solving a quadratic cost on motors against that degenerate metric eliminates the zero-weight translation subspace by a Schur complement that makes the cost stationary along every translation for each rotational mode. In a [point-cloud registration](../examples/geometry/registration/registration.ipynb) example, aligning source points onto target points through the linear motor residual `target * Motor - Motor * source` builds one quadratic cost over `Rotor+`, and a single eigensolve recovers both the optimal rotation and the optimal translation together without subtracting centroids or choosing an origin:

```python
residual = target * Motor - Motor * source                        # [...] Antivector- <- Rotor+
misfit = (residual.scalar_norm_squared()
          + residual.dual().scalar_norm_squared()).sum(axis=0)    # [] Scalar+ <- (Rotor+, Rotor+)
values, motors = misfit.eigh()                                    # [4] Scalar+, [4] Rotor+
```

Running spectral decompositions directly on rotor subspaces also keeps solutions on the rotation manifold. In an [as-rigid-as-possible surface deformation](../examples/surfaces/arap/arap.ipynb) example, each vertex maximizes weighted edge alignment as a symmetric quadratic cost on Euclidean rotors (`Rotor+`). Because every unit eigenvector in `Rotor+` is a proper rotation, diagonalizing that alignment cost returns proper rotations directly without the singular-value determinant check required by matrix Kabsch–Umeyama alignment. In a [rigid bodies on the sphere](../examples/quadrics/elliptic_physics/s2_physics.ipynb) example, collision detection between moving ellipsoids similarly reduces to a generalized eigensolve on the pencil of two quadric polarities, staying inside the quadric representation end to end.

Homogeneous elements draw a clean line between linear solving and nonlinear stepping. In projective space, a scalar multiple of a point or a motor represents the same geometric object, so solving linearly for a homogeneous element requires fixing its scale once. In a [multiview reconstruction](../examples/estimation/multiview/multiview_reconstruction.ipynb) example, each camera pulls a pixel's uncertainty disc back through `camera.adjugate()` into a sight cone `Vector+ <- Antivector-`, and summing cones across views builds a fused landmark quadric whose polar plane vanishes at the landmark centre. Adding one dyad on the plane at infinity `w` fixes the homogeneous weight so a single linear solve triangulates every landmark in closed form:

```python
centres = (splats + w * (w & Point)).solve(w).normalized()   # [...] Antivector-
```

During iterative nonlinear refinement, however, stepping an object in its full homogeneous coordinates allows the update to drift along the redundant scale direction. In a coupled camera-and-landmark step, permitting landmark updates to carry non-zero weight lets point scale absorb the entire camera motion, collapsing the reduced camera system to zero. Updating each homogeneous object strictly in its non-homogeneous tangent space avoids that redundancy by type. Landmarks step by weightless directions (`Direction-`), while camera poses step by extrinsic twists (`Bivector+`) mapped back onto the motor manifold through the bivector exponential.

In matrix notation, separating linear weight pinning from tangent updates corresponds to imposing a linear normalization constraint $e_4^{\mathsf T} x = 1$ in triangulation while parameterizing iterative bundle adjustment over $\mathbb{R}^3$ displacements and $\mathfrak{se}(3)$ Lie-algebra increments updated by the matrix exponential.

## Structured systems without flattening

Higher-arity extensors and coupled [field maps](fields.md) solve linear equations whose unknowns are themselves maps and coupled block systems directly in their own spaces. When an equation is linear in an unknown map, solving directly over the map's input and output subspaces returns a typed map without manual vectorization. In a [pose diffusion](../examples/estimation/pose_diffusion/station_keeping.ipynb) example, balancing linear pose drift against white-noise gusts writes the Lyapunov operator directly as a trilinear extensor and solves for the stationary covariance duality map in two lines:

```python
lyapunov = dynamics(Twist) * (Twist & Line) + Twist * (dynamics(Twist) & Line)  # [] Bivector+ <- (Bivector+, Bivector+, Antibivector-)
steady = lyapunov.lstsq(-noise)(Line.dual())                                    # [] Bivector+ <- Antibivector-
```

Combining map-valued solves with coupled field maps turns block elimination and Schur complements into direct typed compositions. In the coupled bundle adjustment of a [multiview reconstruction](../examples/estimation/multiview/multiview_reconstruction.ipynb) example, cameras step by twists and landmarks step by directions, and sight cones evaluate curvature directly without squaring measurement weights. Solving each landmark's directional curvature against its cross-curvature with camera twists returns a typed response map (`Antivector- <- Bivector+`), which folds back into a coupled field curvature over all cameras:

```python
camera_motion = -Twist.commutator(local_centres)                                  # [landmarks, cameras] Antivector- <- Bivector+
point_motion = poses << Direction                                                 # [cameras] Antivector- <- Antivector-
response = point_curvature[:, None].solve(cross_curvature)                        # [landmarks, cameras] Antivector- <- Bivector+
compliance = cross_curvature[:, :, None](Twist, response[:, None]).sum(axis=0)    # [cameras, cameras] Scalar+ <- (Bivector+, Bivector+)
```

Promoting the reduced camera curvature to a field map over cameras and solving against the camera gradient yields all camera twists simultaneously. The same typed Schur elimination decouples a humanoid's floating root body from its actuated joints in an [articulated robot dynamics](../examples/mechanics/articulated/articulated.ipynb) example:

```python
reduced = joint_block - coupling(root_block.solve(coupling.adjugate()))   # (Antiscalar- <- Scalar+)[joints <- joints]
```

In that elimination, `root_block` maps the floating root's twist (`Bivector+`) to its forque (`Antibivector-`), `coupling` maps joint speeds to root forques, and `coupling.adjugate()` pulls root twists back to joint torques; eliminating the root leaves the exact coupled joint inertia map with no index bookkeeping.

Once linear-algebra operations preserve geometry, metrics, manifolds and coupled blocks directly, composite algorithms across domains such as estimation, geometry processing, mechanics and control assemble as short algebraic expressions. Geometric Gauss–Newton in multiview reconstruction, preconditioned conjugate gradients in pose-graph odometry, alternating local rotation fits and global solves in surface deformation, Lie-group covariance prediction in Kalman filtering, and backward Riccati feedback recursions in [optimal control](../examples/estimation/riccati/riccati.ipynb) all run without crossing back into untyped coordinate arrays.

In matrix notation, these constructions correspond to Kronecker-vectorized linear matrix equations such as $I \otimes A + A \otimes I$, block Schur complements $D - C A^{-1} B$, extended Kalman covariance transport $F P F^{\mathsf T} + Q$, and matrix Riccati gains $-(R + B^{\mathsf T} P B)^{-1} B^{\mathsf T} P A$, each requiring manual index layouts and Jacobian tables to stay synchronized with the underlying geometry.

## Conclusion

Linear maps extend beyond inner products of grade-one vectors once they are constructed directly from the products of an oriented geometric algebra. Although every finite-dimensional map executes as coordinate contractions and numerical factorizations underneath, avoiding premature reduction to untyped matrices lets grades, intrinsic and extrinsic orientations, explicit metrics, degenerate projective spaces, rotation manifolds, higher arity and coupled site axes stay intact inside the linear-algebra primitives. Composite algorithms in domains such as estimation, geometry processing, mechanics and control then inherit unit safety, dual pairings, symmetry, manifold validity and block structure directly from the algebra without packing and unpacking coordinate matrices.

## Companion documents

- [Extensors through multiple lenses](multiple_lenses.md): multilinear maps built by partial application of geometric-algebra products.
- [Complementarity](complementarity.md): the metric-free regressive pairing and duality maps across geometry, mechanics and estimation.
- [The adjugate](adjugate.md): metric-free map reversal across the regressive pairing contrasted with the metric adjoint and matrix transpose.
- [Fields and field maps](fields.md): coupled site axes, field operators and global adjugates that lift linear-algebra operations across collections.
- [Extensors, linear algebra, tensors and forms](frameworks.md): containment relationships between geometric algebra, linear algebra, tensors and exterior forms.
- [Extensors and common practice](common_practice.md): domain-by-domain comparisons between conventional coordinate formulations and extensor models.
- `numga` reference and tutorials: [unary maps](../docs/extensor_syntax.md#unary-maps), [bilinear and quadratic forms](../docs/extensor_syntax.md#bilinear-and-quadratic-forms), [fields and field maps](../docs/fields.md#dense-field-maps-and-linear-algebra), [conventions](../docs/conventions.md#maps), [solving](../docs/tutorial/extensors/07-solving.md), [eigenvalues and singular values](../docs/tutorial/extensors/11-eigenvalues-and-singular-values.md) and [trace and contraction](../docs/tutorial/extensors/12-trace-and-contraction.md).
