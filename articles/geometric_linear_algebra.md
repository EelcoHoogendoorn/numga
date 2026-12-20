# Geometric linear algebra

Applying the extensor perspective to the products of geometric algebra gives rise to a rich family of linear maps across grades and orientations [[chapter](multiple_lenses.md)]. Because these maps are constructed directly from geometric products, linear problems involving them can be formulated inside geometric algebra and mapped onto established methods of numerical linear algebra.

Working inside geometric algebra leaves coordinate layouts and matrix factorizations inside the solver while preserving distinctions that identical array shapes conceal. Linear solves, spectral decompositions and optimization steps then return geometric elements or linear maps directly, separating properties of a map from the metrics imposed to measure its inputs or outputs.

## Geometric construction and numerical evaluation

The products of geometric algebra are bilinear, meaning each is linear in its left operand and linear in its right operand separately. Binding one operand to a fixed geometric element while naming the multivector space of the other constructs a linear map directly from that product [[chapter](multiple_lenses.md#1-the-computer-science-lens)].

This construction generates linear maps between arbitrary grades and orientations without leaving the algebra. In projective geometry, for instance, taking the commutator of `Bivector`, the space of rigid-motion rates, with a fixed `point` constructs the linear map sending each rate to the point's velocity. Pairing a fixed `plane` with `Antivector`, the space of weighted points, constructs the linear readout evaluating that plane equation at any point [[chapter](regressive_product.md#a-plane-evaluated-at-a-point)].

```python
velocity_map = Bivector.commutator(point)  # [] Antivector- <- Bivector+
plane_readout = plane & Antivector         # [] Scalar+ <- Antivector-
```

Because these maps remain elements of the same algebra, they enter further products, compositions and sums before any input is supplied. For instance, summing point-mass momentum maps builds a rigid body's inertia, pulling a sensor conic back through a camera builds a sight cone [[chapter](adjugate.md)], and wedging material maps with wavevectors builds a wave operator.

That same two-step construction explains how linear problems in geometric algebra connect to established numerical linear algebra. Once a basis is chosen for each multivector space, a fixed three-index multiplication table $C^i{}_{jk}$ records how every pair of input basis blades combines into output basis blades. Writing the product in Einstein summation convention makes the map construction explicit:

$$c^i = \left(C^i{}_{jk}\, a^j\right) b^k.$$

Here each repeated index, $j$ and $k$, is summed over its basis range. Grouping the multiplication table with the left operand $a^j$ inside the parentheses sums over $j$ first, leaving a two-index array $M^i{}_k = C^i{}_{jk}\, a^j$. That two-index array is the coefficient matrix of the linear map constructed by partial application, and contracting it with the right operand $b^k$ evaluates the map by an ordinary matrix-vector product.

The three-dimensional cross product provides a familiar example of this grouping. With the Levi-Civita permutation array $\varepsilon_{ijk}$ holding the signs of the basis cross products, the cross product of two vectors $\mathbf{a}$ and $\mathbf{b}$ reads

$$(\mathbf{a} \times \mathbf{b})_i = \left(\varepsilon_{ijk}\, a_j\right) b_k.$$

Summing over the repeated index $j$ inside the parentheses converts the vector $\mathbf{a}$ into a skew-symmetric matrix acting linearly on $\mathbf{b}$, and summing over $k$ multiplies that matrix by $\mathbf{b}$. Partial application in geometric algebra generalizes that two-step contraction to every product, grade and orientation in the algebra, as well as to sums and compositions of maps.

Every linear map constructed this way has a well-defined coefficient matrix in its input and output bases. Problems such as linear equations, least-squares fits and spectral decompositions therefore map directly onto standard numerical routines. Coordinate bases, array packing and matrix factorizations stay inside the solver boundary, while the problem statement and the returned geometric object remain in geometric algebra [[appendix](#appendix-numerical-implementation)].

<a id="newtons-method-and-camera-alignment"></a>

## Solving linear equations

Newton's method for minimizing an energy uses its first two derivatives. The first gives the slope along a proposed displacement, while the second takes two displacements and measures how moving along one changes the slope along the other.

In multiview reconstruction [[notebook](../examples/estimation/multiview/multiview_reconstruction.ipynb)], several cameras photograph the same landmarks, with each image placing a landmark along a line of sight. A misplaced camera causes its sight lines to miss those of the other cameras.

<p align="center"><img src="../plots/multiview_convergence.gif" alt="Three cameras with coloured sight cones converging on six landmarks" width="300" /></p>

The coloured cones show the uncertainty in each sighting. As the cameras come into alignment, the orange regions where their observations agree narrow around the landmarks.

For fixed landmark positions, each sight cone gives a quadratic cost for misalignment by mapping a point `p` in the camera frame to its polar plane `cone(p)`. Taking half their regressive product [[chapter](regressive_product.md)], `(cone(p) & p) / 2`, gives a cost that vanishes on the line of sight.

A rigid-motion twist is an extrinsic bivector combining infinitesimal translation and rotation. Its commutator with a point gives the motion of that point, so moving a camera gives a fixed landmark the opposite apparent motion.

For `L` landmarks and `C` cameras, `local_centres` gives the landmark positions in each camera frame. Taking minus the commutator of `Bivector`, the space of twists, with `local_centres` constructs the apparent-motion map directly by partial application. Pairing each landmark's polar plane with that motion map yields the slope, and composing the cone with the motion map on both sides yields the curvature.

```python
motion = -Bivector.commutator(local_centres)            # [L, C] Antivector- <- Bivector+
slope = (cones(local_centres) & motion).sum(axis=0)     # [C] Scalar+ <- Bivector+
curvature = (cones(motion) & motion).sum(axis=0)        # [C] Scalar+ <- (Bivector+, Bivector+)
step = curvature.solve(-slope)                          # [C] Bivector+
```

Summing over landmarks leaves one linear equation per camera. Supplying a twist `step` to one argument of the bilinear `curvature` leaves a linear map from twists to scalars, the same type as `slope`. The Newton equation `curvature(step) == -slope` asks for the twist that cancels the slope to first order along every test twist.

Because both sides already belong to the same space of linear readouts on twists, invertible curvature determines `step` uniquely without introducing a metric on camera motions. Asking instead which camera motion is least constrained by the observations does require a metric to compare the sizes of different twists.

Here the camera motion is linearized while the cone cost remains quadratic, giving the Gauss–Newton approximation to the curvature. After adjusting the cameras, the example triangulates the landmarks again [[appendix](#appendix-homogeneous-points-and-their-displacements)].

## Eigenvalues and singular values

Operations that share identical square matrix shapes in coordinates can represent distinct geometric objects. An eigenvalue equation `A(v) == s * v` compares a map's output with a scalar multiple of its input, which is meaningful directly only for an endomorphism mapping a space to itself. A rotation in three dimensions, for instance, maps vectors to vectors and leaves vectors along its axis unchanged.

The distinction between endomorphisms and maps across different spaces also separates a basis-invariant trace from a contraction that requires a metric [[appendix](#appendix-endomorphism-trace-and-metric-contraction)].

### Normal modes of a suspended plate

A rigid body's inertia is built from point-mass commutators and joins, mapping an extrinsic motion twist to an intrinsic momentum. Both spaces have the same dimension, yet multiplying a twist by a scalar still yields a twist rather than a momentum. Forming an eigenvalue problem therefore requires a second map between those same two spaces.

A plate suspended from springs [[notebook](../examples/mechanics/modes/modes.ipynb)] supplies that second map through its stiffness, which maps a small twist to the applied load needed to hold the plate there. Pairing that load with a second twist gives a symmetric bilinear map whose diagonal equals twice the stored potential energy. Pairing momentum with a second twist gives the matching bilinear map for kinetic energy.

```python
potential_energy = Bivector & stiffness                # [] Scalar+ <- (Bivector+, Bivector+)
kinetic_energy = Bivector & inertia                    # [] Scalar+ <- (Bivector+, Bivector+)
values, modes = potential_energy.eigh(kinetic_energy)  # [3] Scalar+, [3] Bivector+
```

In a normal mode, the two bilinear energy maps give proportional readings against every test twist, with the squared angular frequency as the proportionality factor. Because the kinetic energy supplies the metric in this generalized eigenproblem, the resulting modes are orthogonal with respect to kinetic energy rather than raw coordinate entries.

<p align="center"><img src="../plots/modes.gif" alt="A plate on two vertical springs and an inclined spring oscillating in its three normal modes" width="603" /></p>

With only the two vertical springs, the plate can slide sideways without stretching either spring to first order. The inclined spring gives that motion a restoring force, and its orientation couples translation and rotation across the modes.

Choosing the input space of a symmetric bilinear eigenproblem can also enforce a geometric constraint directly. Maximizing an edge-alignment score over even multivectors in three-dimensional space returns proper rotations without reflection fixes [[appendix](#proper-rotations-on-a-rotor-subspace)]. Solving a symmetric eigenproblem over projective even multivectors similarly recovers rigid point-cloud registration including translation [[appendix](#point-cloud-registration)].

### Maxwell wave speeds by singular value decomposition

In a material medium [[notebook](../examples/electromagnetism/constitutive/constitutive.ipynb)], Maxwell's source-free equations for a plane wave act on an extrinsic spacetime electromagnetic field. The constitutive map `media` relates each field to its intrinsic excitation. Combining `media` with trial wavevectors forms two exterior equations: `wavevectors ^ Bivector` sits in grade three, while dualizing `wavevectors ^ media` places the excitation equation in grade one. Because the two equations occupy distinct odd grades, they cannot cancel when added into one linear map from six-component field bivectors to eight-component odd multivectors.

```python
wave = (wavevectors ^ Bivector) + (wavevectors ^ media).dual()  # [...] Odd+ <- Bivector+
_, singular_values, fields = wave.svd()                         # [..., 6] Scalar+, [..., 6] Bivector+
```

For a given propagation direction, a trial speed admits a travelling wave when some nonzero field maps to zero. The smallest singular value vanishes at each allowed wave speed, and the corresponding input direction gives the wave's polarization. Nonzero singular values depend on the positive-definite metrics chosen on the input and output spaces. The kernel of `wave`, and therefore the allowed wave speeds and polarizations, belongs strictly to the map itself.

## Metrics in numerical optimization

Evaluating a linear map by contracting coefficients, or solving a determined linear equation, requires no physical metric. The two-step contraction that constructs and evaluates a map [[section](#geometric-construction-and-numerical-evaluation)] relies only on linearity and basis coordinates. Where an optimization method must compare the sizes of competing steps or convert a readout into a search direction, however, a geometric metric or duality map must enter explicitly.

### Least squares

A least-squares fit begins with a measure of the errors in the observations. When several corrections reduce those errors equally well, picking the smallest correction requires a second, independent metric on the space of steps.

In two-view epipolar geometry [[notebook](../examples/estimation/epipolar/epipolar.ipynb)], corresponding image rays determine the relative orientation of two cameras and the direction of their separation, while scaling the whole scene leaves both images unchanged. The crossing mismatch of corresponding sight rays gives scalar residuals, whose derivative along camera twists constructs the Gauss–Newton curvature and negative slope `descent`.

Because a camera twist mixes translation and rotation, measuring step size by the sum of squared raw coordinates depends on the choice of origin and on the choice of length units. Shifting the origin feeds the rotational part into the translational components, while changing length units shifts their relative weighting whenever translation and rotation trade off or when near-null singular values are truncated.

A camera's kinetic energy gives a physical metric on twists that weighs translation and rotation through its mass distribution. Pulling that energy into the camera's current pose `motor` supplies the step metric explicitly.

```python
step_metric = kinetic_energy(motor << Bivector, motor << Bivector)  # [] Scalar+ <- (Bivector+, Bivector+)
step_twist = curvature.lstsq(descent, step_metric, rcond=1e-4)      # [] Bivector+
```

Measuring twists in the camera's kinetic energy removes both coordinate dependencies. Truncating the near-null baseline-scale mode then selects a well-defined step orthogonal to that mode with respect to the kinetic-energy metric, leaving the absolute scale of the scene undetermined.

### Conjugate gradients

In conjugate gradients, a preconditioner does more than accelerate convergence. It supplies the geometric identification that turns a residual into a search direction.

In pose-graph odometry [[notebook](../examples/estimation/odometry/odometry.ipynb)], a robot closes a loop with a discrepancy in its estimated trajectory. Correcting the route requires an extrinsic twist at each of the `V` poses, while each residual is an intrinsic forque that pairs linearly with a twist to read the first-order change in cost.

The preconditioner approximates the coupled system by a duality map [[chapter](complementarity.md)] sending each pose's twist to its residual. Solving with that preconditioner converts the residual into a search direction in twist space, and the regressive product then pairs the direction back with the residual without introducing any further metric.

```python
direction = preconditioner.solve(residual)             # [V] Bivector+
residual_energy = (direction & residual).sum(axis=-1)  # [] Scalar+
```

Using the residual itself as the first search direction in unpreconditioned conjugate gradients silently assumes a coordinate identification between these two distinct spaces.

## Solving for maps

In the camera alignment problem [[section](#newtons-method-and-camera-alignment)], each camera correction was computed with the landmarks held fixed, whereas a joint update allows the landmarks to move as well. When one camera turns, a landmark can shift to accommodate its new sight line, and that displacement changes the fit in every other camera viewing the same landmark.

At a triangulated landmark, the cost slope with respect to landmark position vanishes. A small shift of a unit-weight projective point changes its position without altering its homogeneous weight, so landmark updates occupy the subspace of weight-zero displacements [[appendix](#appendix-homogeneous-points-and-their-displacements)]. On any test displacement, `point_curvature` measures how moving the landmark changes that slope, while `cross_curvature` measures how a camera twist changes it.

For any single fixed camera twist `turn`, finding the compensating landmark displacement that keeps the landmark at zero slope solves one linear equation: `point_curvature(displacement) == -cross_curvature(turn)`. Because the right-hand side depends linearly on `turn` while `point_curvature` stays fixed, those compensating displacements together form one linear map `-response` from camera twists to landmark displacements. Across `L` landmarks and `C` cameras, `response` solves the positive equation `point_curvature(response) == cross_curvature`.

```python
response = point_curvature[:, None].solve(cross_curvature)  # [L, C] Antivector- <- Bivector+
```

Instead of solving separately for one camera motion at a time, the solver returns that whole linear map in one step. This differs from the opening camera solve [[section](#newtons-method-and-camera-alignment)]. That opening constructed a twist-to-apparent-motion map directly by taking a commutator, whereas this solve recovers a different map with matching input and output roles, the twist-to-landmark-response map.

For one landmark and camera, the compensating displacement due to a twist `turn` is `-response(turn)`. Substituting `-response` into the camera equations eliminates the landmark variables and couples every pair of cameras observing a shared landmark [[appendix](#shared-landmarks)]. The same block elimination folds the recoil of a floating torso into the joint inertia of an articulated robot [[appendix](#appendix-a-floating-robot)].

Linear solves whose unknowns are maps also appear whenever an estimator or controller needs a rule acting on arbitrary future inputs. In vehicle tracking, solving a ratio of covariance maps produces the Kalman gain map directly [[appendix](#appendix-a-kalman-gain)]. In docking control, each step of a Riccati recursion similarly solves against a mixed pullback of future cost to yield a linear feedback map [[appendix](#appendix-optimal-control)].

The unknown map can also be a covariance operator itself. For a vessel holding station in random gusts, solving a linear Lyapunov operator on twist dyads recovers the stationary pose covariance directly [[appendix](#appendix-steady-state-pose-covariance)].

## Conclusion

Constructing linear maps by partial application of geometric products allows geometric formulation, numerical solution and geometric interpretation to share one mathematical language. The same two-step contraction that builds and evaluates a map translates linear problems across grades and orientations directly into established numerical linear algebra. Solvers then return a geometric element or a linear map directly while keeping coordinate bases and factorizations behind the interface.

Retaining the geometry throughout distinguishes properties of a map from properties of the measurements imposed upon it. A unique Newton step, the kernel of a wave operator and the linear response of coupled unknowns belong to the maps themselves. By contrast, least-squares step selection, nonzero singular values and search directions depend on explicit choices of metric or duality.

## Companion documents

- [Extensors through multiple lenses](multiple_lenses.md): multilinear maps built by partial application of geometric-algebra products.
- [Complementarity](complementarity.md): the metric-free regressive pairing and duality maps across geometry, mechanics and estimation.
- [The adjugate](adjugate.md): metric-free map reversal across the regressive pairing contrasted with the metric adjoint and matrix transpose.
- [Fields and field maps](fields.md): coupled site axes, field operators and global adjugates that lift linear-algebra operations across collections.
- [Algebraic unification](frameworks.md): containment relationships between geometric algebra, linear algebra, tensors and exterior forms.
- [Extensors and tensors](extensors_and_tensors.md): finite-dimensional correspondence alongside the software and pedagogical divide between extensors and tensors.
- [Extensors and common practice](common_practice.md): domain-by-domain comparisons between conventional coordinate formulations and extensor models.
- `numga` reference and tutorials: [unary maps](../docs/extensor_syntax.md#unary-maps), [bilinear and quadratic forms](../docs/extensor_syntax.md#bilinear-and-quadratic-forms), [fields and field maps](../docs/fields.md#dense-field-maps-and-linear-algebra), [conventions](../docs/conventions.md#maps), [solving](../tutorial/extensors/07-solving.md) and [eigenvalues and singular values](../tutorial/extensors/11-eigenvalues-and-singular-values.md).

## Appendix: numerical implementation

Because each multivector subspace has a finite basis of blades, any linear extensor between two subspaces corresponds to a rectangular array of real numbers once those bases are fixed. Bilinear maps to scalars correspond to square arrays when both arguments come from the same space, and to rectangular arrays when their two input spaces differ. Field maps assemble cell blocks across their input and output site axes [[chapter](fields.md#appendix-block-layout-for-numerical-solvers)].

At the solver boundary, a library flattens these blade and site axes into a dense or sparse real matrix and calls standard numerical routines such as linear solves, symmetric eigensolvers, least-squares solvers or singular value decompositions. It then restores the output coefficients to the grades, orientations and site axes expected by the geometric type. When a solve takes a linear map on the right-hand side, the extra input axes simply become columns of the right-hand matrix, so the same factorization produces a map-valued solution in one call.

This separation leaves coordinate orderings, storage layouts and numerical factorizations behind the interface [[documentation](../docs/extensor_syntax.md#unary-maps)] [[documentation](../docs/fields.md#dense-field-maps-and-linear-algebra)]. Changing a basis convention or moving from dense to sparse storage leaves the geometric formulation unchanged.

## Appendix: endomorphism trace and metric contraction

An endomorphism trace and a metric contraction can both amount to adding up the diagonal entries of a square coordinate array. Changing the scale of a basis separates the two operations immediately.

For a linear map from a space to itself, doubling a basis element doubles its image. The coefficient of that basis element in its image stays unchanged because the unit measuring that component has also doubled. More generally, the sum of the diagonal entries of an endomorphism is invariant under any invertible change of basis and requires no metric.

For a bilinear map taking two arguments from the same space to scalars, doubling a basis element multiplies its diagonal entry by four. Producing a basis-invariant contraction therefore requires an invertible metric supplying a reciprocal basis whose elements halve under that scaling. Evaluating the bilinear map on each basis element paired with its reciprocal element then combines one doubled argument with one halved argument, so the two scale factors cancel.

Stretching an elastic body by one percent along each of three orthogonal axes increases its volume by about three percent. In an elastic stress example [[notebook](../examples/mechanics/stress/stress.ipynb)], `strain` maps each material position to a plane whose dual gives the point's displacement. Both spaces have dimension three, yet `strain` maps directions to planes rather than a space to itself, so forming an endomorphism trace requires converting planes back into directions.

The Euclidean metric supplies that conversion through `Vector.dual()`, sending each plane to its normal direction. Feeding `Vector.dual()` into `strain` yields an endomorphism of planes whose trace measures the fractional volume change.

```python
dilatation = strain(Vector.dual()).trace()  # [] Scalar+
```

## Appendix: a Kalman gain

In vehicle tracking [[notebook](../examples/estimation/kalman/kalman.ipynb)], odometry predicts a vehicle's pose and an independent measurement corrects it. Expressing the discrepancy between the two poses as a twist, the Kalman gain maps that discrepancy to the twist correction applied to the estimate.

The prediction covariance `sigma` and the measurement noise covariance `measurement_noise` both map linear readouts on twists to twists. Their sum measures the total uncertainty in the discrepancy. Solving against `Bivector`, the identity map on twists, and applying `sigma` yields the gain map for every possible discrepancy at once.

```python
gain = sigma((sigma + measurement_noise).solve(Bivector))  # [] Bivector+ <- Bivector+
```

When both covariances are equal and invertible, the gain halves every discrepancy. Unequal covariances allow the same observation, for example, to correct the vehicle's position more strongly than its heading.

## Appendix: optimal control

A vessel approaching a dock [[notebook](../examples/estimation/riccati/riccati.ipynb)] can correct its pose more quickly by applying more thrust. A quadratic cost weighs thruster effort against the pose errors that remain over the rest of the approach.

Two linear contributions determine the next pose error. The map `dynamics` propagates the present error, while `actuation` maps the applied thruster forque to a change in pose. The bilinear map `value` measures future cost on pairs of errors. Evaluating `value` on `dynamics` and `actuation` gives the part of the control slope due to the present error, while `effort_cost + value(actuation, actuation)` gives the curvature on thruster actions.

```python
control_cost = effort_cost + value(actuation, actuation)    # [...] Scalar+ <- (Antibivector-, Antibivector-)
feedback = -control_cost.solve(value(dynamics, actuation))  # [...] Antibivector- <- Bivector+
```

Solving for the thruster action that cancels the control slope leaves the present pose error as an input argument. Each step of the backward Riccati recursion thus returns a linear feedback map for the time remaining until docking.

## Appendix: steady-state pose covariance

For a vessel holding station in random gusts [[notebook](../examples/estimation/pose_diffusion/station_keeping.ipynb)], the unknown is the stationary pose covariance itself, a duality map from readout lines to pose error twists. Gusts inject covariance at a constant rate `noise`, while a stabilizing controller acts on pose errors through a linear drift map `dynamics`. At equilibrium, the drift rate of the covariance cancels `noise`.

A covariance can be expanded in dyads of twists, where each dyad pairs a readout line with one twist and scales the other twist by the result. Because `dynamics` acts on both twist factors, the drift rate is a linear operator acting on the space of twist dyads.

```python
lyapunov = dynamics(Bivector) * (Bivector & Antibivector) + Bivector * (dynamics(Bivector) & Antibivector)  # [...] Bivector+ <- (Bivector+, Bivector+, Antibivector-)
steady = lyapunov.lstsq(-noise)(Antibivector.dual())                                                        # [...] Bivector+ <- Antibivector-
```

Because the readout argument is common to the drift rate and `-noise`, matching that argument in `lyapunov.lstsq(-noise)` solves a square system for the unknown dyad coefficients, packaging them temporarily with two twist axes. Applying `Antibivector.dual()` feeds each incoming readout line into that second axis in the matching basis, assembling the coordinate-independent stationary covariance from readout lines to twists.

<a id="shared-landmarks"></a>

## Appendix: shared landmarks

In multiview reconstruction [[notebook](../examples/estimation/multiview/multiview_reconstruction.ipynb)], each camera pulls a pixel's uncertainty disc back into the scene through its adjugate [[chapter](adjugate.md)]. Adding the resulting sight cones across cameras gives one quadric per landmark, whose centre is the triangulated position.

For `L` landmarks and `C` cameras, the joint Gauss–Newton update [[code](../examples/estimation/multiview/core.py#L128)] expresses camera and landmark motions in the same camera frame. A camera twist moves the apparent landmark by a commutator. A landmark displacement is a weight-zero antivector, keeping the point's homogeneous weight fixed as it is carried into each camera frame by the inverse pose.

```python
# Ideal antivectors have zero homogeneous weight and represent displacements between finite points.
directions = Antivector.derive.degenerate                                     # Antivector- (weight zero)
camera_motion = -Bivector.commutator(local_centres)                           # [L, C] Antivector- <- Bivector+
point_motion = poses << directions                                            # [C] Antivector- <- Antivector-
point_curvature = (weighted_cones(point_motion) & point_motion).sum(axis=1)   # [L] Scalar+ <- (Antivector-, Antivector-)
cross_curvature = weighted_cones(camera_motion) & point_motion                # [L, C] Scalar+ <- (Bivector+, Antivector-)
```

The weighted cones rescale each sighting by landmark depth. Summing over cameras gives the curvature for each landmark, while keeping both axes on `cross_curvature` separates each landmark and camera.

Turning one camera shifts the best position of every landmark it shares with another camera. Solving for the compensating landmark response and substituting it into the second camera's mixed curvature yields the Schur-complement compliance coupling every pair of cameras that view a shared landmark.

```python
response = point_curvature[:, None].solve(cross_curvature)                       # [L, C] Antivector- <- Bivector+
compliance = cross_curvature[:, :, None](Bivector, response[:, None]).sum(axis=0)  # [C, C] Scalar+ <- (Bivector+, Bivector+)
```

Subtracting `compliance` from the fixed-landmark camera curvature leaves the reduced curvature after the landmarks adjust. The two camera indices belong to the two arguments of a single bilinear field map [[chapter](fields.md)].

## Appendix: a floating robot

The same Schur-complement elimination appears in the dynamics of an articulated robot whose torso is free to recoil [[notebook](../examples/mechanics/articulated/articulated.ipynb)]. Each link's spatial velocity combines the torso's motion with the joint speeds along the tree path from the torso to that link.

Pulling the link inertias back into torso and joint coordinates produces three blocks: `root_block` maps torso motion to total momentum, `joint_block` maps the `E` joint speeds to joint generalized momenta [[chapter](fields.md#coupled-inertia)], and `coupling` links the two. The adjugate [[chapter](adjugate.md)] of `coupling` maps joint speeds to their contribution to total momentum, so at fixed total momentum the torso must recoil to compensate.

```python
response = root_block.solve(coupling.adjugate())       # Bivector+ <- Scalar+[E]
reduced = joint_block.to_dense() - coupling(response)  # Antiscalar-[E] <- Scalar+[E]
```

Here `response` gives the compensating torso motion to subtract for any combination of the `E` joint speeds. Substituting it into the joint equations leaves the reduced inertia felt at the hinges when the torso moves freely.

<a id="proper-rotations-on-a-rotor-subspace"></a>

## Appendix: proper rotations on a rotor subspace

Choosing the multivector subspace of an eigenproblem can enforce a geometric constraint directly. In surface deformation [[notebook](../examples/surfaces/arap/arap.ipynb)], each vertex needs a rotation that best aligns its incident rest edges with their deformed counterparts. For a single edge pair, the alignment score is the inner product of the deformed edge with the rotated rest edge.

Because the rotor acts on both sides of the rest edge through the sandwich product, that alignment score is quadratic in the rotor. Summing the weighted scores over incident edges gives one symmetric bilinear map on even multivectors per vertex, whose leading unit eigenvector maximizes alignment.

In three-dimensional Euclidean space, every unit even multivector represents a proper rotation. Solving the symmetric eigenproblem on that four-dimensional subspace therefore returns a proper rotation directly, even when an improper reflection would have achieved a higher coordinate alignment.

<a id="point-cloud-registration"></a>

## Appendix: point-cloud registration

Fitting a rigid motion to two corresponding point clouds [[notebook](../examples/geometry/registration/registration.ipynb)] recovers both rotation and translation in one eigenproblem. For each pair of unit-weight points, a motor carrying `source` onto `target` satisfies `target * motor == motor * source`, so the mismatch `target * Even - Even * source` is linear in the unknown even multivector.

```python
residual = target * Even - Even * source               # [...] Odd- <- Even+
bulk = residual.scalar_norm_squared()                  # [...] Scalar+ <- (Even+, Even+)
weight = residual.dual().scalar_norm_squared()         # [...] Scalar+ <- (Even+, Even+)
misfit = (bulk + weight).sum(axis=0)                   # [] Scalar+ <- (Even+, Even+)
values, motors = misfit.eigh()                         # [4] Scalar+, [4] Even+
```

In Euclidean projective three-space, the bulk norm alone ignores ideal blades that square to zero, so adding the bulk norm of the dual counts every coefficient of the residual. The normalization metric of the motor plays a different role. The canonical projective metric measures the rotational part of an even multivector and assigns zero weight to the ideal translational blades.

For any fixed rotation, the translational coefficients adjust to minimize the cost without affecting that normalization. Eliminating those null directions inside the eigensolver leaves a four-dimensional eigenproblem for the rotation. Recovering the translational part for the lowest mode then yields the complete rigid motor without preliminary centring.

## Appendix: homogeneous points and their displacements

A finite point in projective geometry has a whole line of nonzero scalar multiples representing the same location. Solving a linear equation for a point itself therefore requires one condition fixing its homogeneous scale, whereas solving for a displacement between points restricts the unknown to weight zero.

In multiview triangulation [[notebook](../examples/estimation/multiview/multiview_reconstruction.ipynb)], `splats` maps each trial point to its polar plane in the sum of camera sight cones. At the landmark centre, the spatial slope vanishes so the polar plane is proportional to the ideal plane `w`, and for exact intersections it vanishes altogether. Adding the weight dyad `w * (w & Antivector)` removes the scale ambiguity and makes the system invertible. Calling `.normalized()` then scales the solved point to unit weight even when noisy sight lines do not intersect exactly.

```python
centres = (splats + w * (w & Antivector)).solve(w).normalized()  # [...] Antivector-
```

During a joint update, the unknown is a change in position rather than a point itself. The difference between two unit-weight points has zero homogeneous weight, so restricting the update to that weight-zero subspace preserves unit weight automatically and leaves only the physical coordinates of the landmark to solve for.
