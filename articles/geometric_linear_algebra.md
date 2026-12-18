# Geometric linear algebra

This document explores how familiar operations of linear algebra apply to the elements and maps of an oriented geometric algebra. With extensors [[chapter](multiple_lenses.md)], a numerical solver can take a geometric construction as its input and return another geometric object. The choice of coordinates and the numerical factorization remain internal to the solver.

Operations that look alike in coordinates can have different geometric meanings. For example, a rotation and a kinetic energy can both be represented by square matrices of the same size. The distinction between a linear transformation and a bilinear map to scalars matters when computing their spectra.

## Newton's method and camera alignment

Newton's method for minimizing an energy uses its first two derivatives. The first gives the slope along a proposed displacement, while the second takes two displacements and measures how moving along one changes the slope along the other.

In multiview reconstruction [[notebook](../examples/estimation/multiview/multiview_reconstruction.ipynb)], several cameras photograph the same landmarks, with each image placing a landmark along a line of sight. A misplaced camera causes its sight lines to miss those of the other cameras.

<p align="center"><img src="../plots/multiview_convergence.gif" alt="Three cameras with coloured sight cones converging on six landmarks" width="300" /></p>

The coloured cones show the uncertainty in each sighting. As the cameras come into alignment, the orange regions where their observations agree narrow around the landmarks.

For fixed landmark positions, each sight cone gives a quadratic cost for misalignment by mapping a point `p` in the camera frame to its polar plane `cone(p)`. Taking half their regressive product [[chapter](regressive_product.md)], `(cone(p) & p) / 2`, gives a cost that vanishes on the line of sight.

A twist describes an infinitesimal translation and rotation. Its commutator with a point gives the motion of that point, so moving a camera gives a fixed landmark the opposite apparent motion.

For `L` landmarks and `C` cameras, `local_centres` gives the landmark positions in each camera frame. Inserting the space of twists into the commutator gives the apparent motion as a linear map.

```python
motion = -Twist.commutator(local_centres)               # [L, C] Antivector- <- Bivector+
slope = (cones(local_centres) & motion).sum(axis=0)     # [C] Scalar+ <- Bivector+
curvature = (cones(motion) & motion).sum(axis=0)        # [C] Scalar+ <- (Bivector+, Bivector+)
step = curvature.solve(-slope)                          # [C] Bivector+
```

Pairing each landmark with its motion through the cone gives the slope, and replacing the landmark by a second motion gives the curvature. Summing over landmarks leaves one equation per camera.

Supplying a step to one argument of `curvature` leaves a linear map on twists, just like `slope`. The Newton equation `curvature(step) == -slope` asks for the step that cancels the slope to first order along every test direction. Invertible curvature determines that step without a separate choice of metric on twists. Asking instead which camera motion is least constrained by the observations does require a way to compare the sizes of different twists.

Here the camera motion is linearized while the cone cost remains quadratic, giving the Gauss–Newton approximation to the curvature. After adjusting the cameras the example triangulates the landmarks again [[appendix](#homogeneous-points-and-their-displacements)].

## Eigenvalues and singular values

An eigenvalue equation `A(v) == s * v` compares a map's output with a multiple of its input, which is immediate for an endomorphism mapping a space to itself. A rotation in three dimensions, for instance, leaves every vector along its axis unchanged.

### Normal modes of a suspended plate

A rigid body's inertia takes a motion twist to a momentum. Both have the same number of components, but multiplying a twist by a scalar still gives a twist. An eigenvalue equation therefore needs a further identification between the two spaces.

A plate suspended from springs [[notebook](../examples/mechanics/modes/modes.ipynb)] has a second map, the stiffness, taking a small displacement to the load needed to hold it there. Pairing that load with a second displacement gives the bilinear map for elastic energy, while pairing momentum with a second velocity gives its kinetic counterpart.

```python
potential_energy = Twist & stiffness                   # [] Scalar+ <- (Bivector+, Bivector+)
kinetic_energy = Twist & inertia                       # [] Scalar+ <- (Bivector+, Bivector+)
values, modes = potential_energy.eigh(kinetic_energy)  # [3] Scalar+, [3] Bivector+
```

In a normal mode the two bilinear maps give proportional results against every test twist, with the squared angular frequency as the proportionality factor. Because the kinetic energy supplies the metric in this generalized eigenproblem, the resulting modes are orthogonal with respect to it.

<p align="center"><img src="../plots/modes.gif" alt="A plate on two vertical springs and an inclined spring oscillating in its three normal modes" width="603" /></p>

With only the two vertical springs the plate can slide sideways without stretching either spring to first order. The inclined spring gives that motion a restoring force, and its orientation couples translation and rotation across all three modes.

### Maxwell wave speeds by singular value decomposition

In a material medium [[notebook](../examples/electromagnetism/constitutive/constitutive.ipynb)], Maxwell's equations for a plane wave map a spacetime field bivector to an odd multivector. For a given direction, a trial speed admits a wave if some nonzero field maps to zero.

The material maps `media` relate each field to the excitation it induces. Combining them with the trial wavevectors gives a family of linear maps on the bivector space `Field`.

```python
wave = (wavevectors ^ Field) + (wavevectors ^ media).dual()  # [...] Odd+ <- Bivector+
_, singular_values, fields = wave.svd()                      # [..., 6] Scalar+, [..., 6] Bivector+
```

The smallest singular value vanishes at a wave speed, and the corresponding input directions give the allowed polarizations. While nonzero singular values depend on the choice of positive definite metrics on the two spaces, the kernel and hence the wave speeds are independent of that choice.

## Metrics in numerical optimization

### Least squares

A least-squares fit needs a measure of the errors in the observations. When several corrections fit equally well, choosing the smallest correction requires a second measure on the space of possible steps.

For example, two cameras can recover the direction of their separation from corresponding image points [[notebook](../examples/estimation/epipolar/epipolar.ipynb)]. Scaling the whole scene, including the distance between cameras, leaves both images unchanged.

A pose correction combines translation and rotation, so adding raw squared coordinates means changing from metres to centimetres can alter which correction counts as smallest. A camera's kinetic energy gives a metric on twists that accounts for its mass distribution.

The failure of corresponding sight lines to intersect gives the residuals, from which the curvature and negative slope `descent` are computed. The inverse of the camera pose `motor` brings each twist into the body frame for the energy measurement.

```python
step_metric = kinetic_energy(motor << Twist, motor << Twist)   # [] Scalar+ <- (Bivector+, Bivector+)
step_twist = curvature.lstsq(descent, step_metric)             # [] Bivector+
```

The metric selects a correction while leaving the absolute scale of the scene undetermined.

### Conjugate gradients

In conjugate gradients a preconditioner can accelerate convergence, and it also relates the space of residuals to the space of corrections.

In pose graph odometry [[notebook](../examples/estimation/odometry/odometry.ipynb)], a robot returns to its starting point with a discrepancy in its estimated pose. Correcting the route takes a twist at each of the `V` poses. Each residual acts on a twist to give a scalar, much as a force and torque measure work along a displacement.

The preconditioner approximates the coupled system by a duality map [[chapter](complementarity.md)] from twists to residuals at each pose. Solving with it converts the initial residual into a search direction, and the regressive product pairs the two directly without requiring a further metric.

```python
direction = preconditioner.solve(residual)             # [V] Bivector+
residual_energy = (direction & residual).sum(axis=-1)  # [] Scalar+
```

Even the familiar prescription of using the residual itself as the first search direction silently assumes an identification between these two spaces.

## Solving for maps

In the camera alignment problem [[section](#newtons-method-and-camera-alignment)], each camera correction was computed with the landmarks held fixed, whereas a joint update allows the landmarks to move as well. When one camera turns, a landmark can shift to accommodate its new sight line, and that displacement changes the fit in every other camera seeing the landmark.

At a triangulated landmark the slope with respect to position vanishes. On any test displacement, `point_curvature` measures how moving the landmark changes that slope, while `cross_curvature` measures how a camera twist changes it.

```python
response = point_curvature[:, None].solve(cross_curvature)  # [L, C] Antivector- <- Bivector+
```

Where solving against the slope returned a single camera twist, the mixed curvature takes a camera twist alongside a test displacement. Matching the test displacement leaves the twist as an argument, so the solve returns a map from camera twists to landmark displacements.

For one landmark and camera, the compensating displacement due to a twist `turn` is `-response(turn)`. Substituting it into the camera equations couples every pair of cameras observing the same landmark. This elimination of the landmark variables [[appendix](#appendix-coupled-systems)] leaves a system for the camera motions alone.

## Conclusion

A linear solve can determine an element of a geometric algebra or a map between its subspaces [[appendix](#appendix-solving-for-feedback-and-covariance)]. When the result is a map, its remaining arguments describe how the solution varies with the inputs.

Keeping the geometry explicit also separates properties of a map from properties of a measurement made on it. The kernel and, for an endomorphism, the trace [[appendix](#appendix-traces-and-metric-contractions)] belong to the map itself, whereas the size of a correction depends on how displacements are measured.

## Appendix: traces and metric contractions

A trace and a metric contraction can both amount to adding up the numbers on the diagonal of a square array. A change of basis distinguishes the two operations.

For a linear map from a space to itself, doubling a basis element doubles its image. The coefficient of that element in its image stays the same because the unit in which it is measured has also doubled. More generally the sum of the diagonal coefficients is invariant under any change of basis.

For a bilinear map to scalars, doubling a basis element multiplies its diagonal entry by four. A metric supplies a reciprocal basis for the second argument whose elements halve under that scaling, so the two changes cancel. This contraction therefore requires the metric to be invertible on the space being contracted.

### Volumetric strain

Stretching a body by one percent along each of three axes increases its volume by about three percent. In an elastic stress example [[notebook](../examples/mechanics/stress/stress.ipynb)], `strain` takes a displacement to a plane. Its two spaces have the same dimension, but a plane has to be related to a displacement before their components can be compared.

The Euclidean metric supplies that relation through `Plane.dual()`. Composing the two maps gives an endomorphism of planes whose trace measures the fractional volume change.

```python
dilatation = strain(Plane.dual()).trace()     # [] Scalar+
```

### The Killing form

A trace can also produce a map. In a Lie algebra of rotations [[notebook](../examples/math/spin_groups/spin_groups.ipynb)], taking two successive commutators with fixed bivectors gives an endomorphism of the bivector space.

Its trace depends bilinearly on the first two bivectors, so keeping both as arguments gives the Killing form, with the ellipsis marking the third input paired against the output.

```python
action = Bivector.commutator(Bivector.commutator(Bivector))  # [] Bivector+ <- (Bivector+, Bivector+, Bivector+)
killing = action.trace(Bivector, Bivector, ...)              # [] Scalar+ <- (Bivector+, Bivector+)
```

Because this trace uses only the linear action of the Lie algebra on itself, it remains available even when the metric of the underlying geometric algebra is degenerate.

### Levi-Civita spin connection by regressive trace

Two inputs can also be contracted without a metric when the regressive product [[chapter](regressive_product.md)] already pairs them to a scalar. A spacetime plane and a spacetime step form such a pair.

In a coframe model of gravitational waves [[notebook](../examples/relativity/gravitational_waves/coframe_waves.ipynb)], the spin connection assigns an infinitesimal rotation to each spacetime step. The exterior derivative of the coframe measures circulation around small loops. Applying the spacetime metric to its plane argument gives a map `lowered_field` from steps to bivectors.

Recovering the torsion-free connection involves exchanging the roles of the directions in that map. The trace pairs the plane and step introduced in the first line, leaving the last step as the argument of the connection.

```python
terms = SpacetimePlane ^ (lowered_field & SpacetimeStep)  # [...] Bivector+ <- (Vector+, Antivector-, Antivector-)
connection = 0.5 * (lowered_field + terms.trace(..., ..., SpacetimeStep))  # [...] Bivector+ <- Antivector-
```

The metric enters only in constructing `lowered_field`, while the trace itself uses only the pairing of complementary arguments.

## Appendix: solving for feedback and covariance

A solve can produce a rule for responding to future measurements or disturbances, with its remaining arguments recording which parts of the problem stay free to vary.

### A Kalman gain

In vehicle tracking [[notebook](../examples/estimation/kalman/kalman.ipynb)], odometry predicts the pose of a vehicle and an independent measurement corrects it. Expressing the discrepancy between the two poses as a twist, the Kalman gain maps that discrepancy to the twist applied to the estimate.

The prediction covariance `sigma` and the measurement noise covariance both map linear measurements of twists back to twists. Their sum measures the uncertainty in the discrepancy. Solving against the identity on twists and applying the prediction covariance gives the gain for every possible discrepancy.

```python
gain = sigma((sigma + measurement_noise).solve(Twist))   # [] Bivector+ <- Bivector+
```

When both covariances are equal and invertible the gain halves every discrepancy. Different covariances allow, for example, the same observation to correct the vehicle's position more strongly than its heading.

### Optimal control

A vessel approaching a dock [[notebook](../examples/estimation/riccati/riccati.ipynb)] can correct its pose more quickly by using more thrust. A quadratic cost weighs the effort against the pose errors that remain over the rest of the approach.

Two contributions determine the next error. The dynamics propagate the present error, and the actuation maps the applied forces and torques to a change in pose. The bilinear map `value` measures the future cost on pairs of errors. Evaluating it on one contribution of each kind gives the part of the control slope due to the present error.

```python
control_cost = effort_cost + value(actuation, actuation)    # [...] Scalar+ <- (Antibivector-, Antibivector-)
feedback = -control_cost.solve(value(dynamics, actuation))  # [...] Antibivector- <- Bivector+
```

Solving for the control that cancels this slope leaves the pose error as an argument. Each step of the Riccati recursion thus gives a feedback law for the time remaining until docking.

### Steady-state pose covariance from a trilinear Lyapunov solve

For a vessel holding station in gusts [[notebook](../examples/estimation/pose_diffusion/station_keeping.ipynb)], the unknown is the covariance of the pose itself. Gusts add covariance at a rate `noise`, while a stabilizing controller acts on the pose error through a linear map `dynamics`. At equilibrium the two contributions to the rate of change of covariance cancel.

A covariance can be expanded in dyads of twists. Each dyad takes a measurement line, pairs it with one twist and scales the other twist by the result. The controller acts on both twists, giving two terms in the rate of change.

```python
lyapunov = dynamics(Twist) * (Twist & Line) + Twist * (dynamics(Twist) & Line)  # [...] Bivector+ <- (Bivector+, Bivector+, Antibivector-)
steady = lyapunov.lstsq(-noise)(Line.dual())                                    # [...] Bivector+ <- Antibivector-
```

Because the readout line is common to the drift rate and the noise rate, matching that argument in the solve determines the coefficients of the twist dyads. Applying the result to `Line.dual()` expresses the stationary covariance as a map from measurement lines to twists.

## Appendix: coupled systems

Two sets of unknowns can be coupled even when the equations within each set are independent. Solving for one set as a function of the other gives a smaller system, the Schur complement. Its couplings can be read directly from the response map.

### Shared landmarks

In multiview reconstruction [[notebook](../examples/estimation/multiview/multiview_reconstruction.ipynb)], a camera pulls the uncertainty of a pixel back into the scene through its adjugate [[chapter](adjugate.md)]. Adding the resulting sight cones across cameras gives one quadric per landmark. The centre of that quadric is the triangulated position.

For `L` landmarks and `C` cameras, the joint update [[code](../examples/estimation/multiview/core.py#L128)] expresses landmark and camera motion in the same frame. A camera twist moves the apparent landmark by a commutator. A displacement of the landmark itself is a weightless direction, transformed into the camera frame by the inverse pose.

```python
camera_motion = -Twist.commutator(local_centres)                             # [L, C] Antivector- <- Bivector+
point_motion = poses << Direction                                            # [C] Antivector- <- Antivector-
point_curvature = (weighted_cones(point_motion) & point_motion).sum(axis=1)  # [L] Scalar+ <- (Antivector-, Antivector-)
cross_curvature = weighted_cones(camera_motion) & point_motion               # [L, C] Scalar+ <- (Bivector+, Antivector-)
```

The weighted cones account for the depth of each landmark. Summing over cameras gives the curvature for each landmark, while keeping both indices on the mixed term separates each landmark and camera.

Turning one camera shifts the best position of any landmark it shares with another camera. Evaluating the second camera's mixed curvature on the response to the first gives the coupling between them.

```python
response = point_curvature[:, None].solve(cross_curvature)                      # [L, C] Antivector- <- Bivector+
compliance = cross_curvature[:, :, None](Twist, response[:, None]).sum(axis=0)  # [C, C] Scalar+ <- (Bivector+, Bivector+)
```

Subtracting `compliance` from the fixed-landmark curvature leaves the camera curvature after the landmarks have adjusted, with each shared landmark contributing to the sum. The two camera indices belong to the two arguments of a single bilinear field map [[chapter](fields.md)].

### A floating robot

The same elimination occurs in the dynamics of an articulated robot [[notebook](../examples/mechanics/articulated/articulated.ipynb)]. The motion of each link depends on the motion of the torso and on the joint speeds along the path from the torso to that link. A free torso can recoil when a limb moves.

The block `root_block` maps torso motion to its contribution to total momentum. The adjugate [[chapter](adjugate.md)] of the coupling maps joint speeds to their contribution to the same momentum. At fixed total momentum the torso has to compensate for a change in the joint speeds.

```python
response = root_block.solve(coupling.adjugate())       # Bivector+ <- Scalar+[E]
reduced = joint_block.to_dense() - coupling(response)  # Antiscalar-[E] <- Scalar+[E]
```

The response determines the torso motion to subtract for any combination of the `E` joint speeds. Substituting it into the joint equations gives the inertia felt at the joints when the torso is free to move.

## Appendix: rotations, translations and homogeneous scale

The choice of space in which to solve an equation can enforce a geometric constraint or remove a redundant degree of freedom. Rotations and homogeneous points illustrate two different ways of doing this.

### Proper rotations on a rotor subspace

In surface deformation [[notebook](../examples/surfaces/arap/arap.ipynb)], each vertex needs a rotation that best aligns its incident edges with their deformed counterparts. For a single pair of edges, the alignment score is the inner product of the deformed edge with the rotated original edge.

The rotor acts on both sides of the original edge, so the score is quadratic in the rotor. Summing over the incident edges gives one quadratic score per vertex whose largest eigenvalue maximizes alignment on the unit sphere of rotor coefficients.

In three-dimensional Euclidean space every unit even multivector represents a proper rotation. The corresponding eigenvector therefore gives a rotation directly, even when a reflection would have aligned the edges better.

### Point-cloud registration

Fitting a rigid motion to two point clouds [[notebook](../examples/geometry/registration/registration.ipynb)] also requires a translation. For each corresponding pair of points, a motor that carries the source onto the target satisfies `target * motor == motor * source`. The difference between the two sides is linear in the unknown motor.

```python
residual = target * Motor - Motor * source             # [...] Odd- <- Even+
bulk = residual.scalar_norm_squared()                  # [...] Scalar+ <- (Even+, Even+)
weight = residual.dual().scalar_norm_squared()         # [...] Scalar+ <- (Even+, Even+)
misfit = (bulk + weight).sum(axis=0)                   # [] Scalar+ <- (Even+, Even+)
values, motors = misfit.eigh()                         # [4] Scalar+, [4] Even+
```

The two terms in the cost count all coefficients of the residual, including those with zero metric weight. The normalization of the motor plays a different role. In projective geometric algebra the canonical metric measures the rotational part of the motor and gives zero weight to the ideal part that carries translation.

For any fixed rotational part, the remaining coefficients can adjust to minimize the cost without changing the normalization. Eliminating them leaves a smaller eigenproblem for the rotation, and recovering them for the lowest mode gives the accompanying translation.

### Homogeneous points and their displacements

A finite point in projective geometry has many representatives because multiplying its coordinates by any nonzero scalar leaves the point unchanged. In a linear solve for the point itself, one extra condition can fix this scale.

In triangulation [[notebook](../examples/estimation/multiview/multiview_reconstruction.ipynb)], `splats` maps each trial point to its polar plane in the quadric formed by adding the sight cones. At the centre the spatial slope vanishes, so the polar plane is proportional to the plane at infinity `w`. When the sight lines intersect exactly the polar plane there vanishes. Adding a term that acts only on the homogeneous weight gives an invertible system for a uniquely located landmark.

```python
centres = (splats + w * (w & Point)).solve(w).normalized()  # [L] Antivector-
```

During a joint update the unknown is a change in position. The difference between two points of unit weight has weight zero. Restricting the update to these directions keeps the weight fixed throughout the iteration and leaves only the physical coordinates of the landmark to solve for.

## Companion documents

- [Extensors through multiple lenses](multiple_lenses.md): multilinear maps built by partial application of geometric-algebra products.
- [Complementarity](complementarity.md): the metric-free regressive pairing and duality maps across geometry, mechanics and estimation.
- [The adjugate](adjugate.md): metric-free map reversal across the regressive pairing contrasted with the metric adjoint and matrix transpose.
- [Fields and field maps](fields.md): coupled site axes, field operators and global adjugates that lift linear-algebra operations across collections.
- [Algebraic unification](frameworks.md): containment relationships between geometric algebra, linear algebra, tensors and exterior forms.
- [Extensors and tensors](extensors_and_tensors.md): finite-dimensional equivalence alongside the software and pedagogical divide between extensors and tensors.
- [Extensors and common practice](common_practice.md): domain-by-domain comparisons between conventional coordinate formulations and extensor models.
- `numga` reference and tutorials: [unary maps](../docs/extensor_syntax.md#unary-maps), [bilinear and quadratic forms](../docs/extensor_syntax.md#bilinear-and-quadratic-forms), [fields and field maps](../docs/fields.md#dense-field-maps-and-linear-algebra), [conventions](../docs/conventions.md#maps), [solving](../tutorial/extensors/07-solving.md), [eigenvalues and singular values](../tutorial/extensors/11-eigenvalues-and-singular-values.md) and [trace and contraction](../tutorial/extensors/12-trace-and-contraction.md).
