# Internals

This document explains how numga represents types and extensors, compiles algebraic expressions into cached symbolic tables and backend contractions, dispatches extension methods, and supports sparse and compact custom storage. Public APIs live in [Extensor syntax and methods](extensor_syntax.md), [Fields and field maps](fields.md) and [WebGPU shaders and rendering](rendering.md), and [An introduction to extensors](extensors.md) tours applications.

Core algebraic products and versor actions are built from types as exact tables before any numerical array arrives, cached per signature, and evaluated on NumPy, JAX or PyTorch arrays. In `Algebra("x+y+")`, the 2D rotor-vector sandwich `Rotor >> Vector` builds an exact arity-3 table over `(out_vector, left_rotor, vector, right_rotor)`. Its formula expands each output blade before a single float is allocated. Each signed coefficient sits at the corresponding entry of the four-axis kernel, such as `-1` for `- a0[xy] * a1[x] * a2[xy]` at index `[0, 1, 0, 1]`:

```python
import numpy as np
from numga import Algebra, NumpyContext

ga = Algebra("x+y+")
Q, V = ga.subspace.even(), ga.subspace.vector()
Rotor, Vector = ga.gatype.rotor(), ga.gatype.vector()       # Even+, Vector+

# The 2D rotor-vector sandwich r * v * ~r has three inputs: left rotor, vector, right rotor.
sandwich = Rotor >> Vector                                  # Vector+ <- (Even+, Vector+, Even+)
assert sandwich.arity == 3 and sandwich.axes == (V, Q, V, Q)
print(sandwich.formula())
print(sandwich.kernel.values)
```

```text
out[x] = a0[1] * a1[x] * a2[1] + a0[1] * a1[y] * a2[xy] - a0[xy] * a1[x] * a2[xy] + a0[xy] * a1[y] * a2[1]
out[y] = - a0[1] * a1[x] * a2[xy] + a0[1] * a1[y] * a2[1] - a0[xy] * a1[x] * a2[1] - a0[xy] * a1[y] * a2[xy]
[[[[ 1  0]
   [ 0  1]]

  [[ 0 -1]
   [ 1  0]]]


 [[[ 0 -1]
   [ 1  0]]

  [[-1  0]
   [ 0 -1]]]]
```

Binding one concrete rotor `r` into input positions `0` and `2` contracts the rotor's share of the arithmetic once, producing a reusable `2 x 2` map on vectors that matches direct `r >> vectors` across a batch:

```python
mv = NumpyContext(ga).multivector
r = mv.rotor([np.cos(0.3), np.sin(0.3)])                    # [] Even+
rotation = r >> Vector                                      # [] Vector+ <- Vector+
n_vectors = 10_000
vectors = mv.vector(np.random.default_rng(0).normal(size=(n_vectors, 2)))  # [n_vectors] Vector+
assert np.allclose(rotation(vectors).kernel, (r >> vectors).kernel)
print(np.round(rotation.kernel, 8))
```

```text
[[ 0.82533561  0.56464247]
 [-0.56464247  0.82533561]]
```

## Types and memory layout

An ordinary dense `Extensor` stores three attributes (`_context`, `_gatype`, `_kernel`): a backend `Context`, a structural `GAType`, and a coefficient kernel.

A `SubSpace` is an ordered tuple of blade bitmasks paired with per-blade `+1` or `-1` signs; a blade's position in that tuple is its coefficient index. In `Algebra("x+y+")` ([Extensor syntax and methods](extensor_syntax.md#setup-contexts-and-inspection)), each generator carries its metric sign (`+`, `-`, or `0`). The generators `x` and `y` have bitmasks `1` and `2`, giving the full basis masks `0` (`1`), `1` (`x`), `2` (`y`), and `3` (`xy`). Grade followed by ascending bitmask is the fallback order when an algebra declares no default layout, while explicit layouts and stock algebras such as `PGA3D` preserve their chosen blade order and signs. A cyclic spelling such as `zx` carries the same bitmask as `xz` with sign `-1`, which is a basis sign convention independent of intrinsic or extrinsic orientation.

A `GAType` describes a whole extensor across all of its axes, output first:

* `subspaces`: one `SubSpace` per axis (`(Output,)` for arity `0`, `(Output, Input1, ..., Inputn)` for maps).
* `orientations`: one `Orientation` (`extrinsic` `+` or `intrinsic` `-`) per axis, distinguishing geometric kinds that share the same blades ([Orientation in numga](orientation.md)).
* `fields`: `(axis, sites)` pairs marking axes that range over coupled sites as well as blades ([Fields and field maps](fields.md)).
* `traits`: certified algebraic facts on the type, such as `Versor`, `ReverseProductOne`, `Blade` or `CoefficientOrthogonal`.

In the kernel, leading batch axes come first, followed by one site axis per entry in `gatype.fields` (in axis order), followed by one blade axis per entry in `gatype.subspaces` (output first):

```text
nullary      [batch..., O]
unary map    [batch..., O, I]
n-ary map    [batch..., O, I1, ..., In]
field map    [batch..., sites..., O, I1, ..., In]
```

`shape` and `ndim` count batch axes only, while `structural_shape` holds `(sites..., O, I1, ..., In)`. Indexing, `reshape`, `sum`, `stack` and `at[...].set` address batch axes and cannot slice into `structural_shape`. Nothing in the array layout carries a metric: applying a site-free unary map to a value contracts `"...oi,...i->...o"` (`matmul` for unary calls and compositions, `einsum` for higher arities).

Traits on constructed values (`mv.rotor(values)`) are trusted assertions rather than runtime numerical checks, and methods dispatch on them directly (`mv.rotor(values).inverse()` returns the reverse without inspecting coefficients). Values of unknown provenance enter as plain types (`mv.even(values)`) and acquire certified traits through operations that establish them (`mv.even(values).normalized()`).

**Cross-algebra inclusion.** `context.include_from_algebra(value)` embeds values from another algebra whose active generators appear in `context.algebra` with matching names and metric squares, caching the permutation and sign plan per `(source_gatype, context.algebra.gatype)`. Extrinsic axes keep their blade names while intrinsic axes keep their unit-volume complements, so GPU renderers can bring spatial or spacetime elements directly into a projective camera algebra without losing orientation or joins.

## Exact operators and binding

### Exact symbolic tables

Primitive algebraic operations (geometric product, wedge, regressive product, inner product, reverse, involute, dual and subspace cast) live as `Extensor`s in the algebra's `ExactContext` (`ga.exact`). Each is built once per input `GAType` signature on `ga.operator` and cached on the algebra. On primitive blade products, its `SymbolicKernel` stores signed `int8` entries (`-1`, `0`, `+1`); composed or scaled symbolic kernels can widen to `int64` or floating coefficients. Orientation rules, such as the reflection sign on intrinsic elements in `>>` and same-orientation `dot` checks, enter when `ga.operator` constructs the table, so every composed extensor transforms equivariantly without basis-dependent conventions.

Higher-arity exact tables are built by binding exact tables together. In `Algebra("x+y+")`, `Rotor >> Vector` composes `Rotor * Vector`, `Vector * Rotor` and `Rotor.reverse()`. The general sandwich in `numga/operator/factory.py` also symmetrizes the two versor inputs, drops cancelled output blades, and applies parity and orientation signs:

```python
reverse = Rotor.reverse()                                   # Even+ <- Even+
left = Rotor * Vector                                       # Vector+ <- (Even+, Vector+)
right = Vector * Rotor                                      # Vector+ <- (Vector+, Even+)
# Bind left into right's first input (Vector+) and reverse into right's second input (Even+).
composed = right.bind({0: left, 1: reverse})                # Vector+ <- (Even+, Vector+, Even+)
assert composed.kernel == sandwich.kernel

# In floating-point coefficients, those two exact binds are two tensor contractions.
right_reverse = np.einsum("ijk,kl->ijl", right.kernel.materialize(), reverse.kernel.materialize())
table = np.einsum("ijk,jlm->ilmk", right_reverse, left.kernel.materialize())
assert np.array_equal(table, sandwich.kernel.materialize())
```

An exact map's `.solve()` never calls a numerical solver on repeated uses. `SymbolicKernel.inverse()` rounds a numerical inverse to `int64`, verifies `values @ candidate == I` exactly (raising `LinAlgError` if singular or non-integer), and caches the result on the `SymbolicKernel`. Because regressive pairings of complementary blades and orthonormal metric pairings invert to signed permutations, `T.adjugate()` (using both regressive pairings) and `(Vector | Vector).solve(...)` reduce to constant contractions against signed permutations.

### Binding plans and field-axis binding

`bind` is the single composition primitive. Static `GAType`s, bound positions, and repeated nullary object identities determine everything except the array arithmetic inside a cached `BindingPlan` (`numga/binding.py`).

For each bound input, three lossless alignments apply implicitly: an identical subspace, identical blades in another order or sign convention (via a signed permutation), and a blade subset embedded with structural zeros. Dropping blades or partial overlaps raise an error unless written explicitly with `.cast(...)`.

Passing the same nullary Python object to two inputs records an equality group, as `r >> v` passes `r` to both versor inputs (repeated maps do not form an equality group). On a certified versor sandwich, `BindingPlan` uses that equality group to narrow the output subspace to the passenger's grades before contraction. In Euclidean signatures, it also certifies `CoefficientOrthogonal` on `r >> Vector` so `rotation.inverse()` transposes, without applying to mixed-signature boosts or projective motors. Numerical zeros in a float array never narrow a type.

When a dense extensor carries field axes (`gatype.fields`), `bind_fields` (`numga/extensor/fields.py`) treats site axes as labelled trailing batch axes. Binding a field `[sites, I]` into a site-free blade map `[O, I]` acts site by site (`-> [sites, O]`). Binding it into a coupled field map `[out_sites, in_sites, O, I]` contracts the paired site label inside the backend's `einsum` call (`-> [out_sites, O]`) without materializing per-site-pair intermediates.

## Method dispatch, caching and registration

Methods such as `inverse`, `solve`, `trace`, `eigh` and `exp` are `ExtensionMethod` descriptors on `Extensor` (`numga/extension.py`, `numga/gatype/dispatch.py`) dispatching on operand `GAType`s, separate from full-call kernel execution in `numga/extensor/application.py`.

In `numga/expression.py`, each binary `Product` and `VersorAction` separates symbolic construction from concrete evaluation. When any operand is a `GAType` (`Rotor * v`, `Rotor >> Vector`), it builds on `ga.operator` in `ga.exact` and calls `.bind(...)` for concrete operands. When all operands are concrete values (`a * b`, `r >> v`), it dispatches through a `staged=True` `ExtensionMethod` to a compiled closure (`application`, with a flat-key `unary_application` fast path for arity-1 maps). Dense multi-operand calls (`ordered_binding` in `numga/backend/dense.py`) still choose pairwise contraction order at call time from smallest operand batch product to largest so small operators contract into the table before large batches expand intermediates.

| Layer | Cache owner | Cache key |
| --- | --- | --- |
| Primitive exact tables | `Algebra` (`ga.operator`) | operation name and input `GAType`s |
| `BindingPlan` | `BindingPlan.from_types` | target `GAType`, bound positions with operand `GAType`s, nullary identity groups |
| Method dispatch | `GATypeDispatch` (per `ExtensionMethod` overload) | exact tuple of operand `GAType`s |
| Compiled call closures | binding `Context` (or operand/target `Context` for unary calls) | `(cls, target_type, target_context.key, operand_contexts_and_types, equality_groups)` (flat key for unary calls) |
| Dense contraction steps | `ordered_binding` / `binding_steps` | `(xp, plan)` picks axis order from batch sizes; `(xp, plan, axis_order)` caches steps |
| Materialized exact tables | `SymbolicKernel` (or PyTorch context) | target `dtype` on host, or `(dtype, device)` on PyTorch |
| Cross-algebra inclusion plans | `subalgebra` | `(source_gatype, context.algebra.gatype)` |

### Registering extension methods

`ExtensionMethod.register(...)` supports declarative type patterns, predicate functions, staging and field opt-in, while `ExtensionMethod(...)` declarations enforce orientation rules across all registrations.

Declarative registrations match on algebraic meaning. A concrete `GAType` matches any subtype in that algebra carrying at least its traits in any blade layout, while a `GATypePattern` or `Trait` matches across algebras (such as `Extensor.adjugate.register(GATypePattern.map())` in `numga/extensions/systems.py` or `Extensor.inverse.register(GATypePattern(arity=0))` in `numga/extensions/inverse.py`). More specific registrations win over the general fallbacks they refine.

Predicate registrations take a callable on the full `GAType`s and run in registration order before declarative matches (`position=0` inserts at the front), as in square-map inversion (`numga/extensions/systems.py`). Opt-in closed forms for NumPy in `numga/extensions/optimized.py` (`numga.extensions.optimized.register()`) use predicates matching exact blade `subspaces`, order and signs included, falling through to generic handlers on other layouts without conversion overhead.

Passing `staged=True` runs the registered factory once per `GAType` signature to return a specialized runtime callable. When an operand carries field axes, dispatch checks `fields=True` registrations (`numga/extensions/fields.py`) first, refuses field maps without a matching handler, and otherwise falls back pointwise (`site_by_site`) for nullary fields. Orientation parameters on `ExtensionMethod(name, takes=..., input_orientation=..., output_orientation=...)` enforce rules across every registration, such as `input_orientation=Orientation.extrinsic` on `exp` and `square_root` and `output_orientation=Orientation.extrinsic` on `norm` and `cos`.

`inverse` illustrates layered dispatch: unit versors invert by reversion, `CoefficientOrthogonal` maps by transposition, scalars by reciprocal, square maps by matrix inverse, 5D bivectors and trivectors by closed form, and general multivectors by self-product cancellation or subalgebra linear solve. Every numeric escape (`linalg` calls or direct kernel indexing) stays contained inside its registration and returns a typed `Extensor`.

## Backends and execution

An extensor's `context` determines where coefficients live, which default precision applies, and how contractions execute:

| Context / runtime | Import & optional extra | Default dtype & role |
| --- | --- | --- |
| `ga.exact` (`ExactContext`) | core (`numga`) | exact symbolic tables (`int8` on primitive products), no batch axes |
| `NumpyContext(ga)` | `from numga import NumpyContext` (core; `numga[linalg]` for SciPy) | `float64` NumPy ndarrays; SciPy adds sparse solvers and generalized pencils |
| `JaxContext(ga)` | `from numga.backend.jax import JaxContext` (`numga[jax]`) | `float64` JAX arrays (`jax_enable_x64`, `highest` matmul precision; pass `dtype=np.float32` for GPU grids) |
| `TorchContext(ga)` | `from numga.backend.torch import TorchContext` (`numga[torch]`) | `float32` PyTorch tensors on `device="cpu"`, supporting CUDA and `autograd` |
| WebGPU (`Shader`) | `from numga.wgsl import Shader` (`numga[wgpu]`) | compiled WGSL compute and render shaders ([Custom WGSL shaders](rendering.md#custom-wgsl-shaders)) |

Expressions containing bare `GAType`s start in `ga.exact` and promote to the first array-backed operand's context, materializing each `SymbolicKernel` once per `dtype` on host (or per `(dtype, device)` on PyTorch). When compatible array contexts of the same algebra meet, JAX and PyTorch operands take precedence over NumPy host constants.

Backend array operations run through `context.xp`, a NumPy-shaped namespace supplied directly by NumPy and JAX. On PyTorch, `TorchNamespace` (`numga/backend/torch.py`) adapts spellings such as `axis` to `dim` and `concatenate` to `cat` and maps `torch.linalg.LinAlgError` to NumPy's `LinAlgError`. Generalized eigenproblems with a singular metric use SciPy's QZ solver on NumPy, whereas symmetric form eigenproblems with an exact positive-semidefinite metric partner (such as forms on `PGA3D` motors) reduce via Schur elimination on every backend (`numga/extensions/forms.py`).

In `JaxContext`, `Extensor` is registered as a JAX pytree with `_kernel` as its single leaf and `(gatype, context.key)` as static metadata, rebuilding the context from `context.key` on exit so mutable caches are never hashed by the tracer. Inside `jax.jit`, the exact multiplication table enters as a closed-over constant rather than a traced argument:

```python
import jax
from numga.backend.jax import JaxContext

jr = JaxContext(ga, dtype=np.float32).multivector.rotor([np.cos(0.3), np.sin(0.3)])
jaxpr = str(jax.make_jaxpr(lambda r: r >> Vector)(jr))
assert "f32[2,2,2,2]" in jaxpr and "dot_general" in jaxpr
```

The traced jaxpr takes only the `f32[2]` rotor as an argument, while the `f32[2,2,2,2]` sandwich table appears as a closed-over constant contracted through `dot_general`.

### Dense contraction and polynomial unrolling

For site-free extensors, multiplication tables are stored dense, staying compact up to five dimensions. One of the largest common tables is the 5D CGA versor-trivector sandwich (`(10, 16, 10, 16)`, `25,600` `int8` entries, `1,600` nonzero terms after versor-input symmetrization). Array contexts also accept `execution="sparse"`, which unrolls only the nonzero polynomial terms on exact targets while computed maps stay dense. `sandwich.to_python()` prints that expanded polynomial:

```python
print(sandwich.to_python())
```

```text
def apply(a0, a1, a2):
    return [
        a0[0] * a1[0] * a2[0] + a0[0] * a1[1] * a2[1] - a0[1] * a1[0] * a2[1] + a0[1] * a1[1] * a2[0],
        - a0[0] * a1[0] * a2[1] + a0[0] * a1[1] * a2[0] - a0[1] * a1[0] * a2[0] - a0[1] * a1[1] * a2[1],
    ]
```

Dense contraction is the default and has identical semantics. On an eager backend such as NumPy, where no compiler fuses scalar terms, `execution="sparse"` runs each unrolled term as a separate array operation, so dense BLAS and `einsum` avoid repeated traversals. Under JAX and XLA, compiler fusion lets `execution="sparse"` compete on smaller expressions such as 4D vectors, whereas larger sandwiches such as 5D CGA trivectors expand many scalar terms and raise both compilation and runtime cost.

Warm calls pay a fixed Python dispatch lookup plus array arithmetic, independent of batch size, so batching amortizes dispatch cost. On a single element, splitting an operation into map construction plus application pays two dispatched calls compared with a direct sandwich. A direct `PGA3D` versor-point sandwich can therefore compete with a `4 x 4` matrix multiply on single elements ([look-ma-no-matrices](#ref-look-ma)). Across a batch, prebuilding `versor >> Trivector` (`10 x 10 = 100` multiply-adds per element vs. `1,600` direct terms in 5D CGA) amortizes construction and cuts per-element arithmetic. [benchmarks/motor_map.py](../benchmarks/motor_map.py) compares direct sandwiches against prebuilt maps across batch sizes and dense vs. sparse-exact execution on NumPy and JAX.

## Sparse site storage and custom representations

Not every extensor stores a dense `[sites..., O, I...]` array. Two mechanisms bypass dense storage while preserving the algebraic interface.

### Sparse site storage

`Sparse` and `SparseExtensor` (`numga/sparse/`, public operations in [Sparse storage](fields.md#sparse-storage-sparse-and-sparseextensor)) store sparse site couplings as `cells` of shape `[..., n_couplings]` alongside `rows`, `columns` and `shape == (output_sites, input_sites)`, summing duplicate `(row, column)` entries into canonical sorted order at construction. Cells hold either typed `Extensor` batches or algebra-free NumPy number arrays that promote to extrinsic scalars when they meet an algebra.

On the NumPy/SciPy path (`numga[linalg]`), sparse linear solves and eigensolves assemble block-COO matrices over `(sites * blades)` and convert them to CSC (`tocsc()`). Direct `solve` caches per-batch SciPy `splu` factors in `self.factors` on the first call, while `lstsq` runs iterative `lsqr` and `eigh` runs shift-invert `eigsh` near zero.

### Compact structured extensors

A custom `Extensor` subclass can avoid storing a dense `_kernel` unless generic code requests it, overriding `__call__` and specialized methods directly on compact arrays. It rebuilds `_kernel` on demand for generic operations and overrides `_from_prepared_kernel` so derived results return ordinary `Extensor`s.

`PrincipalInertiaPGA3` in `numga/extensions/optimized.py` (for NumPy, usable via `principal_inertia_pga3` without calling `optimized.register()`) stores a principal-frame rigid-body inertia (`Antibivector- <- Bivector+` in `PGA3D`) as four numbers: one mass and three principal moments. Calling and inverting operate directly on those four numbers, while generic operations such as `bind` fall back to the rebuilt dense kernel:

```python
from numga.algebras import PGA3D
from numga.extensions.optimized import principal_inertia_pga3

mv3 = NumpyContext(PGA3D).multivector
inertia = principal_inertia_pga3(
    mv3.scalar([2.0]), mv3.bivector([3.0, 4.0, 5.0, 0.0, 0.0, 0.0]),
)                                                           # [] Antibivector- <- Bivector+
rate = mv3.bivector([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])         # [] Bivector+
# Applying and inverting work directly on the four stored numbers (6 multiplies, 4 reciprocals).
momentum = inertia(rate)                                    # [] Antibivector-
inverse_inertia = inertia.inverse()                         # [] Bivector+ <- Antibivector-
motor = (rate * 0.2).exp()                                  # [] Even+
# Generic binding rebuilds the dense kernel on demand and returns an ordinary Extensor.
transported = motor >> inertia.bind({0: motor << PGA3D.gatype.bivector()})  # [] Antibivector- <- Bivector+
```

## References

* <a id="ref-look-ma"></a>**[look-ma-no-matrices]** Steven De Keninck, *Look Ma, No Matrices!* [Link](https://enkimute.github.io/LookMaNoMatrices/)
