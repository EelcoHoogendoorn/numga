"""A map's trace pairs its output with an input of the same space; forms need a metric."""

import numpy as np
import pytest

from numga import Algebra, NumpyContext
from numga.algebras import STA


def random_map(mv, basis, space, rng):
    """A map space <- space from dyads; the input pairing uses complements only."""
    n = basis.shape[0]
    return (basis[:, None] * (basis[None, :].dual() & space) * rng.normal(size=(n, n))).sum(axis=0).sum(axis=0)


@pytest.mark.parametrize("signature", ["x+y+z+", "t+x-y-z-", "x+y+z+w0", "x+y+z+p+n-"])
def test_trace_is_the_exterior_contraction(signature):
    """`f.trace() == ((basis.dual() & f(basis)) / (basis.dual() & basis)).sum(axis=0)`: the
    regressive product and complements alone, which holds in degenerate signatures where no
    reciprocal frame exists."""
    ga = Algebra(signature)
    mv = NumpyContext(ga).multivector
    vector = ga.gatype.vector()
    basis = mv.vector(np.eye(len(ga.subspace.vector())))
    f = random_map(mv, basis, vector, np.random.default_rng(0))
    complements = basis.dual()
    exterior = ((complements & f(basis)) / (complements & basis)).sum(axis=0)
    np.testing.assert_allclose(f.trace().kernel, exterior.kernel, atol=1e-12)


def test_trace_is_invariant_under_any_change_of_basis():
    ga = STA
    mv = NumpyContext(ga).multivector
    bivector = ga.gatype.bivector()
    basis = mv.bivector(np.eye(6))
    rng = np.random.default_rng(1)
    f, change = random_map(mv, basis, bivector, rng), random_map(mv, basis, bivector, rng)
    np.testing.assert_allclose(change(f(change.inverse())).trace().kernel, f.trace().kernel, atol=1e-10)


def test_trace_rejects_a_axis_spanning_part_of_the_output():
    ga = Algebra("x+y+z+p+n-")
    mv = NumpyContext(ga).multivector
    direction = ga.gatype.from_blades("x y z")
    partial = mv.vector(np.eye(5))[0] * (mv.x | direction)                  # Vector <- Direction
    with pytest.raises(TypeError):
        partial.trace()


def test_metric_raised_trace_and_relative_det_are_frame_independent():
    """A form's trace and determinant exist relative to a metric, and survive a boost."""
    pytest.importorskip("scipy")
    ga = STA
    mv = NumpyContext(ga).multivector
    vector = ga.gatype.vector()
    t, x, y, z = mv.vector(np.eye(4))
    basis = mv.vector(np.eye(4))
    symmetric = (lambda a: a + a.T)(np.random.default_rng(2).normal(size=(4, 4)))
    form = ((basis[:, None] | vector) * (basis[None, :] | vector) * symmetric).sum(axis=0).sum(axis=0)
    metric = vector | vector
    boost = ((x ^ t) * 0.4).exp()
    boosted = form(boost >> vector, boost >> vector)
    np.testing.assert_allclose(metric.solve(boosted).trace().kernel, metric.solve(form).trace().kernel, atol=1e-10)
    np.testing.assert_allclose(boosted.det(metric).kernel, form.det(metric).kernel, atol=1e-10)


@pytest.mark.parametrize("signature", ["x+y+", "x+y+z+", "t+x-y-z-", "x+y+z+w0"])
def test_pairing_the_output_is_lifting_the_map_to_a_form(signature):
    """`trace` on the output is the trace of the map met with its complement, read with the extrinsic
    factor first, and `contract` on the output is the same trace: the pairing and its inverse cancel,
    so neither needs an inverse metric, and both hold in degenerate signatures."""
    ga = Algebra(signature)
    mv = NumpyContext(ga).multivector
    vector, antivector = ga.gatype.vector(), ga.gatype.antivector()
    basis = mv.vector(np.eye(len(ga.subspace.vector())))
    f = random_map(mv, basis, vector, np.random.default_rng(3))
    np.testing.assert_allclose((f & antivector).trace().kernel, f.trace().kernel, atol=1e-12)
    np.testing.assert_allclose(f.contract().kernel, f.trace().kernel, atol=1e-12)


@pytest.mark.parametrize("signature", ["x+y+", "x+y+z+", "t+x-y-z-", "x+y+z+w0"])
def test_the_trace_of_a_form_reads_its_two_inputs_extrinsic_first_in_either_order(signature):
    """Two inputs of complementary spaces and opposite orientations pair with the extrinsic factor
    first, so a form traces the same with its inputs in either order, in every dimension; the lift
    `a & f(v)`, which reads the intrinsic factor first, carries the swap sign of the pairing,
    `(-1) ** (n - 1)` on vectors."""
    ga = Algebra(signature)
    context = NumpyContext(ga)
    scalar, vector, antivector = ga.gatype.scalar(), ga.gatype.vector(), ga.gatype.antivector()
    n = ga.n_dimensions
    coefficients = np.random.default_rng(6).normal(size=(1, n, n))
    form = context.extensor(ga.gatype((scalar, vector, antivector)), coefficients)
    reordered = context.extensor(ga.gatype((scalar, antivector, vector)), coefficients.transpose(0, 2, 1))
    np.testing.assert_allclose(reordered.trace().kernel, form.trace().kernel, atol=1e-12)
    f = random_map(context.multivector, context.multivector.vector(np.eye(n)), vector, np.random.default_rng(7))
    np.testing.assert_allclose((antivector & f).trace().kernel, (-1) ** (n - 1) * f.trace().kernel, atol=1e-12)


@pytest.mark.parametrize("signature", ["x+y+", "x+y+z+", "t+x-y-z-"])
def test_contracting_the_output_is_the_inner_product_lift(signature):
    ga = Algebra(signature)
    mv = NumpyContext(ga).multivector
    vector = ga.gatype.vector()
    basis = mv.vector(np.eye(len(ga.subspace.vector())))
    f = random_map(mv, basis, vector, np.random.default_rng(4))
    np.testing.assert_allclose((vector | f).contract().kernel, f.contract().kernel, atol=1e-12)


def test_unique_pair_infers_without_slots_and_positional_slots_disambiguate():
    """Omitting arguments binds the unique valid contraction pair across any arity, while ambiguous
    multilinear maps name kept inputs with their `GAType` and paired slots with `...`."""
    ga = Algebra("x+y+z+")
    mv = NumpyContext(ga).multivector
    vector, bivector, antivector = ga.gatype.vector(), ga.gatype.bivector(), ga.gatype.antivector()
    f = random_map(mv, mv.vector(np.eye(3)), vector, np.random.default_rng(5))

    # A bilinear form and a mixed-output product each carry one valid pair, so no slots are needed.
    np.testing.assert_allclose((vector | f).contract().kernel, (vector | f).contract(..., ...).kernel, atol=1e-12)
    np.testing.assert_allclose(f.trace().kernel, f.trace(...).kernel, atol=1e-12)
    np.testing.assert_allclose((vector * f).contract().kernel, (vector * f).contract(..., ...).kernel, atol=1e-12)

    # Orientation distinguishes Bivector+ from Point- (antivector) in 3D, leaving one natural incidence pair.
    plane_to_point = f(antivector.dual())                                      # Vector+ <- Antivector-
    curl = (vector ^ plane_to_point)                                           # Bivector+ <- (Vector+, Antivector-)
    np.testing.assert_allclose(curl.trace().kernel, curl.trace(..., ...).kernel, atol=1e-12)

    # Ambiguous maps refuse 0-arg calls and select output-input (one `...`) or input-input (two `...`).
    ambiguous_contract = vector * (mv.x | f)                                   # Vector+ <- (Vector+, Vector+)
    with pytest.raises(TypeError):
        ambiguous_contract.contract()
    # Pairing output against slot 1 traces the outer vector factor (dim = 3), leaving slot 2 open.
    np.testing.assert_allclose(
        ambiguous_contract.contract(..., vector)(mv.y).kernel, (3 * (mv.x | f(mv.y))).kernel, atol=1e-12
    )
    # Pairing output against slot 2 feeds the outer vector straight into f, leaving slot 1 open.
    np.testing.assert_allclose(
        ambiguous_contract.contract(vector, ...)(mv.y).kernel, (mv.x | f(mv.y)).kernel, atol=1e-12
    )
    # Contracting both inputs sums e_k * (x | f(e_k)) across an orthonormal basis.
    basis = mv.vector(np.eye(3))
    np.testing.assert_allclose(
        ambiguous_contract.contract(..., ...).kernel,
        (basis * (mv.x | f(basis))).sum(axis=0).kernel,
        atol=1e-12,
    )

    # Killing form: one `...` pairs the output against slot 3 while keeping slots 1 and 2 open.
    ad = bivector.commutator(bivector.commutator(bivector))                    # Bivector+ <- (Bivector+, Bivector+, Bivector+)
    with pytest.raises(TypeError):
        ad.trace()
    killing = ad.trace(bivector, bivector, ...)
    assert not (killing - 2 * (bivector | bivector)).kernel.output_nonzero_indices()

    # Scalar output rejects one `...`; wrong types, wrong orientations, wrong counts, and ints are refused.
    with pytest.raises(TypeError):
        (vector | f).contract(vector, ...)
    with pytest.raises(TypeError):
        (vector | f).contract(1, 2)
    with pytest.raises(TypeError):
        ad.trace(vector, bivector, ...)
    with pytest.raises(TypeError):
        ad.trace(antivector, bivector, ...)
    with pytest.raises(TypeError):
        ad.trace(bivector, ...)
    with pytest.raises(TypeError):
        ad.trace(..., ..., ...)
    with pytest.raises(TypeError):
        ad.trace(bivector, bivector, bivector)
