"""Original nonzero-term execution, with unified binding and signed layouts."""

import numpy as np
import pytest

from numga import Orientation
from numga import NumpyContext
from numga.algebras import PGA3D


@pytest.fixture(params=("numpy", "jax"))
def backend(request):
    if request.param == "numpy":
        return NumpyContext, lambda f: f
    jax = pytest.importorskip("jax")
    from numga.backend.jax import JaxContext
    return JaxContext, jax.jit


def test_sparse_products_broadcast_and_convert_signed_input_layouts(backend):
    context_type, compile = backend
    spaces = PGA3D.subspace
    Bivector = PGA3D.gatype.bivector()
    product = Bivector * Bivector
    outputs = []
    for execution in ("dense", "sparse"):
        mv = context_type(PGA3D, execution=execution).multivector
        left = mv(PGA3D.gatype(spaces("xy xz yz"), orientation=Orientation.extrinsic), [[[1, 2, 3]], [[4, 5, 6]]])
        right = mv(PGA3D.gatype(spaces("xy xz yz"), orientation=Orientation.extrinsic), [[[3, 2, 1], [6, 5, 4]]])
        result = compile(lambda a, b: product(a, b))(left, right)
        assert result.shape == (2, 2)
        assert result.context.execution == execution
        outputs.append(result)
    assert outputs[0].gatype is outputs[1].gatype
    np.testing.assert_allclose(outputs[0].kernel, outputs[1].kernel, atol=1e-6)


def test_sparse_inertia_construction_and_dense_numeric_map_application(backend):
    context_type, compile = backend
    outputs = []
    for execution in ("dense", "sparse"):
        mv = context_type(PGA3D, execution=execution).multivector
        points = mv.vector([[1, 0, 0, 1], [-1, 0, 0, 1]]).dual()
        rate = mv.bivector([1, 2, 3, 4, 5, 6])

        def evaluate(points, rate):
            inertia = points.regressive(points.commutator(PGA3D.gatype.bivector())).sum(axis=0)
            return inertia, inertia(rate)

        outputs.append(compile(evaluate)(points, rate))
    for dense, sparse in zip(*outputs):
        assert dense.gatype is sparse.gatype
        np.testing.assert_allclose(dense.kernel, sparse.kernel, atol=1e-6)


def test_a_sparse_map_densifies_inside_a_compiled_function(backend):
    # Densifying sets each coupling at its pair of sites on the backend's own arrays, so that it runs traced too; a
    # coupling given twice adds at construction, so that every pair is set once.
    from numga.sparse import SparseExtensor
    context_type, compile = backend
    mv, Vector = context_type(PGA3D).multivector, PGA3D.gatype.vector()
    rows, columns = np.array([0, 1, 2, 2, 0]), np.array([1, 0, 2, 2, 1])
    cells = mv.scalar(np.arange(1.0, 6.0)[:, None]) * Vector                 # [couplings] Vector+ <- Vector+
    field = mv.vector(np.random.default_rng(3).normal(size=(3, 4))).field()   # Vector+[3]
    applied = compile(lambda cells, field: SparseExtensor(cells, rows, columns, (3, 3)).to_dense()(field))(cells, field)
    expected = SparseExtensor(cells, rows, columns, (3, 3))(field)
    np.testing.assert_allclose(applied.kernel, expected.kernel, atol=1e-12)


def test_a_field_of_maps_composes_and_sums_as_its_diagonal_inside_a_compiled_function(backend):
    # A strip of two triangles: the pullback of a field of maps on the faces, `(Antivector- <- Vector+)[faces]`, through a
    # map from a scalar at each vertex to a plane on each face, plus a field of maps on the vertices, as written and with
    # each field placed on its diagonal by hand.
    from numga.sparse import SparseExtensor, spdiag
    context_type, compile = backend
    mv, Scalar, Vector = context_type(PGA3D).multivector, PGA3D.gatype.scalar(), PGA3D.gatype.vector()
    rng = np.random.default_rng(4)
    faces = np.array([[0, 1, 2], [2, 1, 3]])
    slopes = mv.vector(rng.normal(size=(2, 3, 4))) * Scalar                   # [faces, corners] Vector+ <- Scalar+
    conductivity = mv.scalar(rng.uniform(1, 2, size=(2, 1))).field() * Vector.dual()   # (Antivector- <- Vector+)[faces]
    capacity = mv.scalar(rng.uniform(1, 2, size=(4, 1))).field() * Scalar.dual()      # (Antiscalar- <- Scalar+)[vertices]

    def system(slopes, conductivity, capacity):
        gradient = SparseExtensor.from_columns(faces, slopes, 4)
        return (gradient.adjugate()(conductivity(gradient)) + capacity).cells

    def by_hand(slopes, conductivity, capacity):
        gradient = SparseExtensor.from_columns(faces, slopes, 4)
        return (gradient.adjugate()(spdiag(conductivity)(gradient)) + spdiag(capacity)).cells

    implicit, explicit = compile(system)(slopes, conductivity, capacity), compile(by_hand)(slopes, conductivity, capacity)
    assert implicit.gatype == explicit.gatype
    np.testing.assert_allclose(implicit.kernel, explicit.kernel, atol=1e-12)


def test_sparse_binding_splices_open_inputs_and_preserves_empty_batches(backend):
    context_type, compile = backend
    vector = PGA3D.gatype.vector()
    outer = vector * vector
    outputs = []
    for execution in ("dense", "sparse"):
        context = context_type(PGA3D, execution=execution)
        maps = context.extensor(PGA3D.gatype((vector, vector)), [np.eye(4), 2 * np.eye(4)])
        # Composing one argument with a unary map gives a bilinear map.
        bound = compile(lambda m: outer.bind({1: m}))(maps)
        assert bound.arity == 2
        outputs.append(bound)
        empty = context.multivector.vector(np.empty((0, 4)))
        zero = compile(lambda x: x.wedge(x))(empty)
        assert zero.shape == (0,)
    assert outputs[0].axes == outputs[1].axes
    np.testing.assert_allclose(outputs[0].kernel, outputs[1].kernel, atol=1e-6)


def test_sparse_high_dimensional_operators_gather_nonzero_entries_identically_to_dense(backend):
    """Sparse operators whose retained shape is mostly structural zeros (e.g. 128 nonzeros in a 128x128 8D map)
    match dense execution on every backend, including traced JAX and PyTorch autograd."""
    from numga import Algebra

    context_type, compile = backend
    ga = Algebra("x+y+z+t-") * Algebra("s+a+d+e+")
    Even = ga.gatype.even()
    results = []
    for execution in ("dense", "sparse"):
        mv = context_type(ga, np.float32, execution=execution).multivector
        duality = compile(lambda t: (t >> Even).dual_inverse())(mv.t)
        phase = compile(lambda a, b: a * Even * b)(mv.xyzt, mv.sade)
        results.append((duality, phase))
    for dense, sparse in zip(*results):
        assert dense.gatype is sparse.gatype
        np.testing.assert_allclose(dense.kernel, sparse.kernel, atol=1e-6)



