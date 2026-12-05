"""Sparse extensors: products, reverses, applications and solves match the dense sums they stand for."""

import numpy as np
import pytest

from numga import Algebra, NumpyContext
from numga.sparse import Sparse, SparseExtensor, spdiag


@pytest.fixture(params=["numpy", "jax"])
def context(request):
    algebra = Algebra("x+y+z+")
    if request.param == "jax":
        pytest.importorskip("jax")
        from numga.backend.jax import JaxContext
        return JaxContext(algebra)
    return NumpyContext(algebra)


def random_sparse(context, shape, count, seed):
    rng = np.random.default_rng(seed)
    cells = context.multivector.vector(rng.normal(size=(count, 3)))
    return SparseExtensor(cells, rng.integers(0, shape[0], count), rng.integers(0, shape[1], count), shape)


def dense_product(sparse, field):
    """Element r of the product: the sum of each cell in row r times the element its column names."""
    elements = field.batch()
    return [sum((sparse.cells[k] * elements[sparse.columns[k]] for k in np.flatnonzero(sparse.rows == r)),
                sparse.cells[0] * elements[0] * 0.0) for r in range(sparse.shape[0])]


def test_products_and_cellwise_involutions_match_dense_sums(context):
    mv = context.multivector
    Even = context.algebra.gatype.even()
    rng = np.random.default_rng(0)
    first, second = random_sparse(context, (4, 5), 9, 1), random_sparse(context, (5, 6), 11, 2)
    field = mv.even(rng.normal(size=(6, 4))).field()                          # Even[6]
    product = second * field                                                  # Odd[5]
    for row, expected in enumerate(dense_product(second, field)):
        np.testing.assert_allclose(np.asarray(product.batch()[row].kernel), np.asarray(expected.kernel), atol=1e-5)
    np.testing.assert_allclose(np.asarray(((first * second) * field).kernel), np.asarray((first * (second * field)).kernel), atol=1e-4)
    # Reverse, Clifford conjugate, and dual act cell by cell at every arity without transposing couplings.
    second_map = second * Even                                                # (Odd <- Even)[5 <- 6]
    for sparse_op in (second, second_map):
        assert (~sparse_op).shape == sparse_op.shape
        assert sparse_op.clifford_conjugate().shape == sparse_op.shape
    np.testing.assert_allclose(np.asarray((~second * field).kernel), np.asarray((SparseExtensor(~second.cells, second.rows, second.columns, second.shape) * field).kernel), atol=1e-5)
    np.testing.assert_allclose(np.asarray((~second_map)(field).kernel), np.asarray((~product).kernel), atol=1e-5)
    np.testing.assert_allclose(np.asarray(second_map.clifford_conjugate()(field).kernel), np.asarray(product.clifford_conjugate().kernel), atol=1e-5)
    np.testing.assert_allclose(np.asarray(second_map.dual()(field).kernel), np.asarray(product.dual().kernel), atol=1e-5)
    np.testing.assert_allclose(np.asarray(second_map.dual().dual_inverse()(field).kernel), np.asarray(product.kernel), atol=1e-5)


def test_open_type_cells_apply_solve_and_take_least_squares():
    pytest.importorskip("scipy")
    context = NumpyContext(Algebra("x+y+z+"))
    mv, Vector, Even = context.multivector, context.algebra.gatype.vector(), context.algebra.gatype.even()
    rng = np.random.default_rng(3)
    # A path graph's Laplacian, singular along the constant field.
    count = 6
    boundary = SparseExtensor(
        mv.scalar(np.tile([[-1.0], [1.0]], (count - 1, 1))),
        np.repeat(np.arange(count - 1), 2), np.stack([np.arange(count - 1), np.arange(1, count)], -1).ravel(), (count - 1, count),
    )
    laplacian = boundary.adjugate() * boundary
    field = mv.vector(rng.normal(size=(count, 3))).field()                    # Vector[count]
    np.testing.assert_allclose((laplacian * Vector)(field).kernel, (laplacian * field).kernel, atol=1e-12)
    solved = (laplacian * Vector).lstsq(laplacian * field)
    np.testing.assert_allclose(solved.kernel, (field - field.batch().mean(axis=0)).kernel, atol=1e-10)
    # Regular once a diagonal is added; the solve inverts the product.
    unit = SparseExtensor.from_diagonal(mv.scalar(np.ones((count, 1))).field())
    stiff = laplacian + unit
    np.testing.assert_allclose((stiff * Vector).solve(stiff * field).kernel, field.kernel, atol=1e-12)
    # The least eigenpair of the Laplacian against the identity: the constant field, at zero.
    values, modes = (laplacian * Even).eigh(unit * Even, 1)
    np.testing.assert_allclose(values.to_array(), 0.0, atol=1e-10)
    np.testing.assert_allclose((laplacian * modes[0]).kernel, 0.0, atol=1e-10)


def test_couplings_of_one_pair_sum_exactly():
    # The boundary of a triangle's boundary: the six paths from the face through its edges to its
    # corners meet two at each corner, and cancel there exactly.
    mv = NumpyContext(Algebra("x+y+z+")).multivector
    edges = SparseExtensor.from_columns(np.array([[0, 1], [1, 2], [0, 2]]), mv.scalar(np.tile([[-1.0], [1.0]], (3, 1, 1))), 3)
    face = SparseExtensor.from_columns(np.array([[0, 1, 2]]), mv.scalar([[[1.0], [1.0], [-1.0]]]), 3)
    boundary = face * edges                                                   # [1, 3] Scalar
    assert len(boundary.rows) == 3
    np.testing.assert_array_equal(np.asarray(boundary.cells.kernel), 0.0)
    # Each corner lies on two edges.
    np.testing.assert_array_equal(np.asarray((edges.adjugate() * edges).diagonal().kernel), 2.0)


def test_square_maps_between_other_blades_solve_batched_fields():
    pytest.importorskip("scipy")
    # Cells from twists to lines in the plane: square, between different blades. Fields with a leading
    # batch axis are applied, pulled back and solved one by one in a single call.
    from numga.algebras import PGA2D

    context = NumpyContext(PGA2D)
    mv, Twist, Line = context.multivector, PGA2D.gatype.bivector(), PGA2D.gatype.antibivector()
    rng = np.random.default_rng(4)
    count, fields = 5, 3
    motors = (mv.bivector(rng.normal(size=(count, 2, 3))) * 0.5).exp()          # [count, 2] Motor
    neighbours = np.stack([np.arange(count), (np.arange(count) + 1) % count], -1)   # [count, 2]
    coupling = SparseExtensor.from_columns(neighbours, (motors >> Twist).dual() * np.array([1.0, 0.3]), count)   # [count, count] Line <- Twist
    twists = mv.bivector(rng.normal(size=(fields, count, 3))).field()         # [fields] Twist[count]
    lines = coupling(twists)                                                  # [fields] Line[count]
    for field in range(fields):
        np.testing.assert_allclose(lines[field].kernel, coupling(twists[field]).kernel, atol=1e-12)
    np.testing.assert_allclose(coupling.solve(lines).kernel, twists.kernel, atol=1e-10)
    # The adjugate pulls a field on the outputs' complements back: summed, its pairing with any input
    # field is that of the field with the coupling's output.
    probes = mv.bivector(rng.normal(size=(count, 3))).field()                 # Twist[count]
    pulled = coupling.adjugate()                                                                                 # [count, count] Line <- Twist
    np.testing.assert_allclose(
        (pulled(probes) & twists[0]).batch().sum(axis=-1).kernel, (probes & lines[0]).batch().sum(axis=-1).kernel, atol=1e-10,
    )


def test_the_adjoint_carries_the_scalar_product_summed_over_the_elements():
    context = NumpyContext(Algebra("x+y+z+"))
    mv, Vector = context.multivector, context.algebra.gatype.vector()
    rng = np.random.default_rng(5)
    count = 4
    rotors = (mv.bivector(rng.normal(size=(count, 2, 3))) * 0.5).exp()
    neighbours = np.stack([np.arange(count), (np.arange(count) + 1) % count], -1)
    coupling = SparseExtensor.from_columns(neighbours, (rotors >> Vector) * np.array([1.0, 0.4]), count)
    values, covectors = mv.vector(rng.normal(size=(2, count, 3))).field()     # [2] Vector[count]
    np.testing.assert_allclose(coupling.adjoint()(covectors).scalar_product(values).batch().sum(axis=-1).kernel,
                               covectors.scalar_product(coupling(values)).batch().sum(axis=-1).kernel, atol=1e-12)


def test_leading_axes_hold_separate_maps_of_one_pattern():
    # Each case of a batched sparse extensor acts as that case alone: on fields, in compositions,
    # in solves, also against right sides batched beyond it, and in eigenproblems.
    pytest.importorskip("scipy")
    context = NumpyContext(Algebra("x+y+z+"))
    mv, Vector = context.multivector, context.algebra.gatype.vector()
    rng = np.random.default_rng(3)
    cases, size, count = 3, 5, 9
    rows, columns = rng.integers(0, size, count), rng.integers(0, size, count)
    cells = mv.vector(rng.normal(size=(cases, count, 3)))                      # [cases, count] Vector
    batched = SparseExtensor(cells, rows, columns, (size, size))
    one = [SparseExtensor(cells[case], rows, columns, (size, size)) for case in range(cases)]
    field = mv.vector(rng.normal(size=(size, 3))).field()                       # Vector[size]
    for case in range(cases):
        np.testing.assert_allclose((batched * field)[case].kernel, (one[case] * field).kernel, atol=1e-12)
        np.testing.assert_allclose(((batched * batched) * field)[case].kernel, ((one[case] * one[case]) * field).kernel, atol=1e-12)
    # A diagonally dominant map on vectors per case, solved against two sides for each case.
    diagonal = SparseExtensor.from_diagonal(mv.scalar(np.full((size, 1), 20.0)).field()) * Vector
    system = (batched * Vector).adjoint()(batched * Vector) + diagonal           # [cases] [size, size] Vector <- Vector
    sides = mv.vector(rng.normal(size=(2, cases, size, 3))).field()              # [sides, cases] Vector[size]
    solved = system.solve(sides)                                                 # [sides, cases] Vector[size]
    np.testing.assert_allclose((system(solved) - sides).kernel, 0.0, atol=1e-10)
    values, modes = system.eigh(diagonal, 2)                                     # [cases, 2] Scalar, [cases, 2] Vector[size]
    for case in range(cases):
        alone, _ = SparseExtensor(system.cells[case], system.rows, system.columns, system.shape).eigh(diagonal, 2)
        np.testing.assert_allclose(values[case].kernel, alone.kernel, rtol=1e-8)


def test_a_selection_reads_the_sites_an_index_names():
    context = NumpyContext(Algebra("x+y+z+"))
    rng = np.random.default_rng(6)
    values = context.multivector.vector(rng.normal(size=(2, 5, 3))).field()   # [2] Vector[5]
    index = rng.integers(0, 5, size=(3, 4))                                     # [corners, sites]
    selected = Sparse.selection(index, 5)                      # [3] [4, 5] Scalar
    np.testing.assert_allclose((selected * values[:, None]).batch().kernel, values.batch()[:, index].kernel, atol=0.0)
    np.testing.assert_allclose((selected.sum(axis=0) * values).batch().kernel, values.batch()[:, index].sum(axis=1).kernel, atol=1e-12)
    np.testing.assert_allclose((selected.mean(axis=0) * values).batch().kernel, values.batch()[:, index].mean(axis=1).kernel, atol=1e-12)


def test_leading_axes_index_and_a_map_without_sites_adds_on_the_diagonal():
    context = NumpyContext(Algebra("x+y+z+"))
    mv, Vector = context.multivector, context.algebra.gatype.vector()
    rng = np.random.default_rng(7)
    size, count = 5, 9
    rows, columns = rng.integers(0, size, count), rng.integers(0, size, count)
    maps = SparseExtensor(mv.vector(rng.normal(size=(2, count, 3))), rows, columns, (size, size)) * Vector   # [2] [size, size] Vector <- Vector
    values = mv.vector(rng.normal(size=(3, size, 3))).field()                  # [3] Vector[size]
    # Each of the two maps against each of the three fields:
    np.testing.assert_allclose(maps[:, None](values).kernel[1, 2], maps[1](values[2]).kernel, atol=1e-12)
    np.testing.assert_allclose((Vector - maps)(values[:, None]).kernel, (values[:, None] - maps(values[:, None])).kernel, atol=1e-12)


def test_a_pencil_of_forms_has_the_eigenpairs_of_its_numbers():
    pytest.importorskip("scipy")
    context = NumpyContext(Algebra("x+y+t-"))
    mv, Scalar = context.multivector, context.algebra.gatype.scalar()
    # A form on scalar fields maps them to amounts, the pseudoscalars they pair with.
    unit_amount = mv.scalar([1.0]).dual()
    count = 6
    boundary = SparseExtensor(
        mv.scalar(np.tile([[-1.0], [1.0]], (count - 1, 1))),
        np.repeat(np.arange(count - 1), 2), np.stack([np.arange(count - 1), np.arange(1, count)], -1).ravel(), (count - 1, count),
    )
    laplacian = boundary.adjugate() * boundary
    weights = SparseExtensor.from_diagonal(mv.scalar(np.linspace(1.0, 2.0, count)[:, None]).field())
    to_amount = SparseExtensor.from_diagonal(mv.scalar(np.ones((count, 1))).field() * (unit_amount * Scalar))
    stiffness, mass = to_amount(laplacian * Scalar), to_amount(weights * Scalar)  # [count] Amount <- [count] Scalar
    values, modes = stiffness.eigh(mass, 3)
    numbers, _ = (laplacian * Scalar).eigh(weights * Scalar, 3)

    # checks
    np.testing.assert_allclose(values.to_array(), numbers.to_array(), atol=1e-10)
    np.testing.assert_allclose((stiffness(modes) - values * mass(modes)).kernel, 0.0, atol=1e-10)


def test_reading_a_field_indexes_it_and_keeps_its_type(context):
    # A selection only reads: the elements at the chosen sites, unit rotors still unit rotors.
    rotors = (context.multivector.xy * np.linspace(0.1, 1.0, 5)).exp().field()            # Rotor+[sites]
    reading = Sparse.selection(np.array([[3, 0], [1, 1]]), 5)          # [2] Scalar+[2 <- sites]
    read = reading * rotors
    assert read.gatype.traits == rotors.gatype.traits
    np.testing.assert_array_equal(read.batch().kernel, rotors.batch()[np.array([[3, 0], [1, 1]])].kernel)


def test_the_dense_field_map_acts_as_the_sparse_one():
    context = NumpyContext(Algebra("x+y+z+"))
    mv, Vector = context.multivector, context.algebra.gatype.vector()
    rng = np.random.default_rng(5)
    sparse = random_sparse(context, (4, 5), 9, 6) * Vector                    # (Even <- Vector)[4 <- 5]
    field = mv.vector(rng.normal(size=(5, 3))).field()                        # Vector[5]
    np.testing.assert_allclose(sparse.to_dense()(field).kernel, sparse(field).kernel, atol=1e-12)


def test_plain_numbers_take_the_algebra_they_meet(context):
    """A map of plain numbers belongs to no algebra: on a field it acts as its numbers made that field's scalars, in
    any algebra; between such maps its products and adjugate stay numbers; beside a type or a typed map it becomes
    typed."""
    # The signed incidence of a path of three vertices: two edges, each its head less its tail.
    difference = Sparse(np.array([-1.0, 1.0, -1.0, 1.0]), np.array([0, 0, 1, 1]), np.array([0, 1, 1, 2]), (2, 3))
    rng = np.random.default_rng(3)
    for algebra in (Algebra("x+y+"), Algebra("x+y+z+w0")):
        mv = type(context)(algebra).multivector
        points = mv.vector(rng.normal(size=(3, len(algebra.signature)))).dual().field()   # Antivector-[3]
        edges = difference * points                                           # Antivector-[2]
        assert edges.gatype.derive.output == points.gatype.derive.output
        np.testing.assert_allclose(np.asarray(edges.batch().kernel), np.asarray((points.batch()[1:] - points.batch()[:-1]).kernel), atol=1e-6)
    # Between maps of numbers: the adjugate runs the couplings back, and a composition multiplies the numbers.
    laplacian = difference.adjugate() * difference
    np.testing.assert_allclose(laplacian.cells, [1.0, -1.0, -1.0, 2.0, -1.0, -1.0, 1.0])
    # Beside a type, the numbers become its scalars, as an untyped array does.
    mv = context.multivector
    typed = difference * context.algebra.gatype.scalar()
    assert typed.gatype.arity == 1
    weights = SparseExtensor.from_diagonal(mv.scalar([[2.0], [3.0]]).field())
    assert (weights * difference).gatype.is_scalar


def strip(context):
    """A strip of two triangles, `[faces, corners]` over four vertices: a map from a scalar at each vertex to a vector
    on each face, as a gradient is, and maps at each face and each vertex, as a conductivity and a capacity are."""
    mv, Scalar, Vector = context.multivector, context.algebra.gatype.scalar(), context.algebra.gatype.vector()
    rng = np.random.default_rng(8)
    faces = np.array([[0, 1, 2], [2, 1, 3]])
    gradient = SparseExtensor.from_columns(faces, mv.vector(rng.normal(size=(2, 3, 3))) * Scalar, 4)   # (Vector+ <- Scalar+)[faces <- vertices]
    conductivity = mv.scalar(rng.uniform(1, 2, size=(2, 1))).field() * Vector.dual()   # (Antivector- <- Vector+)[faces]
    capacity = mv.scalar(rng.uniform(1, 2, size=(4, 1))).field() * Scalar.dual()      # (Antiscalar- <- Scalar+)[vertices]
    return gradient, conductivity, capacity


def assert_same_map(implicit, explicit):
    """The same sparse map: its type, its couplings and its cells."""
    assert implicit.gatype == explicit.gatype and implicit.shape == explicit.shape
    np.testing.assert_array_equal(implicit.rows, explicit.rows)
    np.testing.assert_array_equal(implicit.columns, explicit.columns)
    np.testing.assert_allclose(np.asarray(implicit.cells.kernel), np.asarray(explicit.cells.kernel), atol=1e-12)


def test_a_field_of_maps_acts_as_its_diagonal_where_it_is_the_map_that_acts(context):
    gradient, conductivity, capacity = strip(context)
    mv, Vector = context.multivector, context.algebra.gatype.vector()
    # Called on a sparse map, a field of maps composes with the cells at its sites, as it acts on a field; so the
    # pullback of the conductivity reads as written, and a map without sites is the same at every site.
    conductance = gradient.adjugate()(conductivity(gradient))                 # (Antiscalar- <- Scalar+)[vertices <- vertices]
    assert_same_map(conductance, gradient.adjugate()(spdiag(conductivity)(gradient)))
    assert_same_map(Vector.dual()(gradient), spdiag(mv.scalar(np.ones((2, 1))).field() * Vector.dual())(gradient))
    # Added to a square sparse map, from either side, a field of maps sits on the diagonal, as it applies.
    assert_same_map(conductance + capacity, conductance + spdiag(capacity))
    assert_same_map(capacity - conductance, spdiag(capacity) - conductance)
    # So does a field of values, beside a map of plain numbers.
    difference = Sparse(np.array([-1.0, 1.0, -1.0, 1.0]), np.array([0, 0, 1, 1]), np.array([0, 1, 1, 2]), (2, 3))
    weights = mv.scalar([[2.0], [3.0], [4.0]]).field()                        # Scalar+[vertices]
    laplacian = difference.adjugate() * difference
    assert_same_map(laplacian + weights, laplacian + spdiag(weights))
    # The site counts are checked: the conductivity lives on the faces, not on the vertices.
    with pytest.raises(ValueError):
        conductance + conductivity
    with pytest.raises(ValueError):
        conductivity(conductance)


def test_the_diagonal_of_a_field_of_maps_is_solved_where_it_is_asked_for():
    pytest.importorskip("scipy")
    context = NumpyContext(Algebra("x+y+z+"))
    gradient, conductivity, capacity = strip(context)
    temperatures = context.multivector.scalar(np.random.default_rng(9).normal(size=(4, 1))).field()   # Scalar+[vertices]
    system = gradient.adjugate()(conductivity(gradient)) + capacity          # (Antiscalar- <- Scalar+)[vertices <- vertices]
    np.testing.assert_allclose(system.solve(system(temperatures)).kernel, temperatures.kernel, atol=1e-12)
    # A field of maps solved against a field gives the one scalar that it spreads to the field best; its diagonal,
    # asked for, inverts the map at every site.
    assert not capacity.lstsq(capacity(temperatures)).gatype.fields
    np.testing.assert_allclose(spdiag(capacity).solve(capacity(temperatures)).kernel, temperatures.kernel, atol=1e-12)
    np.testing.assert_allclose(capacity.on_diagonal().solve(capacity(temperatures)).kernel, temperatures.kernel, atol=1e-12)


def test_a_map_of_numbers_is_a_map_on_every_type(context):
    """A number scales whatever it meets, so a map of plain numbers applies as it multiplies, to an array without any
    algebra and to a field of any type, and its adjugate and its adjoint carry the pairing and the scalar product
    over in every algebra, as a typed map's do."""
    mv, Antivector = context.multivector, context.algebra.gatype.antivector()
    rng = np.random.default_rng(11)
    difference = Sparse(np.array([-1.0, 1.0, -1.0, 1.0]), np.array([0, 0, 1, 1]), np.array([0, 1, 1, 2]), (2, 3))
    # Without an algebra: an array is a field of numbers over the input sites, whatever its leading axes.
    values = rng.normal(size=(4, 3))                                           # [cases, vertices]
    np.testing.assert_allclose(difference(values), values[:, 1:] - values[:, :-1], atol=1e-12)
    slopes = rng.normal(size=2)                                                # [edges]
    np.testing.assert_allclose(slopes @ difference(values[0]), difference.adjugate()(slopes) @ values[0], atol=1e-12)
    np.testing.assert_allclose(slopes @ difference(values[0]), difference.adjoint()(slopes) @ values[0], atol=1e-12)
    # In an algebra: the same on a field, and the pairing carried over.
    points = mv.vector(rng.normal(size=(3, 3))).dual().field()                # Antivector-[vertices]
    planes = mv.vector(rng.normal(size=(2, 3))).field()                       # Vector+[edges]
    np.testing.assert_allclose(np.asarray(difference(points).kernel), np.asarray((difference * points).kernel), atol=0.0)
    np.testing.assert_allclose(
        np.asarray((planes & difference(points)).batch().sum(axis=-1).kernel),
        np.asarray((difference.adjugate()(planes) & points).batch().sum(axis=-1).kernel), atol=1e-5)
    steps = mv.vector(rng.normal(size=(2, 3))).dual().field()                 # Antivector-[edges]
    np.testing.assert_allclose(
        np.asarray(steps.scalar_product(difference(points)).batch().sum(axis=-1).kernel),
        np.asarray(difference.adjoint()(steps).scalar_product(points).batch().sum(axis=-1).kernel), atol=1e-5)
    # Typed, its adjugate is the same map: the numbers pass through the pairing.
    np.testing.assert_allclose(
        np.asarray((difference * Antivector).adjugate()(planes).kernel),
        np.asarray(difference.adjugate()(planes).kernel), atol=1e-6)
    # Beside a map of typed cells, on either side, it composes and adds as that map's scalars would.
    turns = spdiag((mv.bivector(rng.normal(size=(2, 3))) * 0.4).exp().field() >> Antivector)   # (Antivector- <- Antivector-)[edges <- edges]
    assert_same_map(turns(difference), turns * difference)
    assert_same_map(difference.adjugate() * turns, (difference.adjugate() * Antivector)(turns))
    weights = spdiag(mv.scalar([[2.0], [3.0], [4.0]]).field())                 # Scalar+[vertices <- vertices]
    laplacian = difference.adjugate() * difference
    assert_same_map(laplacian + weights, weights + laplacian)
    np.testing.assert_allclose(
        np.asarray(turns(difference)(points).kernel), np.asarray(turns(difference(points)).kernel), atol=1e-5)


def test_a_number_scales_a_sparse_map_alike_on_either_side(context):
    """A number commutes with every cell, whether it comes as a Python number, an array with no axes or the
    backend's own scalar, as a traced step size does: the same couplings and the same cells from either side."""
    sparse = random_sparse(context, (4, 5), 9, 14)                            # Vector+[4 <- 5]
    for number in (2.0, np.asarray(2.0), context.xp.asarray(2.0)):
        left, right = number * sparse, sparse * number
        assert left.shape == right.shape == sparse.shape
        np.testing.assert_array_equal(left.rows, right.rows)
        np.testing.assert_array_equal(left.columns, right.columns)
        np.testing.assert_allclose(np.asarray(left.cells.kernel), np.asarray(right.cells.kernel), atol=1e-12)


def test_an_array_given_to_a_map_is_a_field_of_scalars(context):
    """A map between sites reads what it is called on as a field over its sites: an array, as a field of scalars."""
    gradient, _, _ = strip(context)                                            # (Vector+ <- Scalar+)[faces <- vertices]
    mv = context.multivector
    heights = np.random.default_rng(12).normal(size=(3, 4))                    # [cases, vertices]
    as_field = mv.scalar(heights[..., None]).field()                           # [cases] Scalar+[vertices]
    np.testing.assert_allclose(np.asarray(gradient(heights).kernel), np.asarray(gradient(as_field).kernel), atol=0.0)


def test_multiblade_duality_eigh_matches_dense_and_preserves_orthonormality():
    pytest.importorskip("scipy")
    context = NumpyContext(Algebra("x+y+z+"))
    mv, Even = context.multivector, context.algebra.gatype.even()
    rng = np.random.default_rng(15)
    rows, cols = np.array([0, 0, 1, 1, 2, 2, 3, 3]), np.array([0, 1, 1, 2, 2, 3, 3, 0])
    cells = mv.antivector(rng.normal(size=(len(rows), 3))) + mv.scalar(rng.normal(size=(len(rows), 1))) * mv.xyz.dual()
    operator = SparseExtensor(cells * Even, rows, cols, (4, 4))               # (Even- <- Even+)[4 <- 4]
    face_weights = spdiag(mv.scalar(rng.uniform(0.5, 1.5, size=(4, 1))).field())
    vertex_weights = spdiag(mv.scalar(rng.uniform(0.5, 1.5, size=(4, 1))).field())
    stiffness = operator.adjugate()(face_weights * operator.dual())           # (Odd- <- Even+)[4 <- 4]
    metric = vertex_weights * Even.dual()                                     # (Odd- <- Even+)[4 <- 4]
    values, modes = stiffness.eigh(metric, 4)                                 # [4] Scalar+, [4] Even+[4]
    dense_values, _ = stiffness.to_dense().eigh(metric.to_dense())
    np.testing.assert_allclose(values.to_array(), dense_values.to_array()[:4], atol=1e-11)
    np.testing.assert_allclose((stiffness(modes) - values * metric(modes)).kernel, 0.0, atol=1e-10)
    gram = (modes[:, None] & metric(modes)[None, :]).select[0].sites.sum().to_array()
    np.testing.assert_allclose(gram, np.eye(4), atol=1e-10)
