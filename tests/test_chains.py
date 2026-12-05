"""Graded `MultiChain` cochains and `ChainMap` operators: exact nilpotency, Hodge skew-adjointness,
Betti zero modes via matrix-free `LinearOperator`, pure-real Kähler–Dirac leapfrog on NumPy and
JAX, chiral `Spin(3)` Skyrmion coupling, heterogeneous per-grade `GAType`s, and `SU(3) x U(1)`
gauge-covariant coboundaries."""

import importlib.util

import numpy as np
import pytest

from numga import Algebra, NumpyContext, concatenate, stack
from numga.chains import ChainMap, MultiChain
from numga.sparse import Sparse, SparseExtensor
from numga.topology import Cubical, Simplicial, reverse_orientation


# --- shared geometry helpers ----------------------------------------------------------

def barycentric_hodge(topology, edge_steps, volumes):
    """Positive geometric barycentric Hodge weights `m_k = |*sigma_k| / |sigma_k|` as a `MultiChain`."""
    tet_edges = topology.oriented[3, 1] * edge_steps                          # [6] Point-[T]
    rel = stack((tet_edges[0] * 0, tet_edges[0], tet_edges[1], tet_edges[2])) # [4] Point-[T]
    barycenter_tet = rel.mean(axis=0)                                         # Point-[T]

    edge_length = edge_steps.antinorm()                                       # Scalar+[E]
    face_sides = topology.boundary[2, 1] * edge_steps                         # [3] Point-[F]
    face_area = (face_sides[0] & face_sides[1]).antinorm() / 2                # Scalar+[F]

    m0 = (topology.incidence[3, 0].adjugate() * (volumes / 4)).sum(axis=0)    # Scalar+[V]

    face_corners = topology.corners[3, 2]
    barycenter_face = (rel[face_corners[0]] + rel[face_corners[1]] + rel[face_corners[2]]) / 3
    face_dual_leg = (barycenter_tet[None] - barycenter_face).antinorm()
    m2 = (topology.incidence[3, 2].adjugate() * face_dual_leg).sum(axis=0) / face_area

    edge_tails, edge_heads = topology.corners[3, 1]
    barycenter_edge = (rel[edge_tails] + rel[edge_heads]) / 2
    opposite_faces = topology.complements[3, 1]
    tri_first = ((barycenter_face[opposite_faces[0]] - barycenter_edge)
                 & (barycenter_tet[None] - barycenter_edge)).antinorm() / 2
    tri_second = ((barycenter_face[opposite_faces[1]] - barycenter_edge)
                  & (barycenter_tet[None] - barycenter_edge)).antinorm() / 2
    m1 = (topology.incidence[3, 1].adjugate() * (tri_first + tri_second)).sum(axis=0) / edge_length

    m3 = 1 / volumes
    return MultiChain(m0, m1, m2, m3)


def s3_16cell_geometry():
    """Regular 16-cell (`S^3`) vertices `[8, 4]` and coherently outward-wound `Simplicial` topology."""
    coords = np.vstack((np.eye(4), -np.eye(4)))
    bits = ((np.arange(16)[:, None] >> np.arange(4)) & 1)
    tets = np.arange(4)[None, :] + 4 * bits
    # Flip odd-parity orthants so every tetrahedron has `det(coords[tet]) == +1` (coherent outward winding).
    odd = (bits.sum(axis=1) % 2) == 1
    tets[odd, 2:] = tets[odd, 3:1:-1]
    return Simplicial(len(coords), tets), coords


def build_s3_16cell():
    """Oriented regular 16-cell triangulation of `S^3` with vertices and barycentric Hodge `MultiChain`."""
    ga = Algebra("x+y+z+w+")
    ctx = NumpyContext(ga)
    mv = ctx.multivector
    topology, coords = s3_16cell_geometry()
    vertices = mv.vector(coords).dual().field()                               # Point-[V]
    corners = topology.incidence[3, 0] * vertices                             # [4] Point-[T]
    facing = corners[topology.corners[3, 2]]                                  # [3, 4] Point-[T]
    facets = facing[0] & facing[1] & facing[2]                                # [4] Plane-[T]
    det4 = facets[0] & corners[0]
    if det4.sites.sum() < 0:
        topology = Simplicial(topology.n_elements[0], reverse_orientation(topology.elements[3]))
        corners = topology.incidence[3, 0] * vertices
        facing = corners[topology.corners[3, 2]]
        facets = facing[0] & facing[1] & facing[2]
        det4 = facets[0] & corners[0]
    coframe = facets / (facets & corners)
    edge_steps = topology.d[0] * vertices
    volumes = det4.norm() * coframe.sum(axis=0).norm() / 6
    hodge = barycentric_hodge(topology, edge_steps, volumes)
    return ctx, topology, vertices, hodge


def build_t3(n_axis=3, length=1.0):
    """Closed oriented flat three-torus `T^3` (`n_axis` vertices per axis) with barycentric Hodge `MultiChain`."""
    ga = Algebra("x+y+z+w+")
    ctx = NumpyContext(ga)
    mv = ctx.multivector
    topology = Simplicial.torus((n_axis, n_axis, n_axis))
    V = topology.n_elements[0]
    spacing = length / n_axis
    ix, rem = np.divmod(np.arange(V), n_axis * n_axis)
    iy, iz = np.divmod(rem, n_axis)
    tails, heads = topology.elements[1].T
    dx = ((ix[heads] - ix[tails] + 1) % n_axis - 1) * spacing
    dy = ((iy[heads] - iy[tails] + 1) % n_axis - 1) * spacing
    dz = ((iz[heads] - iz[tails] + 1) % n_axis - 1) * spacing
    edge_steps = mv.vector(np.stack((dx, dy, dz, np.zeros(len(tails))), axis=-1)).dual().field()
    origin = mv.w.dual()
    tet_edges = topology.oriented[3, 1] * edge_steps
    signed_vol = (tet_edges[0] & tet_edges[1] & tet_edges[2] & origin) / 6
    if signed_vol.sites.sum() < 0:
        topology = Simplicial(V, reverse_orientation(topology.elements[3]))
        tet_edges = topology.oriented[3, 1] * edge_steps
        signed_vol = (tet_edges[0] & tet_edges[1] & tet_edges[2] & origin) / 6
    volumes = signed_vol.norm()
    hodge = barycentric_hodge(topology, edge_steps, volumes)
    return ctx, topology, hodge


def random_scalar_chain(ctx, counts, seed, shape=()):
    rng = np.random.default_rng(seed)
    mv = ctx.multivector
    return MultiChain(*(mv.scalar(rng.normal(size=shape + (n, 1))).field() for n in counts))


def assert_chains_close(actual, expected, atol=1e-13, rtol=1e-12):
    assert actual.grades == expected.grades
    for grade in actual.grades:
        np.testing.assert_allclose(
            np.asarray(actual[grade].kernel),
            np.asarray(expected[grade].kernel),
            atol=atol,
            rtol=rtol,
        )


def assert_chain_zero(chain, atol=1e-14):
    for _, value in chain.items():
        np.testing.assert_allclose(np.asarray(value.kernel), 0.0, atol=atol)


# --- 1. Nilpotency d * d == 0 on T^3 and S^3 (16-cell and 600-cell) -------------------

def test_coboundary_squared_vanishes_on_t3_and_s3():
    loop = Simplicial.loops([3])
    t3 = loop.product(loop).product(loop)
    s3_16, _ = s3_16cell_geometry()
    topologies = [t3, s3_16]
    if importlib.util.find_spec("scipy") is not None:
        from examples.util import shapes
        s3_600, _ = shapes.cell_600()
        topologies.append(s3_600)

    ctx = NumpyContext(Algebra("x+y+z+w+"))
    Scalar = ctx.algebra.gatype.scalar()

    for topology in topologies:
        d = topology.coboundary
        assert d.n_grades == 4
        assert len(d * d) == 0
        assert not (d * d)
        assert len(ChainMap.coboundary(topology) * d) == 0

        # Dual coboundary and typed coboundary both square identically to empty ChainMaps.
        dual_d = topology.dual.coboundary
        assert len(dual_d * dual_d) == 0
        d_typed = d * Scalar
        assert len(d_typed * d_typed) == 0

    # Applying d * d to a populated chain produces an empty MultiChain without allocating grades.
    c = random_scalar_chain(ctx, s3_16.n_elements, seed=0)
    assert ((s3_16.coboundary * s3_16.coboundary)(c)).grades == ()
    assert (s3_16.coboundary(s3_16.coboundary(c.grade(0)))[2].abs().batch().max() < 1e-15)


# --- 2. Skew-adjointness of D = d - d* under M and Hodge Laplacian identity -----------

def test_skew_adjointness_and_hodge_laplacian_identity():
    ctx, topology, _, hodge = build_s3_16cell()
    Scalar = ctx.algebra.gatype.scalar()

    d = topology.coboundary
    M = ChainMap.diagonal(hodge)
    M_inv = ChainMap.diagonal(1 / hodge)
    d_star = M_inv * d.adjugate() * M
    D = d - d_star
    Delta = d * d_star + d_star * d

    a = random_scalar_chain(ctx, topology.n_elements, seed=1)
    b = random_scalar_chain(ctx, topology.n_elements, seed=2)

    # Skew-adjointness under scalar Hodge weights M with complementary dual pairing.
    skew_scalar = ((M * D(a)) & b.dual()) + (a & (M * D(b.dual())))
    np.testing.assert_allclose(skew_scalar.to_array(), 0.0, atol=1e-14)
    # `*` and `()` agree on both chains and operators.
    assert_chains_close(D * a, D(a), atol=1e-15)
    assert_chain_zero((M * D + (M * D).adjugate())(a), atol=1e-14)

    # Identical skew-adjointness through orientation-flipping correlation M_corr = hodge * Scalar.dual().
    M_corr = ChainMap.diagonal(hodge * Scalar.dual())
    M_corr_inv = ChainMap.diagonal((1 / hodge) * Scalar.dual().inverse())
    d_typed = d * Scalar
    d_star_corr = M_corr_inv * (M_corr * d_typed).adjugate()
    D_corr = d_typed - d_star_corr
    skew_corr = (M_corr(D_corr(a)) & b) + (a & M_corr(D_corr(b)))
    np.testing.assert_allclose(skew_corr.to_array(), 0.0, atol=1e-14)
    assert_chains_close(D_corr(a), D(a), atol=1e-14)

    # D^2 == -Delta both as composed ChainMap and sequential application.
    assert_chains_close(D(D(a)), -Delta(a), atol=1e-13)
    assert_chains_close((D * D)(a), -Delta(a), atol=1e-13)

    # Simplicial grade parity Gamma anticommutes identically with D so M * Gamma * D is symmetric.
    Gamma = ChainMap.parity(topology.n_elements)
    assert_chains_close(Gamma(a), a.involute(), atol=0.0)
    assert len(Gamma * D + D * Gamma) == 0
    assert (Gamma * D + D * Gamma)(a).grades == ()
    assert_chains_close((Gamma * Gamma)(a), ChainMap.identity(topology.n_elements)(a), atol=0.0)
    sym_diff = ((M_corr * Gamma * D_corr)(a) & b) - (a & (M_corr * Gamma * D_corr)(b))
    np.testing.assert_allclose(sym_diff.to_array(), 0.0, atol=1e-14)


# --- 3. Exact Betti zero modes via to_linear_operator + eigsh and sparse grade layout -

def test_betti_numbers_via_linear_operator_and_pack_unpack():
    scipy_linalg = pytest.importorskip("scipy.sparse.linalg")
    eigsh = scipy_linalg.eigsh

    # Check both T^3 (Betti = 1, 3, 3, 1) and S^3 16-cell (Betti = 1, 0, 0, 1).
    cases = [
        ("T^3", build_t3(n_axis=3), (1, 3, 3, 1)),
        ("S^3", build_s3_16cell()[:2] + (build_s3_16cell()[3],), (1, 0, 0, 1)),
    ]

    for _, (ctx, topology, hodge), expected_betti in cases:
        Scalar = ctx.algebra.gatype.scalar()
        d = topology.coboundary
        M = ChainMap.diagonal(hodge)
        M_inv = ChainMap.diagonal(1 / hodge)
        d_star = M_inv * d.adjugate() * M
        D = d - d_star
        Delta = d * d_star + d_star * d
        K_Delta = M * Delta

        template = MultiChain.zeros(ctx, topology.n_elements, Scalar)
        betti = []
        for grade in range(4):
            grade_template = template.grade(grade)
            assert grade_template.grades == (grade,)
            assert all(grade_template[g] is None for g in range(4) if g != grade)
            n_k = topology.n_elements[grade]
            k_ask = min(6, n_k - 2)
            vals, _ = eigsh(
                K_Delta.to_linear_operator(grade_template),
                k=k_ask,
                M=M.to_linear_operator(grade_template),
                Minv=M_inv.to_linear_operator(grade_template),
                which="SA",
            )
            betti.append(int(np.sum(np.abs(vals) < 1e-10)))
        assert tuple(betti) == expected_betti

        # Total harmonic modes unpacked directly as a batched MultiChain lie in ker(D).
        total_betti = sum(expected_betti)
        vals_all, vecs_all = eigsh(
            K_Delta.to_linear_operator(template),
            k=total_betti + 2,
            M=M.to_linear_operator(template),
            Minv=M_inv.to_linear_operator(template),
            which="SA",
        )
        zero_mask = np.abs(vals_all) < 1e-10
        assert int(np.sum(zero_mask)) == total_betti
        harmonics = template.unpack(vecs_all[:, zero_mask].T)
        assert harmonics.shape == (total_betti,)
        assert_chains_close(D(harmonics), harmonics * 0, atol=1e-11)

    # Sparse grade layout: even/odd/grade leave absent grades None and pack/unpack round-trips cleanly.
    ctx, topology, _, hodge = build_s3_16cell()
    sample = random_scalar_chain(ctx, topology.n_elements, seed=7, shape=(2,))
    assert sample.even.grades == (0, 2) and sample.odd.grades == (1, 3)
    assert (sample.even[1] is None) and (sample.even[3] is None)
    assert_chains_close(sample.even + sample.odd, sample, atol=0.0)
    assert_chains_close(sample.even - sample.odd, sample.involute(), atol=0.0)
    assert_chains_close(sample.even.unpack(sample.even.pack()), sample.even, atol=0.0)
    # Disjoint pairings vanish cleanly into a typed zero Scalar+ without crashing.
    disjoint = sample.even & sample.odd.dual()
    np.testing.assert_allclose(disjoint.to_array(), 0.0, atol=0.0)
    # Rectangular LinearOperator from even grades to odd grades and batched matmat.
    d_even_op = topology.coboundary.to_linear_operator(sample.even)
    assert d_even_op.shape == (sample.odd.size, sample.even.size)
    packed_even = sample.even.pack().T                                        # [even_dof, 2]
    np.testing.assert_allclose(d_even_op @ packed_even, topology.coboundary(sample.even).pack().T, atol=1e-14)
    # Site-sum across all grades matches total Hodge pairing with unit chain.
    ones = MultiChain(*(ctx.multivector.scalar(np.ones((n, 1))).field() for n in topology.n_elements))
    np.testing.assert_allclose((hodge * sample).sites.sum().to_array(), (sample & (hodge * ones.dual())).to_array(), atol=1e-13)


# --- 4. Pure-real t- + s+ Kähler-Dirac leapfrog (NumPy & jax.jit + jax.lax.scan) ------

def test_kahler_dirac_leapfrog_numpy_and_jax_scan():
    jax = pytest.importorskip("jax")
    from numga import JaxContext

    ctx_np, topology, _, hodge_np = build_s3_16cell()
    Scalar = ctx_np.algebra.gatype.scalar()
    mass = 0.75
    dt = 0.05
    n_steps = 20

    def build_operators(hodge):
        d = topology.coboundary
        M = ChainMap.diagonal(hodge * Scalar.dual())
        M_inv = ChainMap.diagonal((1 / hodge) * Scalar.dual().inverse())
        D = d - M_inv * (M * d).adjugate()
        L = D + mass
        L_star = -(D - mass)
        return M, D, L, L_star

    M_np, D_np, L_np, L_star_np = build_operators(hodge_np)
    # Verify L* == M^{-1} (M L)^adj identically.
    M_inv_np = ChainMap.diagonal((1 / hodge_np) * Scalar.dual().inverse())
    a0_np = random_scalar_chain(ctx_np, topology.n_elements, seed=10)
    b0_np = random_scalar_chain(ctx_np, topology.n_elements, seed=11)
    assert_chains_close(L_star_np(a0_np), (M_inv_np * (M_np * L_np).adjugate())(a0_np), atol=1e-14)

    def symplectic_invariant(M_op, L_op, a, b):
        la = L_op(a)
        return (a & M_op(a)) + (b & M_op(b)) - (0.25 * dt * dt) * (la & M_op(la))

    # NumPy synchronized leapfrog: d_t A = (D - m)(B) = -L*(B), d_t B = (D + m)(A) = L(A).
    inv0_np = symplectic_invariant(M_np, L_np, a0_np, b0_np)
    a_np, b_np = a0_np, b0_np
    for _ in range(n_steps):
        b_half = b_np + (0.5 * dt) * L_np(a_np)
        a_np = a_np - dt * L_star_np(b_half)
        b_np = b_half + (0.5 * dt) * L_np(a_np)
    inv_end_np = symplectic_invariant(M_np, L_np, a_np, b_np)
    np.testing.assert_allclose(
        (inv_end_np - inv0_np).abs().to_array() / inv0_np.to_array(), 0.0, atol=1e-14,
    )

    # JAX jitted lax.scan leapfrog on MultiChain pytree.
    ctx_jax = JaxContext(ctx_np.algebra)
    hodge_jax = hodge_np.materialize(ctx_jax)
    M_jax, _, L_jax, L_star_jax = build_operators(hodge_jax)
    a0_jax = a0_np.materialize(ctx_jax)
    b0_jax = b0_np.materialize(ctx_jax)

    @jax.jit
    def evolve(a_init, b_init):
        def body(carry, _):
            a_cur, b_cur = carry
            b_half = b_cur + (0.5 * dt) * L_jax(a_cur)
            a_next = a_cur - dt * L_star_jax(b_half)
            b_next = b_half + (0.5 * dt) * L_jax(a_next)
            return (a_next, b_next), None
        (a_fin, b_fin), _ = jax.lax.scan(body, (a_init, b_init), None, length=n_steps)
        return a_fin, b_fin

    a_jax, b_jax = evolve(a0_jax, b0_jax)
    inv0_jax = symplectic_invariant(M_jax, L_jax, a0_jax, b0_jax)
    inv_end_jax = symplectic_invariant(M_jax, L_jax, a_jax, b_jax)
    np.testing.assert_allclose(
        np.asarray((inv_end_jax - inv0_jax).abs().to_array() / inv0_jax.to_array()), 0.0, atol=1e-14,
    )
    assert_chains_close(a_jax, a_np, atol=1e-14)
    assert_chains_close(b_jax, b_np, atol=1e-14)

    # Pytree leaves keep absent grades unallocated (massless even/odd split carries only 2 leaves each).
    assert len(jax.tree_util.tree_leaves(a0_jax.even)) == 2
    assert len(jax.tree_util.tree_leaves(b0_jax.odd)) == 2

    D_jax = topology.coboundary - ChainMap.diagonal((1 / hodge_jax) * Scalar.dual().inverse()) * (
        M_jax * topology.coboundary
    ).adjugate()

    @jax.jit
    def massless_step(a_even, b_odd):
        b_half = b_odd + (0.5 * dt) * D_jax(a_even)
        a_next = a_even + dt * D_jax(b_half)
        b_next = b_half + (0.5 * dt) * D_jax(a_next)
        return a_next, b_next

    # Traced dynamic mass and step size inside jax.jit + jax.lax.scan.
    @jax.jit
    def evolve_dynamic(a_init, b_init, mass_val, dt_val):
        def body(carry, _):
            a_cur, b_cur = carry
            b_half = b_cur + (0.5 * dt_val) * (D_jax(a_cur) + mass_val * a_cur)
            a_next = a_cur + dt_val * (D_jax(b_half) - mass_val * b_half)
            b_next = b_half + (0.5 * dt_val) * (D_jax(a_next) + mass_val * a_next)
            return (a_next, b_next), None
        (a_fin, b_fin), _ = jax.lax.scan(body, (a_init, b_init), None, length=n_steps)
        return a_fin, b_fin

    a_dyn, b_dyn = evolve_dynamic(a0_jax, b0_jax, jax.numpy.asarray(mass), jax.numpy.asarray(dt))
    assert_chains_close(a_dyn, a_np, atol=1e-14)
    assert_chains_close(b_dyn, b_np, atol=1e-14)

    a_e1, b_o1 = massless_step(a0_jax.even, b0_jax.odd)
    assert a_e1.grades == (0, 2) and b_o1.grades == (1, 3)


# --- 5. Chiral Spin(3) Skyrmion mass coupling preserving L* L == Delta + m^2 ----------

def test_chiral_skyrmion_mass_coupling():
    _, topology, vertices, hodge_space = build_s3_16cell()
    chiral_ga = Algebra("a+b+c+")
    chiral_ctx = NumpyContext(chiral_ga)
    imv = chiral_ctx.multivector
    Chiral = chiral_ga.gatype.even()
    chiral_metric = Chiral.dual()
    chiral_metric_inv = chiral_metric.inverse()

    hodge = hodge_space.map(chiral_ctx.include_from_algebra)
    d = topology.coboundary * Chiral
    M = ChainMap.diagonal(hodge * chiral_metric)
    M_inv = ChainMap.diagonal((1 / hodge) * chiral_metric_inv)
    d_star = M_inv * (M * d).adjugate()
    D = d - d_star
    Delta = d * d_star + d_star * d

    mass = 1.3
    rng = np.random.default_rng(21)
    c = MultiChain(*(imv.even(rng.normal(size=(n, 4))).field() for n in topology.n_elements))

    # Global chiral rotation U = exp(theta * B): L = D + m * (even * ~U + odd * U) satisfies L* L == Delta + m^2.
    u_const = (imv.ab * 0.42 + imv.bc * 0.27 - imv.ca * 0.19).exp()
    U_global = MultiChain(
        *(u_const[None].broadcast_to((n,)).field() for n in topology.n_elements)
    )
    direct = D(c) + mass * (c.even * U_global.reverse() + c.odd * U_global)
    L_global = D + ChainMap.diagonal((mass * Chiral) * (U_global.even.reverse() + U_global.odd))
    L_global_star = M_inv * (M * L_global).adjugate()
    assert_chains_close(L_global(c), direct, atol=1e-14)
    assert_chains_close((L_global_star * L_global)(c), (Delta + mass * mass)(c), atol=1e-13)

    # Spatially varying B = 1 hedgehog Skyrmion on S^3 averaged onto every simplex grade and normalized.
    smv = vertices.context.multivector
    height = smv.w & vertices
    radial = vertices - smv.w.dual() * height
    pion_v = (
        chiral_ctx.include_from_algebra(-height) * imv.scalar()
        + chiral_ctx.include_from_algebra(smv.x & radial) * imv.bc
        + chiral_ctx.include_from_algebra(smv.y & radial) * imv.ca
        + chiral_ctx.include_from_algebra(smv.z & radial) * imv.ab
    ).normalized()
    U_skyrmion = MultiChain(
        pion_v,
        topology.incidence[1, 0].mean(axis=0) * pion_v,
        topology.incidence[2, 0].mean(axis=0) * pion_v,
        topology.incidence[3, 0].mean(axis=0) * pion_v,
    ).normalized()
    # Every simplex rotor across all four grades lies on unit Spin(3).
    for grade in U_skyrmion.grades:
        np.testing.assert_allclose(U_skyrmion[grade].scalar_norm_squared().to_array(), 1.0, atol=1e-14)

    L_sky = D + ChainMap.diagonal((mass * Chiral) * (U_skyrmion.even.reverse() + U_skyrmion.odd))
    L_sky_star = M_inv * (M * L_sky).adjugate()
    assert_chains_close(L_sky(c), D(c) + mass * (c.even * U_skyrmion.reverse() + c.odd * U_skyrmion), atol=1e-14)

    # Adjugate pairing relation <M L a, b>_0 == <M a, L* b>_0 holds on curved Skyrmion backgrounds.
    b = MultiChain(*(imv.even(rng.normal(size=(n, 4))).field() for n in topology.n_elements))
    lhs = (M(L_sky(c)) & b).select[0]
    rhs = (M(c) & L_sky_star(b)).select[0]
    np.testing.assert_allclose(lhs.to_array(), rhs.to_array(), atol=1e-13)


# --- 6. Heterogeneous GATypes across grades + gauged SU(3) x U(1) ChainMap ------------

def test_heterogeneous_gatypes_and_versor_action():
    ga = Algebra("x+y+z+")
    ctx = NumpyContext(ga)
    mv = ctx.multivector
    Scalar = ga.gatype.scalar()
    Vector = ga.gatype.vector()
    Bivector = ga.gatype.bivector()
    Trivector = ga.gatype.trivector()

    cube_tets = np.array([
        [0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7],
        [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7],
    ])
    topology = Simplicial(8, cube_tets)
    V, E, F, T = topology.n_elements
    rng = np.random.default_rng(31)

    a = MultiChain(
        mv.scalar(rng.normal(size=(V, 1))).field(),
        mv.vector(rng.normal(size=(E, 3))).field(),
        mv.bivector(rng.normal(size=(F, 3))).field(),
        mv.trivector(rng.normal(size=(T, 1))).field(),
    )
    b = MultiChain(
        mv.scalar(rng.normal(size=(V, 1))).field(),
        mv.vector(rng.normal(size=(E, 3))).field(),
        mv.bivector(rng.normal(size=(F, 3))).field(),
        mv.trivector(rng.normal(size=(T, 1))).field(),
    )

    # Pack and unpack preserve heterogeneous per-grade GATypes exactly.
    assert a.size == V * 1 + E * 3 + F * 3 + T * 1
    restored = a.unpack(a.pack())
    assert [restored[k].gatype for k in range(4)] == [a[k].gatype for k in range(4)]
    assert_chains_close(restored, a, atol=0.0)

    # Global rotor sandwich preserves complementary pairing a & a.dual() across all four grades.
    rotor = (mv.xy * 0.35 + mv.yz * 0.22 - mv.zx * 0.41).exp()
    turned = rotor >> a
    assert_chains_close(rotor << turned, a, atol=1e-14)
    np.testing.assert_allclose((turned & turned.dual()).to_array(), (a & a.dual()).to_array(), atol=1e-13)
    assert_chains_close(a.dual().dual_inverse(), a, atol=1e-14)

    # Heterogeneous ChainMap lifting Scalar -> Vector -> Bivector -> Trivector via edge/face/tet wedges.
    edge_dirs = mv.vector(rng.normal(size=(E, 3))).field()
    face_dirs = mv.vector(rng.normal(size=(F, 3))).field()
    tet_dirs = mv.vector(rng.normal(size=(T, 3))).field()
    g0 = SparseExtensor(edge_dirs.batch()[topology.d[0].rows] * topology.d[0].cells, topology.d[0].rows, topology.d[0].columns, (E, V)) * Scalar
    g1 = SparseExtensor((face_dirs.batch()[topology.d[1].rows] ^ Vector) * topology.d[1].cells, topology.d[1].rows, topology.d[1].columns, (F, E))
    g2 = SparseExtensor((tet_dirs.batch()[topology.d[2].rows] ^ Bivector) * topology.d[2].cells, topology.d[2].rows, topology.d[2].columns, (T, F))
    G = ChainMap.from_shift((g0, g1, g2), shift=1)

    M = ChainMap.diagonal((
        mv.scalar(rng.uniform(0.5, 2.0, size=(V, 1))).field() * Scalar.dual(),
        mv.scalar(rng.uniform(0.5, 2.0, size=(E, 1))).field() * Vector.dual(),
        mv.scalar(rng.uniform(0.5, 2.0, size=(F, 1))).field() * Bivector.dual(),
        mv.scalar(rng.uniform(0.5, 2.0, size=(T, 1))).field() * Trivector.dual(),
    ))
    M_inv = ChainMap.diagonal(tuple(
        SparseExtensor(M[k, k].cells.inverse(), M[k, k].rows, M[k, k].columns, M[k, k].shape)
        for k in range(4)
    ))
    G_star = M_inv * (M * G).adjugate()
    D_het = G - G_star

    # Skew-adjointness across all four heterogeneous grades summed into one Scalar+.
    skew = (a & M(D_het(b))) + (D_het(a) & M(b))
    np.testing.assert_allclose(skew.to_array(), 0.0, atol=1e-13)

    # Matrix-free LinearOperator matches direct heterogeneous ChainMap application.
    pytest.importorskip("scipy.sparse.linalg")
    op = D_het.to_linear_operator(a)
    np.testing.assert_allclose(op @ a.pack(), D_het(a).pack(), atol=1e-13)


def test_gauged_su3_x_u1_coboundary_covariance_and_skew_adjointness():
    _, s3_topology, _, hodge_space = build_s3_16cell()
    color_ga = Algebra("r+g+b+x+y+z+")
    color_ctx = NumpyContext(color_ga)
    cmv = color_ctx.multivector

    Quark = color_ga.gatype.antivector()
    GluonPlane = color_ga.gatype.bivector()
    ColorRotor = color_ga.gatype.rotor()
    quark_metric = Quark.dual_inverse()
    quark_metric_inv = quark_metric.inverse()

    # Derive the eight su(3) gluon planes stabilizing the baryon three-form, plus commuting U(1) plane.
    baryon_re = cmv.rgb - cmv.ryz - cmv.xgz - cmv.xyb
    stab = GluonPlane.commutator(baryon_re)
    obst = stab.adjugate()(stab(GluonPlane).dual())
    vals, planes = (GluonPlane & obst(GluonPlane)).eigh()
    gluon_basis = planes[vals < 1e-10]
    assert len(gluon_basis) == 8

    def su3_u1_rotors(su3_weights, u1_phases):
        su3 = ((gluon_basis * su3_weights).sum(axis=-1) * 0.5).exp()
        half = u1_phases * 0.5
        u1 = (cmv.rx * half).exp() * (cmv.gy * half).exp() * (cmv.bz * half).exp()
        return (su3 * u1).cast(ColorRotor)

    rng = np.random.default_rng(42)
    complexes = [
        (s3_topology, hodge_space.map(color_ctx.include_from_algebra)),
        (Cubical.torus((3, 3, 3)), None),
        (Cubical.grid((3, 3, 2)), None),
        (Cubical.grid((3,)).product(Cubical.torus((3, 3))), None),
    ]

    for complex_, custom_hodge in complexes:
        V = complex_.n_elements[0]
        E = complex_.n_elements[1]
        edges = complex_.elements[1]

        edge_rotors = su3_u1_rotors(rng.normal(scale=0.3, size=(E, 8)), rng.normal(scale=0.4, size=(E,)))
        site_rotors = su3_u1_rotors(rng.normal(scale=0.3, size=(V, 8)), rng.normal(scale=0.4, size=(V,)))
        edge_rotors_transformed = (site_rotors[edges[:, 1]] * edge_rotors * site_rotors[edges[:, 0]].reverse()).cast(ColorRotor)

        hodge = custom_hodge or MultiChain(
            *(cmv.scalar(rng.uniform(0.5, 1.5, size=(n, 1))).field() for n in complex_.n_elements)
        )
        M = ChainMap.diagonal(hodge * quark_metric)
        M_inv = ChainMap.diagonal((1 / hodge) * quark_metric_inv)

        d_A = ChainMap.coboundary(complex_, edge_rotors.reverse() >> Quark)
        d_A_prime = ChainMap.coboundary(complex_, edge_rotors_transformed.reverse() >> Quark)
        D_A = d_A - M_inv * (M * d_A).adjugate()
        D_A_prime = d_A_prime - M_inv * (M * d_A_prime).adjugate()

        G = complex_.anchor(MultiChain(site_rotors.field()))
        psi = MultiChain(*(cmv.vector(rng.normal(size=(n, 6))).dual().field() for n in complex_.n_elements))
        chi = MultiChain(*(cmv.vector(rng.normal(size=(n, 6))).dual().field() for n in complex_.n_elements))

        # Exact discrete local SU(3) x U(1) gauge covariance on both simplicial and cubical complexes.
        assert_chains_close(G >> d_A(psi), d_A_prime(G >> psi), atol=1e-13)
        assert_chains_close(G >> D_A(psi), D_A_prime(G >> psi), atol=1e-13)

        # Exact skew-adjointness under M: (M(D_A(psi)) & chi) + (M(psi) & D_A(chi)) == 0.
        skew = (M(D_A(psi)) & chi) + (M(psi) & D_A(chi))
        np.testing.assert_allclose(skew.to_array(), 0.0, atol=1e-13)

        # Site-free Extensor map application on MultiChain and ChainMap.
        assert_chains_close(quark_metric(psi), psi.map(quark_metric), atol=0.0)
        assert_chains_close(quark_metric(d_A)(psi), quark_metric(d_A(psi)), atol=1e-14)
        assert_chains_close((psi * psi.reverse()).select[0], psi.scalar_norm_squared(), atol=1e-14)


def test_anchor_vertex_average_betti_and_noether_edge_pairing_simplicial_and_cubical():
    _, s3_topology, _, hodge_space = build_s3_16cell()
    phase_ga = Algebra("s+a+")
    ctx = NumpyContext(phase_ga)
    pmv = ctx.multivector
    Scalar = phase_ga.gatype.scalar()
    Electron = phase_ga.gatype.antivector()
    rng = np.random.default_rng(77)

    for complex_, custom_hodge in (
        (s3_topology, hodge_space.map(ctx.include_from_algebra)),
        (Cubical.torus((3, 3, 3)), None),
        (Cubical.grid((3, 3, 2)), None),
    ):
        V = complex_.n_elements[0]
        E = complex_.n_elements[1]
        n_grades = len(complex_.n_elements)
        phi_v = pmv.scalar(rng.normal(size=(V, 1))).field()

        # Symmetric vertex_average lift matches per-grade incidence means, and its adjugate preserves total sum.
        avg_chain = complex_.vertex_average(MultiChain(phi_v))
        for k in range(1, n_grades):
            np.testing.assert_allclose(
                avg_chain[k].to_array(),
                (complex_.incidence[k, 0].mean(axis=0) * phi_v).to_array(),
                atol=1e-14,
            )
        weights = MultiChain(*(pmv.scalar(rng.uniform(0.5, 1.5, size=(n, 1))).field() for n in complex_.n_elements))
        projected_v = complex_.vertex_average.adjugate()(weights)[0]
        np.testing.assert_allclose(
            projected_v.sites.sum().to_array(),
            sum(weights[k].sites.sum().to_array() for k in range(n_grades)),
            atol=1e-13,
        )

        # Discrete Noether charge continuity: d/dt rho_v == -(d[0].adjugate() * j_edge) on every vertex.
        hodge = custom_hodge or MultiChain(
            *(pmv.scalar(rng.uniform(0.6, 1.4, size=(n, 1))).field() for n in complex_.n_elements)
        )
        edge_rotors = (pmv.sa * (0.5 * rng.normal(scale=0.3, size=(E,)))).exp()
        transport = edge_rotors.reverse() >> Electron
        d_a = ChainMap.coboundary(complex_, transport)
        m_map = ChainMap.diagonal(hodge * Electron.dual_inverse())
        m_inv = ChainMap.diagonal((1 / hodge) * Electron.dual_inverse().inverse())
        d_skew = d_a - m_inv * (m_map * d_a).adjugate()

        a_state = MultiChain(*(pmv.vector(rng.normal(size=(n, 2))).dual().field() for n in complex_.n_elements))
        b_state = MultiChain(*(pmv.vector(rng.normal(size=(n, 2))).dual().field() for n in complex_.n_elements))
        da_dt = d_skew(b_state)
        db_dt = d_skew(a_state)
        drho_grades = MultiChain(
            *(
                2 * ((m_map[k, k](a_state[k]) & da_dt[k]) + (m_map[k, k](b_state[k]) & db_dt[k]))
                for k in range(n_grades)
            )
        )
        drho_v = complex_.anchor.adjugate()(drho_grades)[0]
        j_edge = 2 * (
            ChainMap.coboundary_edge_pairing(complex_, m_map(a_state), b_state, transport)
            + ChainMap.coboundary_edge_pairing(complex_, m_map(b_state), a_state, transport)
        )
        div_j = complex_.d[0].adjugate() * j_edge
        np.testing.assert_allclose(drho_v.to_array(), (-div_j).to_array(), atol=1e-12)

    # Cubical Betti numbers via Hodge Laplacian zero modes: T^3 -> (1, 3, 3, 1), open 3-box -> (1, 0, 0, 0).
    scipy_linalg = pytest.importorskip("scipy.sparse.linalg")
    for lattice, expected_betti in (
        (Cubical.torus((3, 3, 3)), (1, 3, 3, 1)),
        (Cubical.grid((3, 3, 3)), (1, 0, 0, 0)),
    ):
        d = lattice.coboundary
        Delta = d * d.adjugate() + d.adjugate() * d
        template = MultiChain.zeros(ctx, lattice.n_elements, Scalar)
        betti = []
        for grade in range(4):
            op = Delta.to_linear_operator(template.grade(grade))
            vals = scipy_linalg.eigsh(op, k=min(5, op.shape[0] - 1), which="SA", return_eigenvectors=False)
            betti.append(int(np.sum(np.abs(vals) < 1e-10)))
        assert tuple(betti) == expected_betti


def test_a_number_added_to_a_map_of_a_jax_context_stays_in_it():
    """Subtracting a number from a `ChainMap` whose blocks live in a JAX context gives the map less that number
    times the identity, in the same context."""
    pytest.importorskip("jax")
    from numga import JaxContext

    ctx = JaxContext(Algebra("t-s+a+"))
    mv = ctx.multivector
    Electron = ctx.algebra.gatype.even()
    n_sites = 3
    turns = ChainMap.diagonal((((np.arange(n_sites) * mv.sa) * Electron).field(),))   # (Electron+ <- Electron+)[V <- V]
    template = MultiChain.zeros(ctx, (n_sites,), Electron)
    chain = template.unpack(np.random.default_rng(0).normal(size=template.size))
    shifted = (turns - 0.5)(chain)
    expected = turns(chain) + -0.5 * chain
    assert np.abs(np.asarray(shifted.pack()) - np.asarray(expected.pack())).max() < 1e-12
