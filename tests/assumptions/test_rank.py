import pytest

import pytensor.tensor as pt
from pytensor.assumptions import (
    POSITIVE_DEFINITE,
    RANK,
    ConflictingAssumptionsError,
    RankFact,
)
from pytensor.assumptions.specify import assume
from pytensor.printing import debugprint
from tests.assumptions.conftest import make_fgraph


@pytest.mark.parametrize(
    "declared, expected",
    [
        (True, RankFact(full=True)),
        (2, RankFact(lower=2, upper=2)),
        ((1, None), RankFact(lower=1)),
        ((None, 3), RankFact(upper=3)),
    ],
    ids=["full", "exact", "lower", "upper"],
)
def test_declarations(declared, expected):
    x = assume(pt.matrix("x"), rank=declared)
    _, af = make_fgraph(x)
    assert af.get(x, RANK) == expected


@pytest.mark.parametrize("declared", [False, (3, 1), -1])
def test_invalid_declarations_raise(declared):
    with pytest.raises(ValueError):
        assume(pt.matrix("x"), rank=declared)


def test_static_shape_tightens_declarations():
    full = assume(pt.matrix("x", shape=(3, 5)), rank=True)
    capped = assume(pt.matrix("y", shape=(3, None)), rank=(None, 10))
    reaches_full = assume(pt.matrix("z", shape=(5, 3)), rank=3)
    _, af = make_fgraph(full, capped, reaches_full)
    assert af.get(full, RANK) == RankFact(lower=3, upper=3, full=True)
    assert af.get(capped, RANK) == RankFact(upper=3)
    assert af.get(reaches_full, RANK) == RankFact(lower=3, upper=3, full=True)


def test_contradictory_facts_conflict():
    above_shape = assume(pt.matrix("x", shape=(3, 3)), rank=4)
    full_then_capped = assume(
        assume(pt.matrix("y", shape=(3, 3)), rank=True), rank=(None, 2)
    )
    a = pt.vector("a", shape=(3,))
    positive_definite_outer = assume(pt.outer(a, a), positive_definite=True)
    _, af = make_fgraph(above_shape, full_then_capped, positive_definite_outer)
    for var in (above_shape, full_then_capped, positive_definite_outer):
        with pytest.raises(ConflictingAssumptionsError):
            af.get(var, RANK)


def test_positive_definite_and_orthogonal_imply_full_rank():
    pd = assume(pt.matrix("x"), positive_definite=True)
    orth = assume(pt.matrix("y"), orthogonal=True)
    eigenvectors = pt.linalg.eigh(pt.matrix("z"))[1]
    static_pd = assume(pt.matrix("p", shape=(3, 3)), positive_definite=True)
    outputs = (pd, orth, eigenvectors, static_pd + static_pd, 2.0 * static_pd)
    _, af = make_fgraph(*outputs)
    assert [af.check(var, RANK) for var in outputs] == [True] * len(outputs)


def test_unknown_positive_definite_query_does_not_compute_rank():
    x = pt.matrix("x")
    _, af = make_fgraph(x)
    assert af.get(x, POSITIVE_DEFINITE) == POSITIVE_DEFINITE.unknown
    assert (x, RANK) not in af.cache


def test_products():
    a = pt.vector("a")
    tall = assume(pt.matrix("t", shape=(5, 3)), rank=True)
    wide = assume(pt.matrix("w", shape=(3, 4)), rank=True)
    low = assume(pt.matrix("l"), rank=(None, 2))
    outer = pt.outer(a, a)
    sylvester = tall @ wide
    capped = low @ pt.matrix("m")
    _, af = make_fgraph(outer, sylvester, capped)
    assert af.get(outer, RANK) == RankFact(upper=1)
    assert af.get(sylvester, RANK) == RankFact(lower=3, upper=3)
    assert af.get(capped, RANK) == RankFact(upper=2)


def test_elemwise():
    x = assume(pt.matrix("x"), rank=(None, 2))
    y = assume(pt.matrix("y"), rank=(None, 3))
    exact = assume(pt.matrix("z"), rank=2)
    column = pt.matrix("c", shape=(None, 1))
    total = x + y - pt.vector("v")
    hadamard = x * y * column
    scaled = x / pt.scalar("s")
    zeroed = 0.0 * exact
    exact_scalings = [-exact, -1.0 * exact, exact / 2.0]
    unbounded = [x / y, pt.exp(x)]
    outputs = [total, hadamard, scaled, zeroed, *exact_scalings, *unbounded]
    _, af = make_fgraph(*outputs)
    assert af.get(total, RANK) == RankFact(upper=6)
    assert af.get(hadamard, RANK) == RankFact(upper=6)
    assert af.get(scaled, RANK) == RankFact(upper=2)
    assert af.get(zeroed, RANK) == RankFact(upper=2)
    assert [af.get(var, RANK) for var in exact_scalings] == [RankFact(2, 2)] * 3
    assert [af.get(var, RANK) for var in unbounded] == [RANK.unknown] * 2


def test_integer_and_boolean_arithmetic_gives_no_rank_fact():
    i, j = pt.vector("i", dtype="uint8"), pt.vector("j", dtype="uint8")
    u, w = pt.vectors("u", "w")
    low = assume(pt.matrix("m", dtype="int8"), rank=(None, 1))
    outputs = [
        pt.outer(i, j),
        pt.linalg.kron(low, low),
        low * low,
        (pt.outer(u, w) > 0) + (pt.outer(w, u) > 0),
    ]
    _, af = make_fgraph(*outputs)
    assert [af.get(var, RANK) for var in outputs] == [RANK.unknown] * 4


def test_transpose_and_slices():
    x = assume(pt.tensor3("x"), rank=2)
    transposed = x.mT
    batch = x[1:]
    submatrix = x[:, 1:, :3]
    _, af = make_fgraph(transposed, batch, submatrix)
    assert af.get(transposed, RANK) == RankFact(lower=2, upper=2)
    assert af.get(batch, RANK) == RankFact(lower=2, upper=2)
    assert af.get(submatrix, RANK) == RankFact(upper=2)


def test_full_rank_producers():
    x = pt.matrix("x")
    outputs = [
        pt.linalg.inv(x),
        pt.linalg.cholesky(x),
        pt.eye(5),
        pt.eye(5, 3),
        pt.linalg.qr(pt.matrix("y", shape=(5, 3)), mode="economic")[0],
        *pt.linalg.svd(x, full_matrices=False)[::2],
    ]
    _, af = make_fgraph(*outputs)
    assert [af.check(var, RANK) for var in outputs] == [True] * len(outputs)


def test_off_diagonal_eye_rank_is_band_length():
    e = pt.eye(5, k=2)
    _, af = make_fgraph(e)
    assert af.get(e, RANK) == RankFact(lower=3, upper=3)


def test_rank_preserving_factorizations():
    x = assume(pt.matrix("x"), rank=(1, 2))
    r = pt.linalg.qr(x, mode="r")
    t, z = pt.linalg.schur(x)
    pinv = pt.linalg.pinv(x)
    _, af = make_fgraph(r, t, z, pinv)
    assert af.get(r, RANK) == RankFact(lower=1, upper=2)
    assert af.get(t, RANK) == RankFact(lower=1, upper=2)
    assert af.get(pinv, RANK) == RankFact(upper=2)
    assert af.check(z, RANK)


def test_block_diagonal_and_kronecker():
    a = assume(pt.matrix("a", shape=(3, 3)), rank=True)
    b = assume(pt.matrix("b"), rank=(1, 2))
    block = pt.linalg.block_diag(a, b)
    kron = pt.linalg.kron(a, b)
    _, af = make_fgraph(block, kron)
    assert af.get(block, RANK) == RankFact(lower=4, upper=5)
    assert af.get(kron, RANK) == RankFact(lower=3, upper=6)


@pytest.mark.parametrize(
    "fact, printed",
    [
        (RankFact(full=True), "rank=full"),
        (RankFact(lower=2, upper=2), "rank=2"),
        (RankFact(upper=3), "rank<=3"),
        (RankFact(lower=1), "rank>=1"),
        (RankFact(lower=1, upper=3), "rank=1..3"),
    ],
)
def test_format_fact(fact, printed):
    assert RANK.format_fact("rank", fact) == printed


def test_debugprint_shows_inferred_bound():
    product = assume(pt.matrix("y"), rank=(1, 3)) @ pt.linalg.inv(pt.matrix("z"))
    printed = debugprint(product, print_assumptions=True, file="str")
    assert "rank<=3" in printed.splitlines()[0]
