import math

from pytensor.assumptions.core import (
    RANK,
    RankFact,
    rank_bounded_by_shape,
    register_assumption,
)
from pytensor.assumptions.subtensor import _core_ndim
from pytensor.scalar.basic import Add, Mul, Neg, Sub, TrueDiv
from pytensor.tensor.basic import (
    Eye,
    NotScalarConstantError,
    get_underlying_scalar_constant_value,
)
from pytensor.tensor.elemwise import DimShuffle, Elemwise
from pytensor.tensor.linalg.constructors import BlockDiagonal
from pytensor.tensor.linalg.decomposition.cholesky import Cholesky
from pytensor.tensor.linalg.decomposition.qr import QR
from pytensor.tensor.linalg.decomposition.schur import Schur
from pytensor.tensor.linalg.decomposition.svd import SVD
from pytensor.tensor.linalg.inverse import MatrixInverse, MatrixPinv
from pytensor.tensor.linalg.products import KroneckerProduct
from pytensor.tensor.math import Dot
from pytensor.tensor.subtensor import Subtensor
from pytensor.tensor.type import continuous_dtypes
from pytensor.tensor.variable import TensorConstant


FULL = RANK.true_value
UNKNOWN = RANK.unknown


def _product(uppers) -> int | float:
    # math.prod would turn an infinite bound times a zero one into nan
    return 0 if 0 in uppers else math.prod(uppers)


def _broadcasts_along_matrix_axes(var) -> bool:
    return var.type.ndim < 2 or any(var.type.broadcastable[-2:])


def _has_field_dtype(var) -> bool:
    # Rank identities for sums and products fail under integer wraparound and
    # boolean arithmetic.
    return var.type.dtype in continuous_dtypes


def _is_nonzero_scalar_constant(var) -> bool:
    if not all(var.type.broadcastable[-2:]):
        return False
    try:
        return get_underlying_scalar_constant_value(var) != 0
    except NotScalarConstantError:
        return False


def _operand_uppers(node, input_states) -> list[int | float]:
    """Upper rank bounds of elementwise operands, one for an operand that broadcasts
    along a matrix axis."""
    return [
        1
        if _broadcasts_along_matrix_axes(inp)
        else rank_bounded_by_shape(inp, fact).upper
        for inp, fact in zip(node.inputs, input_states, strict=True)
    ]


def _full_rank(key, op, feature, fgraph, node, input_states):
    """The output exists only for a nonsingular input and is itself nonsingular."""
    return [FULL]


register_assumption(RANK, MatrixInverse)(_full_rank)
register_assumption(RANK, Cholesky)(_full_rank)


@register_assumption(RANK, MatrixPinv)
def _pinv(key, op, feature, fgraph, node, input_states):
    """``pinv(A)`` has at most the rank of ``A``. Its cutoff zeroes small singular
    values, so the lower bound does not carry over."""
    parent = rank_bounded_by_shape(node.inputs[0], input_states[0])
    return [RankFact(upper=parent.upper)]


@register_assumption(RANK, Eye)
def _eye(key, op, feature, fgraph, node, input_states):
    """``eye(n, m, k)`` has rank equal to the length of its ``k``-th diagonal, which
    makes it full rank for ``k == 0``."""
    k = node.inputs[2]
    if not isinstance(k, TensorConstant) or k.unique_value is None:
        return [UNKNOWN]
    offset = k.unique_value.item()
    if offset == 0:
        return [FULL]
    rows, cols = node.outputs[0].type.shape[-2:]
    if rows is None or cols is None:
        return [UNKNOWN]
    length = max(
        0, min(rows, cols - offset) if offset > 0 else min(rows + offset, cols)
    )
    return [RankFact(lower=length, upper=length)]


@register_assumption(RANK, DimShuffle)
def _dimshuffle(key, op, feature, fgraph, node, input_states):
    """A matrix transpose keeps the rank, and a new axis among the trailing two
    leaves a matrix of rank at most one."""
    if node.outputs[0].type.ndim < 2:
        return [UNKNOWN]
    if op.is_matrix_transpose:
        return [input_states[0]]
    if "x" in op.new_order[-2:]:
        return [RankFact(upper=1)]
    return [UNKNOWN]


@register_assumption(RANK, Elemwise)
def _elemwise(key, op, feature, fgraph, node, input_states):
    """Negation and scaling by a nonzero constant keep the rank. A sum has rank at
    most the sum of its operands' ranks, and an elementwise product at most their
    product."""
    n_outputs = len(node.outputs)
    output = node.outputs[0]
    if output.type.ndim < 2 or not _has_field_dtype(output):
        return [UNKNOWN] * n_outputs

    scalar_op = op.scalar_op
    if isinstance(scalar_op, Neg):
        return [input_states[0]]

    if isinstance(scalar_op, TrueDiv):
        denominator = node.inputs[1]
        if _is_nonzero_scalar_constant(denominator):
            return [input_states[0]]
        if not _broadcasts_along_matrix_axes(denominator):
            return [UNKNOWN]
        return [RankFact(upper=_operand_uppers(node, input_states)[0])]

    if isinstance(scalar_op, Mul):
        scaled = [
            fact
            for inp, fact in zip(node.inputs, input_states, strict=True)
            if not _is_nonzero_scalar_constant(inp)
        ]
        if len(scaled) == 1:
            return scaled
        return [RankFact(upper=_product(_operand_uppers(node, input_states)))]

    if isinstance(scalar_op, (Add, Sub)):
        return [RankFact(upper=sum(_operand_uppers(node, input_states)))]

    return [UNKNOWN] * n_outputs


@register_assumption(RANK, Dot)
def _dot(key, op, feature, fgraph, node, input_states):
    """A product has rank at most that of either factor. With a static inner size
    ``k``, Sylvester's inequality bounds it below by ``rank(A) + rank(B) - k``."""
    if not _has_field_dtype(node.outputs[0]):
        return [UNKNOWN]
    a, b = node.inputs
    left = rank_bounded_by_shape(a, input_states[0])
    right = rank_bounded_by_shape(b, input_states[1])
    inner = a.type.shape[-1] if a.type.shape[-1] is not None else b.type.shape[-2]
    lower = 0 if inner is None else max(0, left.lower + right.lower - inner)
    return [RankFact(lower=lower, upper=min(left.upper, right.upper))]


@register_assumption(RANK, Subtensor)
def _subtensor(key, op, feature, fgraph, node, input_states):
    """Indexing only batch axes keeps the rank. Slicing the matrix axes keeps the
    upper bound, since a submatrix has rank at most that of its parent."""
    input_ndim = _core_ndim(node, 0)
    if input_ndim < 2:
        return [UNKNOWN]
    matrix_entries = op.idx_list[input_ndim - 2 : input_ndim]
    if all(entry == slice(None) for entry in matrix_entries):
        return [input_states[0]]
    if all(isinstance(entry, slice) for entry in matrix_entries):
        parent = rank_bounded_by_shape(node.inputs[0], input_states[0])
        return [RankFact(upper=parent.upper)]
    return [UNKNOWN]


@register_assumption(RANK, BlockDiagonal)
def _block_diagonal(key, op, feature, fgraph, node, input_states):
    """The rank of a block-diagonal matrix is the sum of its blocks' ranks."""
    blocks = [
        rank_bounded_by_shape(inp, fact)
        for inp, fact in zip(node.inputs, input_states, strict=True)
    ]
    return [
        RankFact(
            lower=sum(block.lower for block in blocks),
            upper=sum(block.upper for block in blocks),
        )
    ]


@register_assumption(RANK, KroneckerProduct)
def _kronecker(key, op, feature, fgraph, node, input_states):
    """The rank of a Kronecker product is the product of its factors' ranks."""
    a, b = node.inputs
    if a.type.ndim < 2 or b.type.ndim < 2 or not _has_field_dtype(node.outputs[0]):
        return [UNKNOWN]
    left = rank_bounded_by_shape(a, input_states[0])
    right = rank_bounded_by_shape(b, input_states[1])
    return [
        RankFact(
            lower=left.lower * right.lower,
            upper=_product([left.upper, right.upper]),
        )
    ]


@register_assumption(RANK, QR)
def _qr(key, op, feature, fgraph, node, input_states):
    """Q has orthonormal columns, so it has full rank, and ``R = Q^H A P`` has the
    rank of ``A``."""
    n_outputs = len(node.outputs)
    match op.mode:
        case "full" | "economic":
            return [FULL, input_states[0]] + [UNKNOWN] * (n_outputs - 2)
        case "r":
            return [input_states[0]] + [UNKNOWN] * (n_outputs - 1)
    return [UNKNOWN] * n_outputs


@register_assumption(RANK, SVD)
def _svd(key, op, feature, fgraph, node, input_states):
    """U and V have orthonormal columns and rows, so both have full rank."""
    if not op.compute_uv:
        return [UNKNOWN]
    return [FULL, UNKNOWN, FULL]


@register_assumption(RANK, Schur)
def _schur(key, op, feature, fgraph, node, input_states):
    """``T = Z^H A Z`` has the rank of ``A``, and the unitary ``Z`` has full rank."""
    return [input_states[0], FULL]
